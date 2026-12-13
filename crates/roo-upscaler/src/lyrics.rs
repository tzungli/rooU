use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

#[derive(Debug, Clone, PartialEq)]
pub struct LyricLine {
    pub time_sec: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LyricQuery {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub duration_sec: Option<u32>,
    pub local_path: Option<PathBuf>,
}

impl LyricQuery {
    pub fn is_valid(&self) -> bool {
        !self.title.trim().is_empty() || self.local_path.is_some()
    }
}

/// Parse standard LRC synced lyrics text (`[mm:ss.xx]`, `[mm:ss.xxx]`, multi-timestamps, `[offset:ms]`).
pub fn parse_lrc(raw: &str) -> Vec<LyricLine> {
    let mut offset_sec = 0.0_f64;
    let mut lines: Vec<LyricLine> = Vec::new();
    let cleaned = raw.trim_start_matches('\u{feff}');

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut rest = trimmed;
        let mut timestamps: Vec<f64> = Vec::new();

        while let Some(after_open) = rest.strip_prefix('[') {
            let Some(close_idx) = after_open.find(']') else {
                break;
            };
            let tag = &after_open[..close_idx];
            if let Some(ts) = parse_lrc_timestamp(tag) {
                timestamps.push(ts);
                rest = &after_open[close_idx + 1..];
            } else {
                if let Some((k, v)) = tag.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("offset") {
                        if let Ok(ms) = v.trim().parse::<f64>() {
                            offset_sec = ms / 1000.0;
                        }
                    }
                }
                rest = &after_open[close_idx + 1..];
            }
        }

        if timestamps.is_empty() {
            continue;
        }

        let text = rest.trim().to_string();
        for ts in timestamps {
            lines.push(LyricLine {
                time_sec: (ts - offset_sec).max(0.0),
                text: text.clone(),
            });
        }
    }

    lines.sort_by(|a, b| {
        a.time_sec
            .partial_cmp(&b.time_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    lines
}

fn parse_lrc_timestamp(tag: &str) -> Option<f64> {
    let t = tag.trim();
    let (min_str, sec_part) = t.split_once(':')?;
    if min_str.is_empty() || !min_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mins: f64 = min_str.parse().ok()?;

    let (sec_str, frac_sec) = if let Some((s, f)) = sec_part.split_once('.') {
        (s, Some(f))
    } else if let Some((s, f)) = sec_part.split_once(':') {
        (s, Some(f))
    } else {
        (sec_part, None)
    };

    if sec_str.is_empty() || !sec_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let secs: f64 = sec_str.parse().ok()?;

    let frac = if let Some(f) = frac_sec {
        if f.is_empty() || !f.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let val: f64 = f.parse().ok()?;
        let denom = 10_f64.powi(f.len().min(6) as i32);
        val / denom
    } else {
        0.0
    };

    Some(mins * 60.0 + secs + frac)
}

/// Find the active lyric line and next non-empty lyric line for `position_sec`.
pub fn current_and_next_lyric(lines: &[LyricLine], position_sec: f64) -> Option<(&str, Option<&str>)> {
    if lines.is_empty() {
        return None;
    }
    // Slight +0.15s visual lead compensates for UI polling interval.
    let target = (position_sec + 0.15).max(0.0);
    let idx = lines.partition_point(|l| l.time_sec <= target);
    if idx == 0 {
        // Before first line: preview upcoming first non-empty line subtly.
        let first_non_empty = lines.iter().find(|l| !l.text.is_empty())?;
        if first_non_empty.time_sec - target <= 8.0 {
            return Some(("", Some(first_non_empty.text.as_str())));
        }
        return None;
    }

    let cur_idx = idx - 1;
    let cur_text = lines[cur_idx].text.as_str();
    let next_text = lines[cur_idx + 1..]
        .iter()
        .find(|l| !l.text.is_empty())
        .map(|l| l.text.as_str());

    if cur_text.is_empty() && next_text.is_none() {
        return None;
    }
    Some((cur_text, next_text))
}

#[derive(Debug, Deserialize)]
struct LrcLibRecord {
    #[serde(rename = "syncedLyrics")]
    synced_lyrics: Option<String>,
    duration: Option<f64>,
    #[serde(rename = "trackName")]
    track_name: Option<String>,
    #[serde(rename = "artistName")]
    artist_name: Option<String>,
}

fn try_load_sidecar_lrc(local_path: &Path) -> Option<Vec<LyricLine>> {
    let lrc_path = local_path.with_extension("lrc");
    if !lrc_path.is_file() {
        return None;
    }
    let content = std::fs::read_to_string(&lrc_path).ok()?;
    let parsed = parse_lrc(&content);
    if parsed.iter().any(|l| !l.text.is_empty()) {
        Some(parsed)
    } else {
        None
    }
}

fn build_http_client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(5))
        .user_agent(concat!(
            "rooUpscaler/",
            env!("CARGO_PKG_VERSION"),
            " (https://github.com/rooUpscaler)"
        ))
        .build()
        .unwrap_or_else(|_| reqwest::blocking::Client::new())
}

fn pick_best_lrclib_record(
    records: Vec<LrcLibRecord>,
    target_title: &str,
    target_artist: &str,
    target_duration: Option<u32>,
) -> Option<Vec<LyricLine>> {
    let title_low = target_title.trim().to_ascii_lowercase();
    let artist_low = target_artist.trim().to_ascii_lowercase();

    let mut best: Option<(i32, Vec<LyricLine>)> = None;

    for rec in records {
        let Some(synced) = rec.synced_lyrics.as_deref() else {
            continue;
        };
        let parsed = parse_lrc(synced);
        if !parsed.iter().any(|l| !l.text.is_empty()) {
            continue;
        }

        let mut score = 0_i32;
        if let Some(d_target) = target_duration {
            if let Some(d_rec) = rec.duration {
                let diff = (d_rec - d_target as f64).abs();
                if diff <= 2.0 {
                    score += 100;
                } else if diff <= 5.0 {
                    score += 60;
                } else if diff <= 12.0 {
                    score += 20;
                } else {
                    score -= 40;
                }
            }
        }

        if let Some(tn) = rec.track_name.as_deref() {
            let tn_low = tn.trim().to_ascii_lowercase();
            if tn_low == title_low {
                score += 50;
            } else if tn_low.contains(&title_low) || title_low.contains(&tn_low) {
                score += 20;
            }
        }

        if !artist_low.is_empty() {
            if let Some(an) = rec.artist_name.as_deref() {
                let an_low = an.trim().to_ascii_lowercase();
                if an_low == artist_low {
                    score += 40;
                } else if an_low.contains(&artist_low) || artist_low.contains(&an_low) {
                    score += 15;
                }
            }
        }

        if best.as_ref().is_none_or(|(best_score, _)| score > *best_score) {
            best = Some((score, parsed));
        }
    }

    best.map(|(_, lines)| lines)
}

/// Fetch synced lyrics: local `.lrc` sidecar first, then LRCLIB `/api/get`, then `/api/search` fallback.
pub fn fetch_synced_lyrics(query: &LyricQuery) -> Option<Vec<LyricLine>> {
    if let Some(path) = query.local_path.as_deref() {
        if let Some(lines) = try_load_sidecar_lrc(path) {
            return Some(lines);
        }
    }

    let title = query.title.trim();
    if title.is_empty() {
        return None;
    }
    let artist = query.artist.trim();
    let album = query.album.trim();

    let client = build_http_client();

    // 1. Exact match via /api/get when artist is available
    if !artist.is_empty() {
        let mut params: Vec<(&str, String)> = vec![
            ("track_name", title.to_string()),
            ("artist_name", artist.to_string()),
        ];
        if !album.is_empty() {
            params.push(("album_name", album.to_string()));
        }
        if let Some(dur) = query.duration_sec {
            if dur > 0 {
                params.push(("duration", dur.to_string()));
            }
        }
        if let Ok(resp) = client
            .get("https://lrclib.net/api/get")
            .query(&params)
            .send()
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.text() {
                    if let Ok(rec) = serde_json::from_str::<LrcLibRecord>(&body) {
                        if let Some(synced) = rec.synced_lyrics.as_deref() {
                            let parsed = parse_lrc(synced);
                            if parsed.iter().any(|l| !l.text.is_empty()) {
                                return Some(parsed);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Search with track_name + artist_name (if artist present)
    if !artist.is_empty() {
        if let Ok(resp) = client
            .get("https://lrclib.net/api/search")
            .query(&[("track_name", title), ("artist_name", artist)])
            .send()
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.text() {
                    if let Ok(records) = serde_json::from_str::<Vec<LrcLibRecord>>(&body) {
                        if let Some(lines) =
                            pick_best_lrclib_record(records, title, artist, query.duration_sec)
                        {
                            return Some(lines);
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback search by track_name only (handles Romanized/English artist names like "Leehom Wang" vs "王力宏")
    if let Ok(resp) = client
        .get("https://lrclib.net/api/search")
        .query(&[("track_name", title)])
        .send()
    {
        if resp.status().is_success() {
            if let Ok(body) = resp.text() {
                if let Ok(records) = serde_json::from_str::<Vec<LrcLibRecord>>(&body) {
                    if let Some(lines) =
                        pick_best_lrclib_record(records, title, artist, query.duration_sec)
                    {
                        return Some(lines);
                    }
                }
            }
        }
    }

    None
}

/// Clean local filename like "01 - Track Name.flac" into a searchable track title.
pub fn title_from_local_filename(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .trim();
    // Strip leading track number patterns like "01. ", "01 - ", "01_"
    let stripped = stem.trim_start_matches(|c: char| c.is_ascii_digit());
    let stripped = stripped
        .trim_start_matches(|c: char| matches!(c, '.' | '-' | '_' | ' '))
        .trim();
    if stripped.is_empty() {
        stem.to_string()
    } else {
        stripped.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_lrc_multi_timestamp_and_offset() {
        let raw = "\u{feff}[ti:第一個清晨]\n[ar:王力宏]\n[offset:500]\n[00:10.50]光透進來\n[00:15.00][01:02.250]把夢刷白\n[00:20.00]\n";
        let lines = parse_lrc(raw);
        assert_eq!(lines.len(), 4);
        assert!((lines[0].time_sec - 10.0).abs() < 1e-6);
        assert_eq!(lines[0].text, "光透進來");
        assert!((lines[1].time_sec - 14.5).abs() < 1e-6);
        assert_eq!(lines[1].text, "把夢刷白");
        assert!((lines[2].time_sec - 19.5).abs() < 1e-6);
        assert_eq!(lines[2].text, "");
        assert!((lines[3].time_sec - 61.75).abs() < 1e-6);
        assert_eq!(lines[3].text, "把夢刷白");
    }

    #[test]
    fn test_current_and_next_lyric_lookup() {
        let lines = parse_lrc("[00:10.00]第一句\n[00:15.00]第二句\n[00:20.00]第三句\n");
        assert_eq!(current_and_next_lyric(&lines, 1.0), None);
        assert_eq!(
            current_and_next_lyric(&lines, 5.0),
            Some(("", Some("第一句")))
        );
        assert_eq!(
            current_and_next_lyric(&lines, 10.0),
            Some(("第一句", Some("第二句")))
        );
        assert_eq!(
            current_and_next_lyric(&lines, 15.2),
            Some(("第二句", Some("第三句")))
        );
        assert_eq!(
            current_and_next_lyric(&lines, 25.0),
            Some(("第三句", None))
        );
    }

    #[test]
    fn test_title_from_local_filename() {
        assert_eq!(
            title_from_local_filename(Path::new("D:/Music/01 - 第一個清晨.flac")),
            "第一個清晨"
        );
        assert_eq!(
            title_from_local_filename(Path::new("02. Hotel California.dsf")),
            "Hotel California"
        );
    }
}
