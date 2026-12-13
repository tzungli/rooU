//! Persistent user configuration saved under `%LOCALAPPDATA%\rooU\settings.json`.

use crate::audio_engine::{OutputMode, TargetFormat};
use roo_dsp::{AiRestoreModel, DitherType};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppSettings {
    pub output_mode: OutputMode,
    pub selected_device_id: String,
    pub selected_asio_id: String,
    pub selected_dlna_udn: String,
    pub selected_capture_id: String,
    pub dsp_enabled: bool,
    pub ai_restore_enabled: bool,
    pub ai_restore_model: AiRestoreModel,
    pub universr_steps: u8,
    pub ai_use_cuda: bool,
    pub target_format: TargetFormat,
    pub selected_filter_id: String,
    pub headroom_db: f64,
    pub dsd_order: u8,
    pub dsd_48k: bool,
    pub dither_type: DitherType,
    pub adaptive_headroom: bool,
    pub volume_pct: u8,
    pub airplay_rx_enabled: bool,
    pub airplay_fixed_volume: bool,
    pub dlna_rx_enabled: bool,
    pub openhome_rx_enabled: bool,
    pub spotify_rx_enabled: bool,
    pub spotify_soloist_path: Option<String>,
    pub spotify_api_key: String,
    pub spotify_device_name: String,
    pub mute_default_on_app_capture: bool,
    pub peq_preset: String,
    pub convolution_ir_path: Option<String>,
    pub close_to_tray: bool,
    pub window_width: f32,
    pub window_height: f32,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            output_mode: OutputMode::WasapiExclusive,
            selected_device_id: String::new(),
            selected_asio_id: String::new(),
            selected_dlna_udn: String::new(),
            selected_capture_id: String::new(),
            dsp_enabled: true,
            ai_restore_enabled: false,
            ai_restore_model: AiRestoreModel::FlashSr,
            universr_steps: roo_dsp::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            target_format: TargetFormat::Pcm192k,
            selected_filter_id: "precise-linear".to_string(),
            headroom_db: -3.0,
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            adaptive_headroom: true,
            volume_pct: 100,
            airplay_rx_enabled: true,
            airplay_fixed_volume: false,
            dlna_rx_enabled: true,
            openhome_rx_enabled: true,
            spotify_rx_enabled: false,
            spotify_soloist_path: None,
            spotify_api_key: String::new(),
            spotify_device_name: "rooUpscaler".to_string(),
            mute_default_on_app_capture: true,
            peq_preset: "off".to_string(),
            convolution_ir_path: None,
            close_to_tray: false,
            window_width: 1400.0,
            window_height: 820.0,
        }
    }
}

pub fn default_settings_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(dir) = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .or_else(|| std::env::var_os("USERPROFILE"))
        {
            return PathBuf::from(dir).join("rooU").join("settings.json");
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
            return PathBuf::from(dir).join("rooU").join("settings.json");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".config")
                .join("rooU")
                .join("settings.json");
        }
    }
    PathBuf::from("settings.json")
}

pub fn load_settings_from_path(path: &Path) -> AppSettings {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return AppSettings::default();
    };
    serde_json::from_str::<AppSettings>(&raw).unwrap_or_default()
}

pub fn save_settings_to_path(path: &Path, settings: &AppSettings) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(settings) {
        let _ = std::fs::write(path, json);
    }
}

pub fn load_settings() -> AppSettings {
    load_settings_from_path(&default_settings_path())
}

pub fn save_settings(settings: &AppSettings) {
    save_settings_to_path(&default_settings_path(), settings);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_roundtrip_and_partial_json_defaults() {
        let dir = std::env::temp_dir().join(format!(
            "roou_settings_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let path = dir.join("settings.json");

        let cfg = AppSettings {
            output_mode: OutputMode::DlnaRenderer,
            selected_device_id: "dev-123".to_string(),
            selected_asio_id: "{11943522-D565-11D2-854F-00A0C99F5D21}".to_string(),
            selected_dlna_udn: "uuid:abc".to_string(),
            selected_capture_id: "cap-vb".to_string(),
            dsp_enabled: true,
            ai_restore_enabled: true,
            ai_restore_model: AiRestoreModel::Apollo,
            universr_steps: 4,
            ai_use_cuda: true,
            target_format: TargetFormat::Dsd128Native,
            selected_filter_id: "gauss-long".to_string(),
            headroom_db: -6.0,
            dsd_order: 7,
            dsd_48k: true,
            dither_type: DitherType::NoiseShaped,
            adaptive_headroom: false,
            volume_pct: 80,
            airplay_rx_enabled: false,
            airplay_fixed_volume: true,
            dlna_rx_enabled: true,
            openhome_rx_enabled: false,
            spotify_rx_enabled: true,
            spotify_soloist_path: Some("C:\\tools\\soloist.exe".to_string()),
            spotify_api_key: "test-key".to_string(),
            spotify_device_name: "LivingRoom".to_string(),
            mute_default_on_app_capture: false,
            peq_preset: "vocal".to_string(),
            convolution_ir_path: Some("C:\\ir\\room.wav".to_string()),
            close_to_tray: true,
            window_width: 1280.0,
            window_height: 760.0,
        };
        save_settings_to_path(&path, &cfg);
        let loaded = load_settings_from_path(&path);
        assert_eq!(loaded, cfg);

        // Partial JSON fills omitted fields from Default cleanly
        std::fs::write(&path, r#"{"close_to_tray":true,"volume_pct":50}"#).unwrap();
        let partial = load_settings_from_path(&path);
        assert!(partial.close_to_tray);
        assert_eq!(partial.volume_pct, 50);
        assert_eq!(partial.target_format, TargetFormat::Pcm192k);
        assert_eq!(partial.dither_type, DitherType::Gauss);
        assert!(partial.adaptive_headroom);
        assert!(!partial.ai_restore_enabled);
        assert_eq!(partial.universr_steps, roo_dsp::DEFAULT_UNIVERSR_STEPS);
        assert!(!partial.ai_use_cuda);
        assert!(partial.airplay_rx_enabled);
        assert!(!partial.airplay_fixed_volume);
        assert_eq!(partial.peq_preset, "off");
        assert!(partial.convolution_ir_path.is_none());
        assert!(partial.openhome_rx_enabled);
        assert!(!partial.spotify_rx_enabled);
        assert!(partial.spotify_soloist_path.is_none());
        assert_eq!(partial.spotify_api_key, "");
        assert_eq!(partial.spotify_device_name, "rooUpscaler");
        assert!(partial.mute_default_on_app_capture);
        assert!((partial.window_width - 1400.0).abs() < 0.01);
        assert!((partial.window_height - 820.0).abs() < 0.01);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
