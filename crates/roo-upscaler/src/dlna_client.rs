use std::collections::{HashMap, HashSet};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket as StdUdpSocket};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use reqwest::Url;
use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;

const SSDP_MULTICAST_V4: Ipv4Addr = Ipv4Addr::new(239, 255, 255, 250);
const SSDP_PORT: u16 = 1900;
const AV_TRANSPORT_TYPE: &str = "urn:schemas-upnp-org:service:AVTransport:1";
const RENDERING_CONTROL_TYPE: &str = "urn:schemas-upnp-org:service:RenderingControl:1";
const CONNECTION_MANAGER_TYPE: &str = "urn:schemas-upnp-org:service:ConnectionManager:1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlnaDevice {
    pub udn: String,
    pub name: String,
    pub model: String,
    pub manufacturer: String,
    pub ip: String,
    pub location: String,
    pub av_transport_url: String,
    pub av_transport_service_type: String,
    pub rendering_control_url: Option<String>,
    pub rendering_control_service_type: String,
    pub connection_manager_url: Option<String>,
    pub connection_manager_service_type: String,
    pub supports_dsd: bool,
}

fn normalize_manufacturer_brand(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    const GENERIC_MANUFACTURERS: &[&str] = &[
        "generic",
        "unknown",
        "default",
        "none",
        "n/a",
        "linux",
        "android",
        "windows",
        "upnp",
        "dlna",
        "gstreamer",
        "openhome",
        "localhost",
        "av renderer",
        "media renderer",
    ];
    if GENERIC_MANUFACTURERS
        .iter()
        .any(|g| low == *g || low.starts_with(&format!("{} ", g)))
    {
        return None;
    }
    if low.contains("eversolo") {
        if !trimmed.contains(' ') && !trimmed.contains('.') && !trimmed.contains('/') {
            return Some(trimmed.to_string());
        }
        return Some("EVERSOLO".to_string());
    }
    if low.contains("http://") || low.contains("https://") || low.contains("www.") {
        return None;
    }
    let mut cleaned = trimmed.to_string();
    for suffix in [
        " Co., Ltd.",
        " Co.,Ltd.",
        " Co. Ltd.",
        " Corporation",
        " Corp.",
        " Inc.",
        " Ltd.",
        " LLC",
        " GmbH",
    ] {
        if cleaned
            .to_ascii_lowercase()
            .ends_with(&suffix.to_ascii_lowercase())
        {
            let new_len = cleaned.len().saturating_sub(suffix.len());
            cleaned.truncate(new_len);
            cleaned = cleaned.trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == '.').to_string();
        }
    }
    let cleaned = cleaned.trim();
    if cleaned.is_empty() || cleaned.chars().count() > 24 {
        return None;
    }
    Some(cleaned.to_string())
}

impl DlnaDevice {
    pub fn display_name(&self) -> String {
        let name = self.name.trim();
        if name.is_empty() {
            return self.ip.clone();
        }
        if let Some(brand) = normalize_manufacturer_brand(&self.manufacturer) {
            if !name
                .to_ascii_lowercase()
                .contains(&brand.to_ascii_lowercase())
            {
                return format!("{} {}", brand, name);
            }
        }
        name.to_string()
    }
}

fn push_unique_ipv4(ips: &mut Vec<Ipv4Addr>, ip: Ipv4Addr) {
    if ip.is_unspecified() || ip.is_loopback() || ip.is_multicast() || ip.is_link_local() {
        return;
    }
    if !ips.contains(&ip) {
        ips.push(ip);
    }
}

pub fn list_local_ipv4_interfaces() -> Vec<Ipv4Addr> {
    let mut ips = Vec::new();

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        #[allow(non_snake_case)]
        struct MibIpAddrRow {
            dwAddr: u32,
            dwIndex: u32,
            dwMask: u32,
            dwBCastAddr: u32,
            dwReasmSize: u32,
            unused1: u16,
            wType: u16,
        }

        #[link(name = "iphlpapi")]
        extern "system" {
            fn GetIpAddrTable(pIpAddrTable: *mut u8, pdwSize: *mut u32, bOrder: i32) -> u32;
        }

        unsafe {
            let mut size: u32 = 0;
            let _ = GetIpAddrTable(std::ptr::null_mut(), &mut size, 0);
            if (4..=256 * 1024).contains(&size) {
                let mut buf = vec![0u8; size as usize];
                if GetIpAddrTable(buf.as_mut_ptr(), &mut size, 0) == 0 && buf.len() >= 4 {
                    let count = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
                    let row_size = std::mem::size_of::<MibIpAddrRow>();
                    let table_ptr = buf.as_ptr().add(4) as *const MibIpAddrRow;
                    let max_rows = (buf.len().saturating_sub(4)) / row_size;
                    for i in 0..count.min(max_rows) {
                        let row = &*table_ptr.add(i);
                        let ip = Ipv4Addr::from(u32::from_be(row.dwAddr));
                        push_unique_ipv4(&mut ips, ip);
                    }
                }
            }
        }
    }

    if ips.is_empty() {
        if let Ok(sock) = StdUdpSocket::bind("0.0.0.0:0") {
            if sock.connect("8.8.8.8:80").is_ok() {
                if let Ok(SocketAddr::V4(addr)) = sock.local_addr() {
                    push_unique_ipv4(&mut ips, *addr.ip());
                }
            }
        }
    }

    ips
}

pub fn detect_lan_ipv4_for_target(target_ip: &str) -> Ipv4Addr {
    if !target_ip.is_empty() {
        if let Ok(sock) = StdUdpSocket::bind("0.0.0.0:0") {
            if sock.connect(format!("{}:80", target_ip)).is_ok() {
                if let Ok(SocketAddr::V4(addr)) = sock.local_addr() {
                    let ip = *addr.ip();
                    if !ip.is_loopback() && !ip.is_unspecified() {
                        return ip;
                    }
                }
            }
        }
    }

    if let Ok(sock) = StdUdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(SocketAddr::V4(addr)) = sock.local_addr() {
                let ip = *addr.ip();
                if !ip.is_loopback() && !ip.is_unspecified() {
                    return ip;
                }
            }
        }
    }

    list_local_ipv4_interfaces()
        .into_iter()
        .next()
        .unwrap_or(Ipv4Addr::LOCALHOST)
}

fn parse_ssdp_location(packet: &str) -> Option<String> {
    let mut has_location = None;
    let mut is_relevant = false;
    for line in packet.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if key == "location" && !val.is_empty() {
                has_location = Some(val.to_string());
            } else if key == "st" || key == "nt" || key == "usn" {
                let low = val.to_ascii_lowercase();
                if low.contains("mediarenderer") || low.contains("avtransport") || low.contains("upnp:rootdevice") {
                    is_relevant = true;
                }
            }
        }
    }
    if is_relevant {
        has_location
    } else {
        None
    }
}

fn create_ssdp_search_socket(iface: Ipv4Addr) -> Result<UdpSocket> {
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    sock.set_reuse_address(true)?;
    sock.set_nonblocking(true)?;
    let _ = sock.set_multicast_ttl_v4(4);
    let _ = sock.set_multicast_if_v4(&iface);
    sock.bind(&SocketAddrV4::new(iface, 0).into())?;
    let std_sock: std::net::UdpSocket = sock.into();
    Ok(UdpSocket::from_std(std_sock)?)
}

async fn probe_ssdp_on_interface(iface: Ipv4Addr, wait_dur: Duration) -> Vec<String> {
    let mut locations = Vec::new();
    let Ok(sock) = create_ssdp_search_socket(iface) else {
        return locations;
    };

    let targets = [
        "urn:schemas-upnp-org:device:MediaRenderer:1",
        "urn:schemas-upnp-org:service:AVTransport:1",
    ];
    let dest = SocketAddr::V4(SocketAddrV4::new(SSDP_MULTICAST_V4, SSDP_PORT));

    for st in targets {
        let msg = format!(
            "M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: {}\r\n\r\n",
            st
        );
        let _ = sock.send_to(msg.as_bytes(), dest).await;
    }

    let deadline = Instant::now() + wait_dur;
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        match tokio::time::timeout(rem, sock.recv_from(&mut buf)).await {
            Ok(Ok((n, _peer))) => {
                let text = String::from_utf8_lossy(&buf[..n]);
                if let Some(loc) = parse_ssdp_location(&text) {
                    if !locations.contains(&loc) {
                        locations.push(loc);
                    }
                }
            }
            _ => break,
        }
    }
    locations
}

pub fn parse_device_description(location: &str, xml: &str) -> Option<DlnaDevice> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    let base_url = Url::parse(location).ok()?;

    let mut av_url: Option<(String, String)> = None;
    let mut rc_url: Option<(String, String)> = None;
    let mut cm_url: Option<(String, String)> = None;
    let mut friendly_name = String::new();
    let mut model = String::new();
    let mut manufacturer = String::new();
    let mut manufacturer_url = String::new();
    let mut model_description = String::new();
    let mut udn = String::new();
    let mut is_renderer = false;

    for node in doc.descendants().filter(|n| n.is_element()) {
        match node.tag_name().name() {
            "deviceType" => {
                if let Some(t) = node.text() {
                    if t.to_ascii_lowercase().contains("mediarenderer") {
                        is_renderer = true;
                    }
                }
            }
            "friendlyName" if friendly_name.is_empty() => {
                if let Some(t) = node.text() {
                    friendly_name = t.trim().to_string();
                }
            }
            "modelName" if model.is_empty() => {
                if let Some(t) = node.text() {
                    model = t.trim().to_string();
                }
            }
            "manufacturer" if manufacturer.is_empty() => {
                if let Some(t) = node.text() {
                    manufacturer = t.trim().to_string();
                }
            }
            "manufacturerURL" if manufacturer_url.is_empty() => {
                if let Some(t) = node.text() {
                    manufacturer_url = t.trim().to_string();
                }
            }
            "modelDescription" if model_description.is_empty() => {
                if let Some(t) = node.text() {
                    model_description = t.trim().to_string();
                }
            }
            "UDN" if udn.is_empty() => {
                if let Some(t) = node.text() {
                    udn = t.trim().to_string();
                }
            }
            "service" => {
                let mut svc_type = String::new();
                let mut ctrl_path = String::new();
                for child in node.children().filter(|c| c.is_element()) {
                    match child.tag_name().name() {
                        "serviceType" => {
                            if let Some(t) = child.text() {
                                svc_type = t.trim().to_string();
                            }
                        }
                        "controlURL" => {
                            if let Some(t) = child.text() {
                                ctrl_path = t.trim().to_string();
                            }
                        }
                        _ => {}
                    }
                }
                if svc_type.is_empty() || ctrl_path.is_empty() {
                    continue;
                }
                let Ok(resolved) = base_url.join(&ctrl_path) else {
                    continue;
                };
                let resolved_str = resolved.to_string();
                let low = svc_type.to_ascii_lowercase();
                if low.contains("avtransport") && av_url.is_none() {
                    av_url = Some((resolved_str, svc_type));
                } else if low.contains("renderingcontrol") && rc_url.is_none() {
                    rc_url = Some((resolved_str, svc_type));
                } else if low.contains("connectionmanager") && cm_url.is_none() {
                    cm_url = Some((resolved_str, svc_type));
                }
            }
            _ => {}
        }
    }

    let (av_transport_url, av_transport_service_type) = av_url?;
    if !is_renderer && friendly_name.is_empty() {
        return None;
    }

    let ip = base_url.host_str().unwrap_or_default().to_string();
    if udn.is_empty() {
        udn = location.to_string();
    }
    if friendly_name.is_empty() {
        friendly_name = format!("DLNA Renderer ({})", ip);
    }
    if normalize_manufacturer_brand(&manufacturer).is_none()
        && (manufacturer_url.to_ascii_lowercase().contains("eversolo")
            || model_description.to_ascii_lowercase().contains("eversolo"))
    {
        manufacturer = "EVERSOLO".to_string();
    }

    Some(DlnaDevice {
        udn,
        name: friendly_name,
        model,
        manufacturer,
        ip,
        location: location.to_string(),
        av_transport_url,
        av_transport_service_type,
        rendering_control_url: rc_url.as_ref().map(|(u, _)| u.clone()),
        rendering_control_service_type: rc_url
            .map(|(_, t)| t)
            .unwrap_or_else(|| RENDERING_CONTROL_TYPE.to_string()),
        connection_manager_url: cm_url.as_ref().map(|(u, _)| u.clone()),
        connection_manager_service_type: cm_url
            .map(|(_, t)| t)
            .unwrap_or_else(|| CONNECTION_MANAGER_TYPE.to_string()),
        supports_dsd: false,
    })
}

pub(crate) fn sink_protocol_info_supports_dsd(xml: &str) -> bool {
    let sink = extract_xml_tag(xml, "Sink").unwrap_or_else(|| xml.to_string());
    let low = sink.to_ascii_lowercase();
    low.contains("audio/x-dsf")
        || low.contains("audio/dsf")
        || low.contains("audio/x-dsd")
        || low.contains("audio/dsd")
        || low.contains("audio/x-dff")
        || low.contains("audio/dff")
        || low.contains("audio/x-sony-dsf")
        || low.contains("audio/x-sony-dff")
        || low.contains("audio/dsdiff")
        || low.contains("dsf")
        || low.contains("dff")
        || low.contains("dsd")
        || low.contains("http-get:*:*:*")
        || low.contains("http-get:*:audio/*:*")
}

pub(crate) fn device_known_dsd_capable(dev: &DlnaDevice) -> bool {
    let combined = format!(
        "{} {} {}",
        dev.manufacturer.to_ascii_lowercase(),
        dev.model.to_ascii_lowercase(),
        dev.name.to_ascii_lowercase()
    );
    const KNOWN_DSD_KEYWORDS: &[&str] = &[
        "eversolo",
        "zidoo",
        "lumin",
        "auralic",
        "fiio",
        "hiby",
        "cayin",
        "shanling",
        "gustard",
        "holo",
        "hifi rose",
        "matrix audio",
        "smsl",
        "topping",
        "teac",
        "esoteric",
        "marantz",
        "denon",
        "cambridge",
        "ifi",
        "silent angel",
        "sotm",
        "aurender",
        "innuos",
        "volumio",
        "moode",
        "upmpdcli",
        "jplay",
        "hqplayer",
    ];
    KNOWN_DSD_KEYWORDS.iter().any(|kw| combined.contains(kw))
}

async fn check_renderer_dsd_support(
    client: &reqwest::Client,
    cm_url: &str,
    cm_svc_type: &str,
) -> bool {
    let svc = if cm_svc_type.trim().is_empty() {
        CONNECTION_MANAGER_TYPE
    } else {
        cm_svc_type
    };
    let body = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:GetProtocolInfo xmlns:u="{}"/>
  </s:Body>
</s:Envelope>"#,
        svc
    );
    let Ok(resp) = client
        .post(cm_url)
        .header("Content-Type", "text/xml; charset=\"utf-8\"")
        .header("SOAPAction", format!("\"{}#GetProtocolInfo\"", svc))
        .timeout(Duration::from_millis(2000))
        .body(body)
        .send()
        .await
    else {
        return false;
    };
    let Ok(text) = resp.text().await else {
        return false;
    };
    sink_protocol_info_supports_dsd(&text)
}

#[allow(dead_code)]
pub async fn discover_dlna_renderers(wait_dur: Duration) -> Vec<DlnaDevice> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    discover_dlna_renderers_with_client(&client, wait_dur).await
}

pub async fn discover_dlna_renderers_with_client(
    client: &reqwest::Client,
    wait_dur: Duration,
) -> Vec<DlnaDevice> {
    let mut ifaces = list_local_ipv4_interfaces();
    if ifaces.is_empty() {
        ifaces.push(Ipv4Addr::UNSPECIFIED);
    }

    let mut search_tasks = tokio::task::JoinSet::new();
    for iface in ifaces {
        search_tasks.spawn(probe_ssdp_on_interface(iface, wait_dur));
    }

    let mut unique_locations = HashSet::new();
    while let Some(res) = search_tasks.join_next().await {
        if let Ok(locs) = res {
            for loc in locs {
                unique_locations.insert(loc);
            }
        }
    }

    let mut fetch_tasks = tokio::task::JoinSet::new();
    for loc in unique_locations {
        let c = client.clone();
        fetch_tasks.spawn(async move {
            let resp = c.get(&loc).timeout(Duration::from_secs(3)).send().await.ok()?;
            let xml = resp.text().await.ok()?;
            let mut dev = parse_device_description(&loc, &xml)?;
            if device_known_dsd_capable(&dev) {
                dev.supports_dsd = true;
            } else if let Some(cm_url) = dev.connection_manager_url.as_deref() {
                dev.supports_dsd =
                    check_renderer_dsd_support(&c, cm_url, &dev.connection_manager_service_type)
                        .await;
            }
            Some(dev)
        });
    }

    let mut by_udn: HashMap<String, DlnaDevice> = HashMap::new();
    while let Some(res) = fetch_tasks.join_next().await {
        if let Ok(Some(dev)) = res {
            if dev.udn == crate::dlna_receiver::DLNA_RX_UDN {
                continue;
            }
            by_udn.entry(dev.udn.clone()).or_insert(dev);
        }
    }

    let mut devices: Vec<DlnaDevice> = by_udn.into_values().collect();
    devices.sort_by(|a, b| {
        a.display_name()
            .to_lowercase()
            .cmp(&b.display_name().to_lowercase())
    });
    devices
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn extract_xml_tag(xml: &str, tag_local_name: &str) -> Option<String> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    for node in doc.descendants().filter(|n| n.is_element()) {
        if node.tag_name().name().eq_ignore_ascii_case(tag_local_name) {
            return Some(node.text().unwrap_or_default().trim().to_string());
        }
    }
    None
}

pub fn parse_upnp_rel_time_secs(rel_time: &str) -> Option<f64> {
    let trimmed = rel_time.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("NOT_IMPLEMENTED") {
        return None;
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let h: f64 = parts[0].parse().ok()?;
    let m: f64 = parts[1].parse().ok()?;
    let s: f64 = parts[2].parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + s)
}

#[derive(Clone)]
pub struct UpnpClient {
    http: reqwest::Client,
}

impl UpnpClient {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }

    async fn send_soap(
        &self,
        url: &str,
        service_type: &str,
        action: &str,
        inner_args: &str,
    ) -> Result<String> {
        let body = format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:{action} xmlns:u="{service_type}">
      {inner_args}
    </u:{action}>
  </s:Body>
</s:Envelope>"#
        );

        let resp = self
            .http
            .post(url)
            .header("Content-Type", "text/xml; charset=\"utf-8\"")
            .header("Connection", "close")
            .header("SOAPAction", format!("\"{}#{}\"", service_type, action))
            .body(body)
            .send()
            .await
            .with_context(|| format!("SOAP {} request failed", action))?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("UPnP {} returned HTTP {}: {}", action, status, text);
        }
        Ok(text)
    }

    pub async fn set_av_transport_uri(
        &self,
        dev: &DlnaDevice,
        stream_url: &str,
        title: &str,
        protocol_info: &str,
        cover_url: Option<&str>,
    ) -> Result<()> {
        self.set_av_transport_uri_with_meta(
            dev,
            stream_url,
            title,
            None,
            None,
            protocol_info,
            cover_url,
        )
        .await
    }

    pub async fn set_av_transport_uri_with_meta(
        &self,
        dev: &DlnaDevice,
        stream_url: &str,
        title: &str,
        artist: Option<&str>,
        album: Option<&str>,
        protocol_info: &str,
        cover_url: Option<&str>,
    ) -> Result<()> {
        let escaped_url = xml_escape(stream_url);
        let escaped_title = xml_escape(title);
        let escaped_proto = xml_escape(protocol_info);
        let artist_tag = artist
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(|a| {
                let ea = xml_escape(a);
                format!("<upnp:artist>{}</upnp:artist><dc:creator>{}</dc:creator>", ea, ea)
            })
            .unwrap_or_default();
        let album_tag = album
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .map(|a| format!("<upnp:album>{}</upnp:album>", xml_escape(a)))
            .unwrap_or_default();
        let cover_tag = cover_url
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(|u| {
                let escaped_cover = xml_escape(u);
                format!("<upnp:albumArtURI>{}</upnp:albumArtURI>", escaped_cover)
            })
            .unwrap_or_default();
        let didl = format!(
            r#"<DIDL-Lite xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" xmlns:dlna="urn:schemas-dlna-org:metadata-1-0/"><item id="0" parentID="-1" restricted="1"><dc:title>{}</dc:title>{}{}<upnp:class>object.item.audioItem.musicTrack</upnp:class>{}<res protocolInfo="{}">{}</res></item></DIDL-Lite>"#,
            escaped_title, artist_tag, album_tag, cover_tag, escaped_proto, escaped_url
        );
        let args = format!(
            "<InstanceID>0</InstanceID><CurrentURI>{}</CurrentURI><CurrentURIMetaData>{}</CurrentURIMetaData>",
            escaped_url,
            xml_escape(&didl)
        );
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        self.send_soap(&dev.av_transport_url, svc, "SetAVTransportURI", &args)
            .await?;
        Ok(())
    }

    pub async fn play(&self, dev: &DlnaDevice) -> Result<()> {
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        self.send_soap(
            &dev.av_transport_url,
            svc,
            "Play",
            "<InstanceID>0</InstanceID><Speed>1</Speed>",
        )
        .await?;
        Ok(())
    }

    pub async fn pause(&self, dev: &DlnaDevice) -> Result<()> {
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        self.send_soap(
            &dev.av_transport_url,
            svc,
            "Pause",
            "<InstanceID>0</InstanceID>",
        )
        .await?;
        Ok(())
    }

    pub async fn stop(&self, dev: &DlnaDevice) -> Result<()> {
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        match self
            .send_soap(
                &dev.av_transport_url,
                svc,
                "Stop",
                "<InstanceID>0</InstanceID>",
            )
            .await
        {
            Ok(_) => Ok(()),
            Err(first_err) => {
                tokio::time::sleep(Duration::from_millis(100)).await;
                self.send_soap(
                    &dev.av_transport_url,
                    svc,
                    "Stop",
                    "<InstanceID>0</InstanceID>",
                )
                .await
                .map(|_| ())
                .or(Err(first_err))
            }
        }
    }

    pub async fn set_volume(&self, dev: &DlnaDevice, volume_pct: u8) -> Result<()> {
        let Some(rc_url) = dev.rendering_control_url.as_deref() else {
            return Ok(());
        };
        let vol = volume_pct.min(100);
        let args = format!(
            "<InstanceID>0</InstanceID><Channel>Master</Channel><DesiredVolume>{}</DesiredVolume>",
            vol
        );
        let svc = if dev.rendering_control_service_type.is_empty() {
            RENDERING_CONTROL_TYPE
        } else {
            &dev.rendering_control_service_type
        };
        self.send_soap(rc_url, svc, "SetVolume", &args).await?;
        Ok(())
    }

    pub async fn get_transport_state(&self, dev: &DlnaDevice) -> Result<String> {
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        let xml = self
            .send_soap(
                &dev.av_transport_url,
                svc,
                "GetTransportInfo",
                "<InstanceID>0</InstanceID>",
            )
            .await?;
        Ok(extract_xml_tag(&xml, "CurrentTransportState").unwrap_or_default())
    }

    pub async fn get_position_secs(&self, dev: &DlnaDevice) -> Result<Option<f64>> {
        let svc = if dev.av_transport_service_type.is_empty() {
            AV_TRANSPORT_TYPE
        } else {
            &dev.av_transport_service_type
        };
        let xml = self
            .send_soap(
                &dev.av_transport_url,
                svc,
                "GetPositionInfo",
                "<InstanceID>0</InstanceID>",
            )
            .await?;
        Ok(extract_xml_tag(&xml, "RelTime").and_then(|t| parse_upnp_rel_time_secs(&t)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_device_description_resolves_urls() {
        let xml = r#"<?xml version="1.0"?>
<root xmlns="urn:schemas-upnp-org:device-1-0">
  <device>
    <deviceType>urn:schemas-upnp-org:device:MediaRenderer:1</deviceType>
    <friendlyName>Living Room Streamer</friendlyName>
    <manufacturer>WiiM</manufacturer>
    <modelName>WiiM Pro</modelName>
    <UDN>uuid:1234-5678</UDN>
    <serviceList>
      <service>
        <serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType>
        <controlURL>/upnp/control/AVTransport1</controlURL>
      </service>
      <service>
        <serviceType>urn:schemas-upnp-org:service:RenderingControl:1</serviceType>
        <controlURL>/upnp/control/RenderingControl1</controlURL>
      </service>
      <service>
        <serviceType>urn:schemas-upnp-org:service:ConnectionManager:1</serviceType>
        <controlURL>/upnp/control/ConnectionManager1</controlURL>
      </service>
    </serviceList>
  </device>
</root>"#;

        let dev = parse_device_description("http://192.168.1.50:49152/description.xml", xml)
            .expect("should parse MediaRenderer");
        assert_eq!(dev.name, "Living Room Streamer");
        assert_eq!(dev.ip, "192.168.1.50");
        assert_eq!(
            dev.av_transport_url,
            "http://192.168.1.50:49152/upnp/control/AVTransport1"
        );
        assert_eq!(
            dev.rendering_control_url.as_deref(),
            Some("http://192.168.1.50:49152/upnp/control/RenderingControl1")
        );
    }

    #[test]
    fn test_parse_upnp_rel_time_secs() {
        assert_eq!(parse_upnp_rel_time_secs("00:01:23"), Some(83.0));
        assert_eq!(parse_upnp_rel_time_secs("01:02:03.5"), Some(3723.5));
        assert_eq!(parse_upnp_rel_time_secs("NOT_IMPLEMENTED"), None);
    }

    #[test]
    fn test_xml_escape() {
        assert_eq!(xml_escape("A & B <1>"), "A &amp; B &lt;1&gt;");
    }

    #[test]
    fn test_sink_protocol_info_supports_dsd_variants() {
        let dsd_xml = "<Envelope><Body><GetProtocolInfoResponse><Sink>http-get:*:audio/wav:*,http-get:*:audio/x-dsd:*</Sink></GetProtocolInfoResponse></Body></Envelope>";
        assert!(sink_protocol_info_supports_dsd(dsd_xml));

        let dff_xml = "<GetProtocolInfoResponse><Sink>http-get:*:audio/x-dff:*</Sink></GetProtocolInfoResponse>";
        assert!(sink_protocol_info_supports_dsd(dff_xml));

        let wildcard_xml = "<GetProtocolInfoResponse><Sink>http-get:*:audio/wav:*,http-get:*:*:*</Sink></GetProtocolInfoResponse>";
        assert!(sink_protocol_info_supports_dsd(wildcard_xml));

        let pcm_only_xml = "<GetProtocolInfoResponse><Sink>http-get:*:audio/wav:*,http-get:*:audio/flac:*</Sink></GetProtocolInfoResponse>";
        assert!(!sink_protocol_info_supports_dsd(pcm_only_xml));
    }

    #[test]
    fn test_device_known_dsd_capable_detects_eversolo_t8() {
        let t8 = DlnaDevice {
            udn: "uuid:t8".to_string(),
            name: "T8".to_string(),
            model: "T8".to_string(),
            manufacturer: "EVERSOLO".to_string(),
            ip: "192.168.1.88".to_string(),
            location: "http://192.168.1.88:49152/description.xml".to_string(),
            av_transport_url: "http://192.168.1.88:49152/upnp/control/AVTransport1".to_string(),
            av_transport_service_type: AV_TRANSPORT_TYPE.to_string(),
            rendering_control_url: None,
            rendering_control_service_type: RENDERING_CONTROL_TYPE.to_string(),
            connection_manager_url: None,
            connection_manager_service_type: CONNECTION_MANAGER_TYPE.to_string(),
            supports_dsd: false,
        };
        assert!(device_known_dsd_capable(&t8));

        let generic = DlnaDevice {
            name: "Living Room Speaker".to_string(),
            model: "Mini".to_string(),
            manufacturer: "Generic".to_string(),
            ..t8
        };
        assert!(!device_known_dsd_capable(&generic));
    }

    #[test]
    fn test_dlna_display_name_includes_manufacturer_brand() {
        let xml_t8 = r#"<?xml version="1.0"?>
<root xmlns="urn:schemas-upnp-org:device-1-0">
  <device>
    <deviceType>urn:schemas-upnp-org:device:MediaRenderer:1</deviceType>
    <friendlyName>T8</friendlyName>
    <manufacturer>EVERSOLO</manufacturer>
    <modelName>AV Renderer Device</modelName>
    <UDN>uuid:eversolo-t8</UDN>
    <serviceList>
      <service>
        <serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType>
        <controlURL>/upnp/control/AVTransport1</controlURL>
      </service>
    </serviceList>
  </device>
</root>"#;
        let dev = parse_device_description("http://192.168.50.111:49152/desc.xml", xml_t8)
            .expect("should parse T8");
        assert_eq!(dev.display_name(), "EVERSOLO T8");

        let mut already_prefixed = dev.clone();
        already_prefixed.name = "EVERSOLO T8".to_string();
        assert_eq!(already_prefixed.display_name(), "EVERSOLO T8");

        let xml_url_fallback = r#"<?xml version="1.0"?>
<root xmlns="urn:schemas-upnp-org:device-1-0">
  <device>
    <deviceType>urn:schemas-upnp-org:device:MediaRenderer:1</deviceType>
    <friendlyName>T8</friendlyName>
    <manufacturerURL>https://www.eversolo.com</manufacturerURL>
    <modelName>AV Renderer Device</modelName>
    <UDN>uuid:eversolo-t8-url</UDN>
    <serviceList>
      <service>
        <serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType>
        <controlURL>/upnp/control/AVTransport1</controlURL>
      </service>
    </serviceList>
  </device>
</root>"#;
        let dev_url =
            parse_device_description("http://192.168.50.111:49152/desc.xml", xml_url_fallback)
                .expect("should parse T8 with manufacturerURL");
        assert_eq!(dev_url.display_name(), "EVERSOLO T8");

        let mut generic = dev;
        generic.name = "Living Room Speaker".to_string();
        generic.manufacturer = "Generic".to_string();
        assert_eq!(generic.display_name(), "Living Room Speaker");
    }
}
