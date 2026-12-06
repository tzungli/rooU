//! Pure-Rust mDNS (RFC 6762 / RFC 6763) responder advertising `_raop._tcp.local.`
//! so iPhone / iPad / Mac AirPlay discovery sees rooUpscaler on the local network.

use crate::dlna_client::{detect_lan_ipv4_for_target, list_local_ipv4_interfaces};
use anyhow::Result;
use socket2::{Domain, Protocol, SockRef, Socket, Type};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MDNS_PORT: u16 = 5353;
const MDNS_MCAST_IP: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);

/// Fixed 6-byte AirPlay hardware identifier (`"ROOUPS"`), matching the `524F4F555053@` instance prefix.
pub const RAOP_HW_ADDR: [u8; 6] = [0x52, 0x4F, 0x4F, 0x55, 0x50, 0x53];
pub const RAOP_HW_HEX: &str = "524F4F555053";

#[derive(Debug, Clone)]
pub struct RaopMdnsConfig {
    pub instance_prefix: String,
    pub friendly_name: String,
    pub hostname_label: String,
    pub rtsp_port: u16,
    pub has_rsa_key: bool,
}

impl Default for RaopMdnsConfig {
    fn default() -> Self {
        Self {
            instance_prefix: RAOP_HW_HEX.to_string(),
            friendly_name: "rooUpscaler".to_string(),
            hostname_label: "rooupscaler".to_string(),
            rtsp_port: 5000,
            has_rsa_key: false,
        }
    }
}

impl RaopMdnsConfig {
    pub fn service_instance_fqdn(&self) -> String {
        format!(
            "{}@{}._raop._tcp.local.",
            self.instance_prefix, self.friendly_name
        )
    }

    pub fn host_fqdn(&self) -> String {
        format!("{}.local.", self.hostname_label)
    }

    pub fn txt_entries(&self) -> Vec<&'static str> {
        vec![
            "txtvers=1",
            "ch=2",
            "cn=0,1",
            if self.has_rsa_key { "et=0,1" } else { "et=0" },
            "md=0,1,2",
            "pw=false",
            "sr=44100",
            "ss=16",
            "tp=UDP",
            "vs=130.14",
            "am=rooUpscaler1,1",
            "da=true",
            "vn=65537",
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsQuestion {
    pub qname: String,
    pub qtype: u16,
    pub unicast_requested: bool,
}

fn push_dns_name(buf: &mut Vec<u8>, fqdn: &str) {
    let trimmed = fqdn.trim_end_matches('.');
    for label in trimmed.split('.').filter(|s| !s.is_empty()) {
        let bytes = label.as_bytes();
        let len = bytes.len().min(63);
        buf.push(len as u8);
        buf.extend_from_slice(&bytes[..len]);
    }
    buf.push(0);
}

fn read_dns_name(pkt: &[u8], start_pos: usize) -> Option<(String, usize)> {
    let mut labels = Vec::new();
    let mut pos = start_pos;
    let mut end_pos = None;
    let mut jumps = 0usize;

    loop {
        if pos >= pkt.len() || jumps > 16 {
            return None;
        }
        let len = pkt[pos];
        if len == 0 {
            let next = end_pos.unwrap_or(pos + 1);
            return Some((format!("{}.", labels.join(".")), next));
        }
        if (len & 0xC0) == 0xC0 {
            if pos + 1 >= pkt.len() {
                return None;
            }
            let ptr = (((len & 0x3F) as usize) << 8) | (pkt[pos + 1] as usize);
            if end_pos.is_none() {
                end_pos = Some(pos + 2);
            }
            pos = ptr;
            jumps += 1;
            continue;
        }
        if (len & 0xC0) != 0 {
            return None;
        }
        let l = len as usize;
        pos += 1;
        if pos + l > pkt.len() {
            return None;
        }
        labels.push(String::from_utf8_lossy(&pkt[pos..pos + l]).into_owned());
        pos += l;
    }
}

/// Parse DNS query questions (ignores response packets where QR bit `0x8000` is set).
pub fn parse_mdns_questions(pkt: &[u8]) -> Vec<DnsQuestion> {
    if pkt.len() < 12 {
        return Vec::new();
    }
    let flags = u16::from_be_bytes([pkt[2], pkt[3]]);
    if (flags & 0x8000) != 0 {
        return Vec::new();
    }
    let qdcount = u16::from_be_bytes([pkt[4], pkt[5]]) as usize;
    let mut pos = 12usize;
    let mut out = Vec::with_capacity(qdcount.min(16));

    for _ in 0..qdcount.min(32) {
        let Some((qname, next_pos)) = read_dns_name(pkt, pos) else {
            break;
        };
        if next_pos + 4 > pkt.len() {
            break;
        }
        let qtype = u16::from_be_bytes([pkt[next_pos], pkt[next_pos + 1]]);
        let qclass = u16::from_be_bytes([pkt[next_pos + 2], pkt[next_pos + 3]]);
        out.push(DnsQuestion {
            qname: qname.to_ascii_lowercase(),
            qtype,
            unicast_requested: (qclass & 0x8000) != 0,
        });
        pos = next_pos + 4;
    }
    out
}

fn push_rr_header(
    buf: &mut Vec<u8>,
    name: &str,
    rtype: u16,
    cache_flush: bool,
    ttl: u32,
    rdata: &[u8],
) {
    push_dns_name(buf, name);
    buf.extend_from_slice(&rtype.to_be_bytes());
    let rclass: u16 = if cache_flush { 0x8001 } else { 0x0001 };
    buf.extend_from_slice(&rclass.to_be_bytes());
    buf.extend_from_slice(&ttl.to_be_bytes());
    buf.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    buf.extend_from_slice(rdata);
}

/// Build an mDNS response packet advertising `_raop._tcp.local.` -> PTR/SRV/TXT/A.
/// Pass `ttl = 0` to send an RFC 6762 Goodbye packet.
pub fn build_raop_mdns_response(
    cfg: &RaopMdnsConfig,
    ip: Ipv4Addr,
    ttl: u32,
    include_meta_ptr: bool,
) -> Vec<u8> {
    let service_type = "_raop._tcp.local.";
    let instance_fqdn = cfg.service_instance_fqdn();
    let host_fqdn = cfg.host_fqdn();

    let mut answers = Vec::with_capacity(6);

    // PTR: _services._dns-sd._udp.local. -> _raop._tcp.local.
    // PTR: _raop._tcp.local. -> <hw>@<friendly>._raop._tcp.local.
    // SRV / TXT keep RFC 6762 long service TTL (4500s) while A uses host TTL,
    // unless ttl == 0 (RFC 6762 Goodbye packet).
    let (service_ttl, host_ttl) = if ttl == 0 {
        (0, 0)
    } else {
        (ttl.max(4500), ttl)
    };

    if include_meta_ptr {
        let mut meta_rdata = Vec::new();
        push_dns_name(&mut meta_rdata, service_type);
        answers.push((
            "_services._dns-sd._udp.local.".to_string(),
            12u16,
            false,
            service_ttl,
            meta_rdata,
        ));
    }

    // PTR: _raop._tcp.local. -> <hw>@<friendly>._raop._tcp.local.
    let mut ptr_rdata = Vec::new();
    push_dns_name(&mut ptr_rdata, &instance_fqdn);
    answers.push((service_type.to_string(), 12u16, false, service_ttl, ptr_rdata));

    // SRV: <instance> -> host:port
    let mut srv_rdata = Vec::new();
    srv_rdata.extend_from_slice(&0u16.to_be_bytes()); // priority
    srv_rdata.extend_from_slice(&0u16.to_be_bytes()); // weight
    srv_rdata.extend_from_slice(&cfg.rtsp_port.to_be_bytes());
    push_dns_name(&mut srv_rdata, &host_fqdn);
    answers.push((instance_fqdn.clone(), 33u16, true, service_ttl, srv_rdata));

    // TXT: <instance> -> key=val strings
    let mut txt_rdata = Vec::new();
    for kv in cfg.txt_entries() {
        let b = kv.as_bytes();
        let len = b.len().min(255);
        txt_rdata.push(len as u8);
        txt_rdata.extend_from_slice(&b[..len]);
    }
    answers.push((instance_fqdn, 16u16, true, service_ttl, txt_rdata));

    // A: <host>.local. -> IPv4
    answers.push((host_fqdn, 1u16, true, host_ttl, ip.octets().to_vec()));

    let mut pkt = Vec::with_capacity(512);
    pkt.extend_from_slice(&0u16.to_be_bytes()); // Transaction ID = 0
    pkt.extend_from_slice(&0x8400u16.to_be_bytes()); // Standard response, authoritative
    pkt.extend_from_slice(&0u16.to_be_bytes()); // QDCOUNT = 0
    pkt.extend_from_slice(&(answers.len() as u16).to_be_bytes()); // ANCOUNT
    pkt.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
    pkt.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT

    for (name, rtype, flush, rr_ttl, rdata) in answers {
        push_rr_header(&mut pkt, &name, rtype, flush, rr_ttl, &rdata);
    }

    pkt
}

pub fn should_answer_questions(
    questions: &[DnsQuestion],
    cfg: &RaopMdnsConfig,
) -> (bool, bool, bool) {
    let instance_lc = cfg.service_instance_fqdn().to_ascii_lowercase();
    let host_lc = cfg.host_fqdn().to_ascii_lowercase();
    let mut matched = false;
    let mut include_meta = false;
    let mut unicast = false;

    for q in questions {
        let relevant = q.qname == "_services._dns-sd._udp.local."
            || q.qname == "_raop._tcp.local."
            || q.qname == instance_lc
            || q.qname == host_lc;
        if relevant {
            matched = true;
            if q.qname == "_services._dns-sd._udp.local." {
                include_meta = true;
            }
            if q.unicast_requested {
                unicast = true;
            }
        }
    }

    (matched, include_meta, unicast)
}

#[cfg(target_os = "windows")]
pub(crate) fn disable_udp_connreset(sock: &std::net::UdpSocket) {
    use std::os::windows::io::AsRawSocket;

    const SIO_UDP_CONNRESET: u32 = 0x9800_000C;

    #[link(name = "ws2_32")]
    extern "system" {
        fn WSAIoctl(
            s: usize,
            dwIoControlCode: u32,
            lpvInBuffer: *const u8,
            cbInBuffer: u32,
            lpvOutBuffer: *mut u8,
            cbOutBuffer: u32,
            lpcbBytesReturned: *mut u32,
            lpOverlapped: *mut u8,
            lpCompletionRoutine: *mut u8,
        ) -> i32;
    }

    let raw = sock.as_raw_socket() as usize;
    let enable: i32 = 0;
    let mut bytes_returned: u32 = 0;
    unsafe {
        let rc = WSAIoctl(
            raw,
            SIO_UDP_CONNRESET,
            &enable as *const i32 as *const u8,
            std::mem::size_of::<i32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        if rc != 0 {
            tracing::debug!("WSAIoctl(SIO_UDP_CONNRESET) failed: rc={}", rc);
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn disable_udp_connreset(_sock: &std::net::UdpSocket) {}

fn bind_mdns_socket() -> Result<std::net::UdpSocket> {
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    sock.set_reuse_address(true)?;
    #[cfg(unix)]
    let _ = sock.set_reuse_port(true);
    // Keep blocking mode so set_read_timeout sleeps in kernel instead of busy-spinning WouldBlock.
    sock.set_nonblocking(false)?;
    sock.set_multicast_ttl_v4(255)?;
    sock.set_multicast_loop_v4(true)?;

    let addr = SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, MDNS_PORT);
    sock.bind(&addr.into())?;

    let ifaces = list_local_ipv4_interfaces();
    if ifaces.is_empty() {
        let _ = sock.join_multicast_v4(&MDNS_MCAST_IP, &Ipv4Addr::UNSPECIFIED);
    } else {
        for iface in &ifaces {
            if let Err(e) = sock.join_multicast_v4(&MDNS_MCAST_IP, iface) {
                tracing::debug!("mDNS join_multicast_v4 failed on {}: {}", iface, e);
            }
        }
    }

    let std_sock: std::net::UdpSocket = sock.into();
    disable_udp_connreset(&std_sock);
    Ok(std_sock)
}

fn send_multicast_all_ifaces(
    sock: &std::net::UdpSocket,
    cfg: &RaopMdnsConfig,
    ttl: u32,
    include_meta_ptr: bool,
) {
    let mcast_dest = SocketAddr::V4(SocketAddrV4::new(MDNS_MCAST_IP, MDNS_PORT));
    let ifaces = list_local_ipv4_interfaces();
    if ifaces.is_empty() {
        let pkt = build_raop_mdns_response(cfg, Ipv4Addr::LOCALHOST, ttl, include_meta_ptr);
        let _ = sock.send_to(&pkt, mcast_dest);
        return;
    }

    for iface in ifaces {
        if SockRef::from(sock).set_multicast_if_v4(&iface).is_err() {
            continue;
        }
        let pkt = build_raop_mdns_response(cfg, iface, ttl, include_meta_ptr);
        let _ = sock.send_to(&pkt, mcast_dest);
    }
}

/// Spawn the background mDNS responder thread for `_raop._tcp.local.`.
pub fn spawn_raop_mdns_responder(
    cfg: RaopMdnsConfig,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("roo-airplay-mdns".to_string())
        .spawn(move || {
            let sock = match bind_mdns_socket() {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("AirPlay mDNS failed to bind UDP 5353: {}", e);
                    return;
                }
            };
            let _ = sock.set_read_timeout(Some(Duration::from_millis(400)));

            // Initial startup burst (RFC 6762 probing/announcing cadence)
            for delay_ms in [0u64, 250, 750] {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                if delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                }
                send_multicast_all_ifaces(&sock, &cfg, 120, true);
            }

            let mut buf = [0u8; 2048];
            let mut last_announce = Instant::now();
            let mut last_query_reply = Instant::now() - Duration::from_secs(1);

            while !stop.load(Ordering::Relaxed) {
                match sock.recv_from(&mut buf) {
                    Ok((len, peer)) => {
                        let questions = parse_mdns_questions(&buf[..len]);
                        let (matched, include_meta, unicast) =
                            should_answer_questions(&questions, &cfg);
                        if matched && last_query_reply.elapsed() >= Duration::from_millis(80) {
                            last_query_reply = Instant::now();
                            if unicast {
                                if let IpAddr::V4(v4) = peer.ip() {
                                    let lan_ip = detect_lan_ipv4_for_target(&v4.to_string());
                                    let pkt =
                                        build_raop_mdns_response(&cfg, lan_ip, 120, include_meta);
                                    let _ = sock.send_to(&pkt, peer);
                                }
                            }
                            send_multicast_all_ifaces(&sock, &cfg, 120, include_meta);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => {
                        tracing::debug!("mDNS recv error: {}", e);
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }

                if last_announce.elapsed() >= Duration::from_secs(30) {
                    last_announce = Instant::now();
                    send_multicast_all_ifaces(&sock, &cfg, 120, false);
                }
            }

            // Send RFC 6762 Goodbye packets (`ttl = 0`) so senders immediately clear our entry.
            for _ in 0..2 {
                send_multicast_all_ifaces(&sock, &cfg, 0, true);
                std::thread::sleep(Duration::from_millis(40));
            }
        })
        .expect("spawn roo-airplay-mdns")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sample_query(name: &str, qtype: u16, unicast: bool) -> Vec<u8> {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes()); // query flags
        pkt.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT = 1
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        push_dns_name(&mut pkt, name);
        pkt.extend_from_slice(&qtype.to_be_bytes());
        let qclass: u16 = if unicast { 0x8001 } else { 0x0001 };
        pkt.extend_from_slice(&qclass.to_be_bytes());
        pkt
    }

    #[test]
    fn mdns_response_packet_header_and_records() {
        let cfg = RaopMdnsConfig {
            has_rsa_key: true,
            rtsp_port: 5000,
            ..Default::default()
        };
        let pkt = build_raop_mdns_response(&cfg, Ipv4Addr::new(192, 168, 1, 50), 120, true);
        assert!(pkt.len() > 120);
        // Response flags = 0x8400, QDCOUNT = 0, ANCOUNT = 5
        assert_eq!(u16::from_be_bytes([pkt[2], pkt[3]]), 0x8400);
        assert_eq!(u16::from_be_bytes([pkt[4], pkt[5]]), 0);
        assert_eq!(u16::from_be_bytes([pkt[6], pkt[7]]), 5);
        assert!(pkt.windows(10).any(|w| w == b"rooUpscale"));
        assert!(pkt.windows(6).any(|w| w == b"et=0,1"));
        assert!(pkt.ends_with(&[192, 168, 1, 50]));

        fn extract_rr_types_and_ttls(pkt: &[u8]) -> Vec<(u16, u32)> {
            let mut out = Vec::new();
            let ancount = u16::from_be_bytes([pkt[6], pkt[7]]) as usize;
            let mut pos = 12usize;
            for _ in 0..ancount {
                while pos < pkt.len() && pkt[pos] != 0 {
                    pos += 1 + pkt[pos] as usize;
                }
                pos += 1; // skip trailing 0
                let rtype = u16::from_be_bytes([pkt[pos], pkt[pos + 1]]);
                let ttl = u32::from_be_bytes([pkt[pos + 4], pkt[pos + 5], pkt[pos + 6], pkt[pos + 7]]);
                let rdlen = u16::from_be_bytes([pkt[pos + 8], pkt[pos + 9]]) as usize;
                pos += 10 + rdlen;
                out.push((rtype, ttl));
            }
            out
        }

        let rrs = extract_rr_types_and_ttls(&pkt);
        assert_eq!(rrs, vec![(12, 4500), (12, 4500), (33, 4500), (16, 4500), (1, 120)]);

        let goodbye_pkt = build_raop_mdns_response(&cfg, Ipv4Addr::new(192, 168, 1, 50), 0, true);
        let goodbye_rrs = extract_rr_types_and_ttls(&goodbye_pkt);
        assert_eq!(goodbye_rrs, vec![(12, 0), (12, 0), (33, 0), (16, 0), (1, 0)]);
    }

    #[test]
    fn mdns_query_matching_and_unicast_flag() {
        let cfg = RaopMdnsConfig::default();
        let q_pkt = build_sample_query("_raop._tcp.local.", 12, true);
        let qs = parse_mdns_questions(&q_pkt);
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0].qname, "_raop._tcp.local.");
        assert!(qs[0].unicast_requested);
        let (matched, meta, unicast) = should_answer_questions(&qs, &cfg);
        assert!(matched);
        assert!(!meta);
        assert!(unicast);

        let meta_pkt = build_sample_query("_services._dns-sd._udp.local.", 12, false);
        let (m2, meta2, u2) = should_answer_questions(&parse_mdns_questions(&meta_pkt), &cfg);
        assert!(m2);
        assert!(meta2);
        assert!(!u2);
    }
}
