# rooU (rooUpscaler)

AirPlay / DLNA Audio Upscaler built with **Rust + GPUI**.

## Architecture

- `crates/roo-dsp` — Polyphase FIR / Hermite upsampling, minimum-phase conversion, 5th/7th-order DSD modulators, dither, PEQ, convolution, ReplayGain, and real-time DSP pipeline.
- `crates/roo-decoder` — Audio file decoding (`WAV`, `AIFF`, `FLAC`, `DSF`, ISO-BMFF CMAF).
- `crates/roo-output` — Windows WASAPI Exclusive & Shared output controllers and device probing.
- `crates/roo-upscaler` — Native GPUI desktop application, unified `AudioEngine`, HTTP WAV/DSF stream server, and SSDP/UPnP DLNA renderer controller.

## Current Progress

- **Step 1 (Completed)**: Local audio file playback (`WAV/FLAC/DSF/AIFF`), `roo-dsp` PCM (`2x`/`4x`) & DSD (`DSD64 DoP`, `DSD64/128/256 Native DSD`) processing, WASAPI Exclusive & Shared output switching, and GPUI control UI.
- **Step 2 (Completed)**: Built-in Axum HTTP WAV/DSF live stream server, SSDP LAN DLNA MediaRenderer discovery, and UPnP `AVTransport` / `RenderingControl` output streaming.
- **Step 3 (Next)**: DLNA MediaRenderer receiver (`SSDP` + `UPnP SOAP`).
- **Step 4 (Planned)**: AirPlay receiver (`mDNS` + `RTSP/RTP` + `ALAC`).

## Build & Test

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo run -p roo-upscaler
```
