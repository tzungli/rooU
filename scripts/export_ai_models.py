"""Download and export official AP-BWE (24k->48k) and Apollo (44.1k MP3) weights to DirectML-ready ONNX."""

from __future__ import annotations

import os
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def convert_to_fp16_mixed(fp32_path: Path, out_path: Path, use_safe_blocklist: bool = True) -> Path:
    import onnx
    from onnxconverter_common import float16

    if use_safe_blocklist:
        block_list = list(dict.fromkeys([
            *float16.DEFAULT_OP_BLOCK_LIST,
            "LayerNormalization",
            "InstanceNormalization",
            "GroupNormalization",
            "BatchNormalization",
            "Softmax",
            "Log",
            "Sqrt",
            "Pow",
            "ReduceMean",
            "ReduceSum",
            "Div",
            "Sin",
            "Cos",
            "Erf",
            "Exp",
        ]))
    else:
        block_list = list(float16.DEFAULT_OP_BLOCK_LIST)
    model = onnx.load(str(fp32_path))
    try:
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=block_list,
            disable_shape_infer=False,
        )
    except Exception:
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=block_list,
            disable_shape_infer=True,
        )
    onnx.save(model_fp16, str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# 1. AP-BWE (24 kHz -> 48 kHz, True Stereo via independent [1, 513, 129] runs)
# ---------------------------------------------------------------------------

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, layer_scale_init_value: float | None = None):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * 3)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * 3, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if (layer_scale_init_value is not None and layer_scale_init_value > 0)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class ApBweCore(nn.Module):
    def __init__(self, n_fft: int = 1024, channels: int = 512, layers: int = 8):
        super().__init__()
        bins = n_fft // 2 + 1
        scale = 1.0 / layers
        self.conv_pre_mag = nn.Conv1d(bins, channels, 7, 1, padding=3)
        self.norm_pre_mag = nn.LayerNorm(channels, eps=1e-6)
        self.conv_pre_pha = nn.Conv1d(bins, channels, 7, 1, padding=3)
        self.norm_pre_pha = nn.LayerNorm(channels, eps=1e-6)

        self.convnext_mag = nn.ModuleList(
            [ConvNeXtBlock(channels, scale) for _ in range(layers)]
        )
        self.convnext_pha = nn.ModuleList(
            [ConvNeXtBlock(channels, scale) for _ in range(layers)]
        )

        self.norm_post_mag = nn.LayerNorm(channels, eps=1e-6)
        self.norm_post_pha = nn.LayerNorm(channels, eps=1e-6)
        self.linear_post_mag = nn.Linear(channels, bins)
        self.linear_post_pha_r = nn.Linear(channels, bins)
        self.linear_post_pha_i = nn.Linear(channels, bins)

    def forward(self, mag_nb: torch.Tensor, pha_nb: torch.Tensor):
        x_mag = self.conv_pre_mag(mag_nb)
        x_pha = self.conv_pre_pha(pha_nb)
        x_mag = self.norm_pre_mag(x_mag.transpose(1, 2)).transpose(1, 2)
        x_pha = self.norm_pre_pha(x_pha.transpose(1, 2)).transpose(1, 2)

        for conv_block_mag, conv_block_pha in zip(self.convnext_mag, self.convnext_pha):
            x_mag = x_mag + x_pha
            x_pha = x_pha + x_mag
            x_mag = conv_block_mag(x_mag)
            x_pha = conv_block_pha(x_pha)

        x_mag = self.norm_post_mag(x_mag.transpose(1, 2))
        mag_wb = mag_nb + self.linear_post_mag(x_mag).transpose(1, 2)

        x_pha = self.norm_post_pha(x_pha.transpose(1, 2))
        pha_r = self.linear_post_pha_r(x_pha).transpose(1, 2)
        pha_i = self.linear_post_pha_i(x_pha).transpose(1, 2)
        return mag_wb, pha_r, pha_i


def export_ap_bwe() -> Path:
    print("[AP-BWE] Downloading weights/24kto48k/g_24kto48k.safetensors ...")
    ckpt_path = hf_hub_download(
        repo_id="rsxdalv/AP-BWE",
        filename="weights/24kto48k/g_24kto48k.safetensors",
    )
    raw_sd = load_safetensors(ckpt_path)
    # Strip optional prefix if wrapped
    cleaned_sd = {}
    for k, v in raw_sd.items():
        nk = k.removeprefix("module.").removeprefix("generator.")
        cleaned_sd[nk] = v

    model = ApBweCore(n_fft=1024, channels=512, layers=8).eval()
    model.load_state_dict(cleaned_sd, strict=True)

    dummy_mag = torch.randn(2, 513, 129, dtype=torch.float32) * 0.2 - 3.0
    dummy_pha = torch.randn(2, 513, 129, dtype=torch.float32)
    with torch.no_grad():
        ref_mag, ref_pr, ref_pi = model(dummy_mag, dummy_pha)

    out_path = MODELS_DIR / "ap_bwe_24k_48k.onnx"
    # Static Batch=2 FP32 preserves full numerical precision and enables DirectML metacommand fusion.
    torch.onnx.export(
        model,
        (dummy_mag, dummy_pha),
        str(out_path),
        input_names=["mag_nb", "pha_nb"],
        output_names=["mag_wb", "pha_r", "pha_i"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {"mag_nb": dummy_mag.numpy(), "pha_nb": dummy_pha.numpy()},
    )
    err = max(
        float(np.max(np.abs(ort_out[0] - ref_mag.numpy()))),
        float(np.max(np.abs(ort_out[1] - ref_pr.numpy()))),
        float(np.max(np.abs(ort_out[2] - ref_pi.numpy()))),
    )
    print(f"[AP-BWE] Exported FP32 static B=2 {out_path} ({out_path.stat().st_size / 1e6:.2f} MB), cpu_max_err={err:.3e}")
    assert err < 1e-4, f"AP-BWE ONNX CPU validation error too high: {err}"

    if "DmlExecutionProvider" in ort.get_available_providers():
        import time

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        dml_sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["DmlExecutionProvider"])
        dml_out = dml_sess.run(None, {"mag_nb": dummy_mag.numpy(), "pha_nb": dummy_pha.numpy()})
        dml_max = max(
            float(np.max(np.abs(dml_out[0] - ref_mag.numpy()))),
            float(np.max(np.abs(dml_out[1] - ref_pr.numpy()))),
            float(np.max(np.abs(dml_out[2] - ref_pi.numpy()))),
        )
        for _ in range(3):
            dml_sess.run(None, {"mag_nb": dummy_mag.numpy(), "pha_nb": dummy_pha.numpy()})
        t0 = time.perf_counter()
        dml_sess.run(None, {"mag_nb": dummy_mag.numpy(), "pha_nb": dummy_pha.numpy()})
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[AP-BWE] DirectML FP32 static B=2 max_err={dml_max:.3e} | stereo={ms:.2f} ms")
        assert dml_max < 1e-3, f"AP-BWE DirectML validation error too high: {dml_max}"
    return out_path


# ---------------------------------------------------------------------------
# 2. Apollo (44.1 kHz MP3 Music Restoration, [1, 442, 101] STFT core)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dimension: int, groups: int = 1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.groups = groups
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, t = x.shape
        x_g = x.reshape(b, self.groups, -1, t)
        x_norm = x_g * torch.rsqrt(x_g.pow(2).mean(dim=2, keepdim=True) + self.eps)
        return x_norm.reshape(b, n, t) * self.weight.reshape(1, -1, 1)


class RoformerOnnx(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_head: int = 8, theta: int = 10000, window: int = 100):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size // num_head
        self.num_head = num_head
        self.theta = theta
        self.window = window
        self.scale = float(self.hidden_size) ** -0.5

        freq = 1.0 / (self.theta ** (torch.arange(0, self.hidden_size, 2)[: (self.hidden_size // 2)] / self.hidden_size))
        freq = freq.reshape(1, -1)
        pos = torch.arange(0, self.window).reshape(-1, 1)
        cos_f = torch.cos(pos * freq)
        sin_f = torch.sin(pos * freq)
        cos_freq = torch.stack([cos_f, cos_f], dim=-1).reshape(self.window, self.hidden_size)
        sin_freq = torch.stack([sin_f, sin_f], dim=-1).reshape(self.window, self.hidden_size)
        self.register_buffer("cos_freq", cos_freq)
        self.register_buffer("sin_freq", sin_freq)
        self.register_buffer("reverse_sign", torch.tensor([-1.0, 1.0], dtype=torch.float32).reshape(1, 1, 1, 2))

        self.input_norm = RMSNorm(self.input_size)
        self.input_drop = nn.Identity()
        self.weight = nn.Conv1d(self.input_size, self.hidden_size * self.num_head * 3, 1, bias=False)
        self.output = nn.Conv1d(self.hidden_size * self.num_head, self.input_size, 1, bias=False)
        self.MLP = nn.Sequential(
            RMSNorm(self.input_size),
            nn.Conv1d(self.input_size, self.input_size * 8, 1, bias=False),
            nn.SiLU(),
        )
        self.MLP_output = nn.Conv1d(self.input_size * 4, self.input_size, 1, bias=False)

    def _add_rotary_sequence(self, feature: torch.Tensor) -> torch.Tensor:
        # feature shape: (B, H, T, D), where T <= self.window
        b, h, t, d = feature.shape
        cos_f = self.cos_freq[:t].unsqueeze(0).unsqueeze(0)
        sin_f = self.sin_freq[:t].unsqueeze(0).unsqueeze(0)
        pairs = feature.reshape(b, h, t, d // 2, 2)
        p0 = pairs[..., 0]
        p1 = pairs[..., 1]
        neg_swapped = torch.stack((-p1, p0), dim=-1).reshape(b, h, t, d)
        return feature * cos_f + neg_swapped * sin_f

    def forward(self, x: torch.Tensor):
        b, _, t = x.shape
        w = self.weight(self.input_norm(x)).reshape(b, self.num_head, self.hidden_size * 3, t).transpose(-2, -1)
        q, k, v = torch.split(w, self.hidden_size, dim=-1)
        q_rot = self._add_rotary_sequence(q)
        k_rot = self._add_rotary_sequence(k)

        attn_scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(-2, -1).reshape(b, -1, t)
        out = self.output(attn_out) + x

        mlp_out = self.MLP(out)
        gate, z = torch.chunk(mlp_out, 2, dim=1)
        out = out + self.MLP_output(F.silu(gate) * z)
        return out


class ConvActNorm1d(nn.Module):
    def __init__(self, in_channel: int, hidden_channel: int, kernel: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channel, in_channel, kernel, padding=(kernel - 1) // 2, groups=in_channel),
            RMSNorm(in_channel),
            nn.Conv1d(in_channel, hidden_channel, 1),
            nn.SiLU(),
            nn.Conv1d(hidden_channel, in_channel, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


class ICB(nn.Module):
    def __init__(self, in_channel: int, kernel: int = 7):
        super().__init__()
        self.blocks = nn.Sequential(
            ConvActNorm1d(in_channel, in_channel * 4, kernel),
            ConvActNorm1d(in_channel, in_channel * 4, kernel),
            ConvActNorm1d(in_channel, in_channel * 4, kernel),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class BSNet(nn.Module):
    def __init__(self, feature_dim: int, kernel: int = 7):
        super().__init__()
        self.band_net = RoformerOnnx(feature_dim, feature_dim, num_head=8, window=100)
        self.seq_net = ICB(feature_dim, kernel=kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, nband, n, t = x.shape
        band_input = x.permute(0, 3, 2, 1).reshape(b * t, n, nband)
        band_output = self.band_net(band_input)
        band_output = band_output.reshape(b, t, n, nband).permute(0, 3, 2, 1)
        return self.seq_net(band_output.reshape(b * nband, n, t)).reshape(b, nband, n, t)


class SafeGlu(nn.Module):
    """Explicit slice+sigmoid GLU to avoid DirectML GLU kernel numerical corruption."""

    def __init__(self, half_c: int):
        super().__init__()
        self.half_c = half_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, : self.half_c, :] * torch.sigmoid(x[:, self.half_c :, :])


class ApolloCore(nn.Module):
    def __init__(self, sr: int = 44100, win_ms: int = 20, feature_dim: int = 256, layer: int = 6):
        super().__init__()
        self.win = int(sr * win_ms // 1000)  # 882
        self.enc_dim = self.win // 2 + 1     # 442
        self.feature_dim = feature_dim
        self.eps = torch.finfo(torch.float32).eps

        bandwidth = int(self.win / 160)      # 5
        self.band_width = [bandwidth] * 79
        self.band_width.append(self.enc_dim - sum(self.band_width))  # 47
        self.nband = len(self.band_width)  # 80

        self.BN = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(bw * 2 + 1),
                    nn.Conv1d(bw * 2 + 1, feature_dim, 1),
                )
                for bw in self.band_width
            ]
        )
        self.net = nn.Sequential(*[BSNet(feature_dim) for _ in range(layer)])
        self.output = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(feature_dim),
                    nn.Conv1d(feature_dim, bw * 4, 1),
                    SafeGlu(bw * 2),
                )
                for bw in self.band_width
            ]
        )

    def forward(self, spec_re: torch.Tensor, spec_im: torch.Tensor):
        # spec_re, spec_im: [1, 442, T]
        b, _, t = spec_re.shape
        subband_features = []
        band_idx = 0
        for i, bw in enumerate(self.band_width):
            re_i = spec_re[:, band_idx : band_idx + bw, :]
            im_i = spec_im[:, band_idx : band_idx + bw, :]
            pow_i = torch.sqrt((re_i * re_i + im_i * im_i).sum(dim=1, keepdim=True) + self.eps)
            norm_re = re_i / pow_i
            norm_im = im_i / pow_i
            concat = torch.cat([norm_re, norm_im, torch.log(pow_i)], dim=1)
            subband_features.append(self.BN[i](concat))
            band_idx += bw

        feat = torch.stack(subband_features, dim=1)  # [1, 80, 256, T]
        feat = self.net(feat)

        out_re = []
        out_im = []
        for i, bw in enumerate(self.band_width):
            ri = self.output[i](feat[:, i]).reshape(b, 2, bw, t)
            out_re.append(ri[:, 0])
            out_im.append(ri[:, 1])
        return torch.cat(out_re, dim=1), torch.cat(out_im, dim=1)


def export_apollo() -> Path:
    print("[Apollo] Downloading Lew Universal weights (patriotyk/Apollo weights/apollo_model_uni.ckpt) ...")
    ckpt_path = hf_hub_download(
        repo_id="patriotyk/Apollo",
        repo_type="space",
        filename="weights/apollo_model_uni.ckpt",
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw_sd = ckpt["model_state_dict"]
    else:
        raw_sd = ckpt

    cleaned_sd = {}
    for k, v in raw_sd.items():
        nk = k.removeprefix("audio_model.").removeprefix("module.")
        # Ignore buffer mismatches that we recomputed cleanly
        if nk.endswith(".cos_freq") or nk.endswith(".sin_freq"):
            continue
        cleaned_sd[nk] = v

    model = ApolloCore(sr=44100, win_ms=20, feature_dim=384, layer=6).eval()
    missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
    real_missing = [k for k in missing if not (k.endswith(".cos_freq") or k.endswith(".sin_freq") or k.endswith(".reverse_sign"))]
    print(f"[Apollo] Loaded state dict (real_missing={real_missing}, unexpected={unexpected})")
    assert not real_missing, f"Missing Apollo weights: {real_missing}"

    dummy_re = torch.randn(2, 442, 101, dtype=torch.float32) * 0.1
    dummy_im = torch.randn(2, 442, 101, dtype=torch.float32) * 0.1
    with torch.no_grad():
        ref_re, ref_im = model(dummy_re, dummy_im)

    fp32_path = MODELS_DIR / "apollo_fp32_tmp.onnx"
    out_path = MODELS_DIR / "apollo.onnx"
    torch.onnx.export(
        model,
        (dummy_re, dummy_im),
        str(fp32_path),
        input_names=["spec_re", "spec_im"],
        output_names=["est_re", "est_im"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    convert_to_fp16_mixed(fp32_path, out_path, use_safe_blocklist=True)
    fp32_path.unlink(missing_ok=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {"spec_re": dummy_re.numpy(), "spec_im": dummy_im.numpy()},
    )
    assert all(np.all(np.isfinite(o)) for o in ort_out), "Apollo CPU FP16 produced non-finite output"
    err = max(
        float(np.max(np.abs(ort_out[0] - ref_re.numpy()))),
        float(np.max(np.abs(ort_out[1] - ref_im.numpy()))),
    )
    mean_err = max(
        float(np.mean(np.abs(ort_out[0] - ref_re.numpy()))),
        float(np.mean(np.abs(ort_out[1] - ref_im.numpy()))),
    )
    print(f"[Apollo] Exported FP16 B=2 {out_path} ({out_path.stat().st_size / 1e6:.2f} MB), cpu_mean_err={mean_err:.3e}, cpu_max_err={err:.3e}")
    assert mean_err < 5e-3, f"Apollo ONNX CPU validation error too high: {mean_err}"

    if "DmlExecutionProvider" in ort.get_available_providers():
        import time

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        dml_sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["DmlExecutionProvider"])
        dml_out = dml_sess.run(
            None,
            {"spec_re": dummy_re.numpy(), "spec_im": dummy_im.numpy()},
        )
        assert all(np.all(np.isfinite(o)) for o in dml_out), "Apollo DirectML FP16 produced non-finite output"
        dml_mean = max(
            float(np.mean(np.abs(dml_out[0] - ref_re.numpy()))),
            float(np.mean(np.abs(dml_out[1] - ref_im.numpy()))),
        )
        dml_err = max(
            float(np.max(np.abs(dml_out[0] - ref_re.numpy()))),
            float(np.max(np.abs(dml_out[1] - ref_im.numpy()))),
        )
        for _ in range(3):
            dml_sess.run(None, {"spec_re": dummy_re.numpy(), "spec_im": dummy_im.numpy()})
        t0 = time.perf_counter()
        dml_sess.run(None, {"spec_re": dummy_re.numpy(), "spec_im": dummy_im.numpy()})
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[Apollo] DirectML FP16 B=2 mean_err={dml_mean:.3e}, max_err={dml_err:.3e} | stereo={ms:.2f} ms")
        assert dml_mean < 5e-3, f"Apollo DirectML validation error too high: {dml_mean}"

    return out_path


# ---------------------------------------------------------------------------
# 3. UniverSR (24 kHz -> 48 kHz Vocoder-Free Flow Matching, 3-step Midpoint)
# ---------------------------------------------------------------------------


class UniverSRTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 128, mode: str = "learnable", time_scale: float = 1.0):
        super().__init__()
        self.dim = dim
        self.half_dim = dim // 2
        self.mode = mode
        self.time_scale = time_scale
        if self.mode == "learnable":
            self.weights = nn.Parameter(torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1)
        freqs = t * self.weights * 2.0 * math.pi
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1) * math.sqrt(2.0)


class UniverSRGRN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.sqrt(x.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-12)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class UniverSRLayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class UniverSRBlock(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, padding_mode="reflect")
        self.norm = UniverSRLayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = UniverSRGRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x).permute(0, 3, 1, 2)
        return inp + x


class UniverSRBlockWithEmbedding(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0, time_embed_dim: int = 128):
        super().__init__()
        self.block = UniverSRBlock(dim, drop_path)
        self.time_adapter = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, dim),
        )

    def forward(self, x: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:
        te = self.time_adapter(t_embed).unsqueeze(-1).unsqueeze(-1)
        return self.block(x + te)


class UniverSREncoderBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [UniverSRBlockWithEmbedding(dim_in, drop_path, time_embed_dim) for _ in range(num_blocks)]
        )
        self.downsampler = nn.Sequential(
            UniverSRLayerNorm(dim_in, eps=1e-6, data_format="channels_first"),
            nn.Conv2d(dim_in, dim_out, kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, t_emb)
        return self.downsampler(x)


class UniverSRMidcoder(nn.Module):
    def __init__(self, dim: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [UniverSRBlockWithEmbedding(dim, drop_path, time_embed_dim) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, t_emb)
        return x


class UniverSRDecoderBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_blocks: int, drop_path: float, time_embed_dim: int):
        super().__init__()
        self.upsampler = nn.ConvTranspose2d(dim_in, dim_out, kernel_size=2, stride=2)
        self.blocks = nn.ModuleList(
            [UniverSRBlockWithEmbedding(dim_out, drop_path, time_embed_dim) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.upsampler(x)
        for block in self.blocks:
            x = block(x, t_emb)
        return x


class UniverSRConditioningEncoder2D(nn.Module):
    def __init__(self, cond_dim: int, num_blocks: int = 3):
        super().__init__()
        self.cond_dim = cond_dim
        self.film_generator = nn.Linear(cond_dim, 4)
        self.head = nn.Conv2d(2, cond_dim, kernel_size=1)
        self.sr_adapter = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim * 2),
        )
        self.blocks = nn.Sequential(*[UniverSRBlock(dim=cond_dim) for _ in range(num_blocks)])

    def forward(self, y_lr: torch.Tensor, f_emb_lr: torch.Tensor, sr_emb: torch.Tensor) -> torch.Tensor:
        fp = self.film_generator(f_emb_lr)
        gamma, beta = fp[:, :2], fp[:, 2:]
        gamma = gamma.transpose(0, 1).unsqueeze(0).unsqueeze(-1)
        beta = beta.transpose(0, 1).unsqueeze(0).unsqueeze(-1)
        z = self.head(y_lr * gamma + beta)

        sr_fp = self.sr_adapter(sr_emb)
        srg, srb = sr_fp[:, : self.cond_dim], sr_fp[:, self.cond_dim :]
        z = z * srg.unsqueeze(-1).unsqueeze(-1) + srb.unsqueeze(-1).unsqueeze(-1)
        z = self.blocks(z)
        return z.mean(dim=2)  # [B, D, T]


class UniverSRFreqPosEnc(nn.Module):
    def __init__(self, num_bins: int, emb_dim: int):
        super().__init__()
        pe = torch.zeros(num_bins, emb_dim)
        position = torch.arange(num_bins, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, emb_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / emb_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self) -> torch.Tensor:
        return self.pe


class UniverSRConvNeXtUNetCond(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        dims: list[int] = [96, 192, 384, 768],
        depths: list[int] = [2, 2, 4, 2],
        drop_path: float = 0.0,
        time_dim: int = 256,
        cond_dim: int = 384,
        total_freq_bins: int = 512,
        hr_freq_bins: int = 432,
        feature_enc_layers: int = 4,
        cond_dropout_prob: float = 0.1,
        sr_to_lr_bins: dict[int, int] = {8: 80, 12: 128, 16: 170, 24: 256},
    ):
        super().__init__()
        self.strides = 2 ** len(dims)
        self.time_embedder = UniverSRTimeEmbedding(dim=time_dim)
        self.total_freq_bins = total_freq_bins
        self.hr_freq_bins = hr_freq_bins
        self.sr_to_lr_bins = sr_to_lr_bins
        self.sr_values_list = sorted(list(sr_to_lr_bins.keys()))
        self.sr_to_idx = {sr: i for i, sr in enumerate(self.sr_values_list)}
        self.sr_embedder = nn.Embedding(len(self.sr_values_list), cond_dim)
        self.cond_dropout_prob = cond_dropout_prob
        self.cond_dim = cond_dim
        self.uncond_emb = nn.Parameter(torch.randn(cond_dim))
        self.sr_projector = nn.Linear(cond_dim, time_dim)

        self.freq_pos_enc = UniverSRFreqPosEnc(num_bins=total_freq_bins, emb_dim=cond_dim)
        self.film_generator = nn.Linear(cond_dim, cond_dim * 2)
        self.conditioning_encoder = UniverSRConditioningEncoder2D(cond_dim=cond_dim, num_blocks=feature_enc_layers)

        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels + cond_dim, dims[0], kernel_size=1),
            UniverSRLayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(len(depths)):
            dim_in = dims[i]
            dim_out = dims[i + 1] if i + 1 < len(dims) else dims[i]
            self.encoders.append(UniverSREncoderBlock(dim_in, dim_out, depths[i], drop_path, time_dim))
        self.midcoder = UniverSRMidcoder(dims[-1], depths[-1], drop_path, time_dim)
        for i in reversed(range(len(depths))):
            dim_in = dims[i + 1] if i + 1 < len(dims) else dims[i]
            dim_out = dims[i]
            self.decoders.append(UniverSRDecoderBlock(dim_in, dim_out, depths[i], drop_path, time_dim))
        self.final_conv = nn.Conv2d(dims[0], out_channels, kernel_size=1)


class UniverSRCondWrapper(nn.Module):
    """Conditioning encoder: y_lr [1, 2, 256, 64] -> y_cond [1, 384, 1, 64]."""

    def __init__(self, core: UniverSRConvNeXtUNetCond):
        super().__init__()
        self.core = core
        self.sr_idx = core.sr_to_idx[24]
        self.lr_bins = core.sr_to_lr_bins[24]

    def forward(self, y_lr: torch.Tensor) -> torch.Tensor:
        pe_low = self.core.freq_pos_enc()[: self.lr_bins, :]
        sr_emb = self.core.sr_embedder.weight[self.sr_idx : self.sr_idx + 1]
        return self.core.conditioning_encoder(y_lr, pe_low, sr_emb).unsqueeze(2)


class UniverSRStepWrapper(nn.Module):
    """Single ODE velocity step with CFG (guidance_scale=1.5): (x_t, t, y_cond) -> v."""

    def __init__(self, core: UniverSRConvNeXtUNetCond, guidance_scale: float = 1.5):
        super().__init__()
        self.core = core
        self.guidance_scale = guidance_scale
        self.sr_idx = core.sr_to_idx[24]
        self.hf_start = core.total_freq_bins - core.hr_freq_bins

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, y_cond: torch.Tensor) -> torch.Tensor:
        b = y_cond.shape[0]
        pe_high = self.core.freq_pos_enc()[self.hf_start :, :]
        sr_emb = self.core.sr_embedder.weight[self.sr_idx : self.sr_idx + 1]
        sr_proj = self.core.sr_projector(sr_emb)

        fp_hi = self.core.film_generator(pe_high)
        gh, bh = fp_hi[:, : self.core.cond_dim], fp_hi[:, self.core.cond_dim :]
        gh = gh.transpose(0, 1).unsqueeze(0).unsqueeze(-1)
        bh = bh.transpose(0, 1).unsqueeze(0).unsqueeze(-1)

        y_uncond = self.core.uncond_emb.reshape(1, self.core.cond_dim, 1, 1).expand(
            b, self.core.cond_dim, 1, y_cond.shape[-1]
        )
        y_pair = torch.cat([y_cond, y_uncond], dim=0)
        x_pair = torch.cat([x_t, x_t], dim=0)
        t_pair = torch.cat([t, t], dim=0)

        spatial_cond = y_pair * gh + bh
        t_embed = self.core.time_embedder(t_pair) + sr_proj
        h = torch.cat([x_pair, spatial_cond], dim=1)
        h = self.core.init_conv(h)
        skips = [h]
        for enc in self.core.encoders:
            h = enc(h, t_embed)
            skips.append(h)
        h = self.core.midcoder(h, t_embed)
        for dec in self.core.decoders:
            h = dec(h + skips.pop(), t_embed)
        v_pair = self.core.final_conv(h + skips.pop())
        v_cond, v_uncond = torch.chunk(v_pair, 2, dim=0)
        return (1.0 - self.guidance_scale) * v_uncond + self.guidance_scale * v_cond


def export_universr() -> tuple[Path, Path]:
    print("[UniverSR] Downloading config.yaml and pytorch_model.bin ...")
    cfg_path = hf_hub_download(repo_id="woongzip1/universr-audio", filename="config.yaml")
    ckpt_path = hf_hub_download(repo_id="woongzip1/universr-audio", filename="pytorch_model.bin")
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    core = UniverSRConvNeXtUNetCond(**cfg["model"]).eval()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing, unexpected = core.load_state_dict(sd, strict=True)
    print(f"[UniverSR] Loaded state dict (missing={missing}, unexpected={unexpected})")

    cond_mod = UniverSRCondWrapper(core).eval()
    step_mod = UniverSRStepWrapper(core, guidance_scale=1.5).eval()

    dummy_y = torch.randn(2, 2, 256, 64, dtype=torch.float32) * 0.2
    dummy_x = torch.randn(2, 2, 432, 64, dtype=torch.float32)
    dummy_t = torch.tensor([0.25, 0.25], dtype=torch.float32)
    with torch.no_grad():
        ref_cond = cond_mod(dummy_y)
        ref_v = step_mod(dummy_x, dummy_t, ref_cond)

    cond_path = MODELS_DIR / "universr_cond.onnx"
    step_path = MODELS_DIR / "universr_step.onnx"
    # Static Batch=2 FP32 avoids DirectML FP16 NaN on quiet/sparse inputs while cutting stereo latency.
    torch.onnx.export(
        cond_mod,
        (dummy_y,),
        str(cond_path),
        input_names=["y_lr"],
        output_names=["y_cond"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.onnx.export(
        step_mod,
        (dummy_x, dummy_t, ref_cond),
        str(step_path),
        input_names=["x_t", "t", "y_cond"],
        output_names=["v"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    import onnxruntime as ort

    c_cpu = ort.InferenceSession(str(cond_path), providers=["CPUExecutionProvider"])
    c_out = c_cpu.run(None, {"y_lr": dummy_y.numpy()})[0]
    assert np.all(np.isfinite(c_out)), "UniverSR cond CPU FP32 produced non-finite output"
    c_mean_err = float(np.mean(np.abs(c_out - ref_cond.numpy())))
    c_err = float(np.max(np.abs(c_out - ref_cond.numpy())))

    s_cpu = ort.InferenceSession(str(step_path), providers=["CPUExecutionProvider"])
    s_out = s_cpu.run(None, {"x_t": dummy_x.numpy(), "t": dummy_t.numpy(), "y_cond": ref_cond.numpy()})[0]
    assert np.all(np.isfinite(s_out)), "UniverSR step CPU FP32 produced non-finite output"
    s_mean_err = float(np.mean(np.abs(s_out - ref_v.numpy())))
    s_err = float(np.max(np.abs(s_out - ref_v.numpy())))
    print(
        f"[UniverSR] Exported static B=2 {cond_path.name} FP32 ({cond_path.stat().st_size / 1e6:.2f} MB, mean={c_mean_err:.3e}, max={c_err:.3e}) "
        f"+ {step_path.name} FP32 ({step_path.stat().st_size / 1e6:.2f} MB, mean={s_mean_err:.3e}, max={s_err:.3e})"
    )
    assert c_err < 1e-4 and s_err < 1e-4, f"CPU validation failed: {c_err}, {s_err}"

    if "DmlExecutionProvider" in ort.get_available_providers():
        import time

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        c_dml = ort.InferenceSession(str(cond_path), sess_options=so, providers=["DmlExecutionProvider"])
        s_dml = ort.InferenceSession(str(step_path), sess_options=so, providers=["DmlExecutionProvider"])
        cd_out = c_dml.run(None, {"y_lr": dummy_y.numpy()})[0]
        sd_out = s_dml.run(None, {"x_t": dummy_x.numpy(), "t": dummy_t.numpy(), "y_cond": ref_cond.numpy()})[0]
        assert np.all(np.isfinite(cd_out)) and np.all(np.isfinite(sd_out)), "UniverSR DirectML produced non-finite output"
        quiet_y = np.full((2, 2, 256, 64), 0.01, dtype=np.float32)
        cd_quiet = c_dml.run(None, {"y_lr": quiet_y})[0]
        assert np.all(np.isfinite(cd_quiet)), "UniverSR cond DirectML produced non-finite output on quiet_0.01"
        cd_err = float(np.max(np.abs(cd_out - ref_cond.numpy())))
        sd_err = float(np.max(np.abs(sd_out - ref_v.numpy())))

        # Warmup + measure 1x cond + 4x step (2-step Midpoint True Stereo static B=2)
        for _ in range(2):
            cd_out = c_dml.run(None, {"y_lr": dummy_y.numpy()})[0]
            for st in range(4):
                t_arr = np.array([st * 0.25, st * 0.25], dtype=np.float32)
                s_dml.run(None, {"x_t": dummy_x.numpy(), "t": t_arr, "y_cond": cd_out})
        t0 = time.perf_counter()
        cd_out = c_dml.run(None, {"y_lr": dummy_y.numpy()})[0]
        for st in range(4):
            t_arr = np.array([st * 0.25, st * 0.25], dtype=np.float32)
            s_dml.run(None, {"x_t": dummy_x.numpy(), "t": t_arr, "y_cond": cd_out})
        ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[UniverSR] DirectML static B=2 cond_max={cd_err:.3e}, "
            f"step_max={sd_err:.3e} | quiet_0.01=finite | 2-step Midpoint True Stereo={ms:.2f} ms"
        )
        assert cd_err < 1e-3 and sd_err < 1e-3, f"DirectML error too high: {cd_err}, {sd_err}"

    return cond_path, step_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "ap-bwe", "apollo", "universr"], default="all")
    args = parser.parse_args()
    if args.only in ("all", "ap-bwe"):
        export_ap_bwe()
    if args.only in ("all", "apollo"):
        export_apollo()
    if args.only in ("all", "universr"):
        export_universr()
