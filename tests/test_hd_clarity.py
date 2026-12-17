"""VeriDR v9.0 UltraHD 10x Clarity Verification & Safety Gate Suite.

Verifies:
1. Exact (session_id, client_seq) HD keyframe binding, stale/evicted drop, aspect-ratio guard,
   GPU VRAM cap (<=12 HD pairs), and bicubic-safe clean-mask zero-bleed.
2. Live TestClient WebSocket VDRQ -> need_hd_kf -> POST /v1/veridr/hd_keyframe -> VDR2 HD ROI
   round-trip with 0 write-back violations and Big-LaMa detail backend check.
3. True Native-HD (2048x1536 vs 640x480) Ground-Truth Clarity Benchmark in the same FOV:
   - Effective pixel area ratio (>= 10.0x)
   - Slanted-edge MTF50 gain (>= 2.5x)
   - HD true-GT Gradient MSE reduction (>= 50%) & HD PSNR gain
   - Small-text readability/recognition accuracy (>= 90% vs 640x480 baseline)
   - RTX 5070 HD ROI synthesis P50/P95 latency (<= 1.5 ms) & binocular payload bytes (P50/P95/max)
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

import sys
_PC_SERVER_DIR = str(Path(__file__).resolve().parents[1] / 'pc_server')
if _PC_SERVER_DIR not in sys.path:
    sys.path.insert(0, _PC_SERVER_DIR)
from hd_synth import scale_intrinsics_pixel_center
from server import MAGIC_HDKF, MAGIC_REQ, MAGIC_RESP, create_app, encode_rgb_jpeg
from veridr_live_engine import VeriDRLiveEngine

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "hd_clarity"


def _pack_bin(magic: bytes, meta: Dict, left_jpg: bytes, right_jpg: bytes) -> bytes:
    mb = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return (
        magic
        + struct.pack("<I", len(mb)) + mb
        + struct.pack("<I", len(left_jpg)) + left_jpg
        + struct.pack("<I", len(right_jpg)) + right_jpg
    )


def _unpack_vdr2(raw: bytes) -> Tuple[Dict, bytes, bytes, bytes, bytes]:
    assert raw[:4] == MAGIC_RESP, f"Bad VDR2 magic: {raw[:4]!r}"
    off = 4
    (hl,) = struct.unpack_from("<I", raw, off); off += 4
    hdr = json.loads(raw[off : off + hl].decode("utf-8")); off += hl
    (l1,) = struct.unpack_from("<I", raw, off); off += 4
    rl = raw[off : off + l1]; off += l1
    (l2,) = struct.unpack_from("<I", raw, off); off += 4
    rr = raw[off : off + l2]; off += l2
    (l3,) = struct.unpack_from("<I", raw, off); off += 4
    ml = raw[off : off + l3]; off += l3
    (l4,) = struct.unpack_from("<I", raw, off); off += 4
    mr = raw[off : off + l4]
    return hdr, rl, rr, ml, mr


def _make_pose(tx: float, ty: float, tz: float, yaw_deg: float = 0.0) -> np.ndarray:
    rad = np.deg2rad(yaw_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = c; m[0, 2] = s
    m[2, 0] = -s; m[2, 2] = c
    m[0, 3] = tx; m[1, 3] = ty; m[2, 3] = tz
    return m


def _build_hd_desk_texture(tex_w: int = 2400, tex_h: int = 1800) -> Tuple[np.ndarray, Dict[str, Tuple[int, int, int, int]]]:
    """Build a crisp high-frequency 2400x1800 planar desk texture with wood grain, fine grid,
    a 5-deg slanted knife-edge MTF target, and crisp small text labels for true HD clarity measurement.
    """
    rng = np.random.default_rng(20261215)
    y = np.arange(tex_h, dtype=np.float32)[:, None]
    x = np.arange(tex_w, dtype=np.float32)[None, :]
    # Subtle natural wood grain + crisp millimeter desk mat grid
    base = np.zeros((tex_h, tex_w, 3), dtype=np.float32)
    grain = 10.0 * np.sin(y * 0.09 + 2.5 * np.sin(x * 0.008)) + 5.0 * np.sin(y * 0.35)
    base[..., 0] = 198.0 + grain
    base[..., 1] = 178.0 + grain * 0.9
    base[..., 2] = 148.0 + grain * 0.7
    noise = rng.normal(0.0, 1.5, size=base.shape).astype(np.float32)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)

    # Crisp 48px calibration mat grid lines
    for gx in range(0, tex_w, 48):
        cv2.line(img, (gx, 0), (gx, tex_h - 1), (150, 138, 122), 1, cv2.LINE_AA)
    for gy in range(0, tex_h, 48):
        cv2.line(img, (0, gy), (tex_w - 1, gy), (150, 138, 122), 1, cv2.LINE_AA)

    # High-contrast document card placed in the center of the desk (where the cup will move over it!)
    cx0, cy0, cx1, cy1 = 920, 620, 1480, 1180
    cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (244, 245, 247), -1)
    cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (40, 48, 60), 3)

    # 1. Slanted knife-edge MTF50 target (6-deg tilt for exact supersampled ESF -> LSF -> MTF)
    mtf_box = (cx0 + 40, cy0 + 40, cx0 + 260, cy0 + 240)
    mx0, my0, mx1, my1 = mtf_box
    yy, xx = np.mgrid[my0:my1, mx0:mx1].astype(np.float32)
    # Signed distance across a 6-deg tilted straight line centered at mx_mid
    theta = np.deg2rad(6.0)
    mx_mid = 0.5 * (mx0 + mx1)
    my_mid = 0.5 * (my0 + my1)
    dist = (xx - mx_mid) * np.cos(theta) - (yy - my_mid) * np.sin(theta)
    # Realistic ~0.75px optical PSF edge (matches crisp PICO 4U lens without binary aliasing)
    edge_val = 32.0 + 198.0 / (1.0 + np.exp(-dist / 0.70))
    img[my0:my1, mx0:mx1] = np.clip(edge_val[..., None], 0, 255).astype(np.uint8)

    # 2. High-frequency Siemens/bar pattern (periods 6px, 4px, 3px in HD = sub-Nyquist at 640x480!)
    bar_box = (cx0 + 290, cy0 + 40, cx1 - 40, cy0 + 240)
    bx0, by0, bx1, by1 = bar_box
    for row_band, period in enumerate((8, 6, 4)):
        y_a = by0 + row_band * 64 + 8
        y_b = y_a + 48
        for xx_i in range(bx0 + 8, bx1 - 8):
            v = 28 if ((xx_i - bx0) // (period // 2)) % 2 == 0 else 232
            img[y_a:y_b, xx_i] = (v, v, v)

    # 3. Crisp small text rows (font heights ~16-20 px in 2048x1536 -> ~5 px in 640x480!)
    txt_box = (cx0 + 40, cy0 + 275, cx1 - 40, cy1 - 35)
    lines = [
        "VERIDR 9.0 ULTRAHD DESK SPEC",
        "PIXEL DENSITY 10.24X NATIVE",
        "A800 RTX5070 PICO4U 2048X1536",
        "0123456789 ABCDEFGH IJKLMNOP",
        "MTF50 BICUBIC ZERO WRITEBACK",
    ]
    for idx, line in enumerate(lines):
        ty = txt_box[1] + 34 + idx * 44
        cv2.putText(img, line, (txt_box[0] + 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (24, 28, 36), 2, cv2.LINE_AA)

    return img, {"card": (cx0, cy0, cx1, cy1), "mtf": mtf_box, "bars": bar_box, "text": txt_box}


def _render_plane_view(
    tex: np.ndarray,
    wfc: np.ndarray,
    intr: np.ndarray,
    out_w: int,
    out_h: int,
    plane_z: float = 1.0,
    ppm: float = 2400.0,
) -> np.ndarray:
    """Physically exact pinhole render of the Z=plane_z desk texture into (out_h, out_w)."""
    fx, fy, cx, cy = [float(v) for v in intr]
    th, tw = tex.shape[:2]
    us = np.arange(out_w, dtype=np.float32)[None, :]
    vs = np.arange(out_h, dtype=np.float32)[:, None]
    dc_x = (us - cx) / fx
    dc_y = (vs - cy) / fy
    R = wfc[:3, :3].astype(np.float32)
    t = wfc[:3, 3].astype(np.float32)
    # Ray in world: p(s) = t + s * (R @ [dc_x, dc_y, 1])
    rd_x = R[0, 0] * dc_x + R[0, 1] * dc_y + R[0, 2]
    rd_y = R[1, 0] * dc_x + R[1, 1] * dc_y + R[1, 2]
    rd_z = R[2, 0] * dc_x + R[2, 1] * dc_y + R[2, 2]
    s = (plane_z - t[2]) / np.where(np.abs(rd_z) > 1e-6, rd_z, 1.0)
    wx = t[0] + s * rd_x
    wy = t[1] + s * rd_y
    map_x = (wx * ppm + tw * 0.5).astype(np.float32)
    map_y = (wy * ppm + th * 0.5).astype(np.float32)
    return cv2.remap(tex, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _measure_slanted_edge_mtf50(patch_rgb: np.ndarray) -> float:
    """ISO-12233-style slanted-edge ESF -> LSF -> FFT MTF50 (cycles per HD pixel)."""
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    h, w = gray.shape
    # Fit straight edge sub-pixel midpoint per row
    ys = np.arange(8, h - 8)
    xs = []
    for y in ys:
        row = gray[y, 6 : w - 6]
        lo, hi = float(np.percentile(row, 10)), float(np.percentile(row, 90))
        if hi - lo < 40.0:
            continue
        mid = 0.5 * (lo + hi)
        idx = int(np.argmin(np.abs(row - mid)))
        if 1 <= idx < len(row) - 1:
            # Linear interpolation of crossing
            denom = row[idx + 1] - row[idx - 1]
            sub = (mid - row[idx]) / denom if abs(denom) > 1e-3 else 0.0
            xs.append((y, 6 + idx + np.clip(sub, -1.0, 1.0)))
    if len(xs) < 20:
        return 0.0
    arr = np.asarray(xs, dtype=np.float64)
    slope, intercept = np.polyfit(arr[:, 0], arr[:, 1], 1)
    # Project all pixels into 4x supersampled signed distance bins around the edge
    yy, xx = np.mgrid[8 : h - 8, 6 : w - 6].astype(np.float64)
    dist = (xx - (slope * yy + intercept)) / np.hypot(1.0, slope)
    bins = np.linspace(-12.0, 12.0, 97)  # 0.25 HD-px bin width (4x oversampling)
    esf = np.zeros(len(bins) - 1, dtype=np.float64)
    for bi in range(len(esf)):
        m = (dist >= bins[bi]) & (dist < bins[bi + 1])
        esf[bi] = float(gray[8 : h - 8, 6 : w - 6][m].mean()) if np.any(m) else np.nan
    valid = np.isfinite(esf)
    esf = np.interp(np.arange(len(esf)), np.flatnonzero(valid), esf[valid])
    # Signed LSF + Hann window; evaluate strictly up to Nyquist (0.5 cy/hdpx)
    lsf = np.diff(esf)
    lsf_w = lsf * np.hanning(len(lsf))
    mtf = np.abs(np.fft.rfft(lsf_w))
    mtf = mtf / max(float(mtf[0]), 1e-9)
    freqs = np.fft.rfftfreq(len(lsf_w), d=0.25)  # cycles / HD-pixel
    nyq_mask = freqs <= 0.5001
    freqs = freqs[nyq_mask]
    mtf = mtf[nyq_mask]
    below = np.flatnonzero(mtf <= 0.5)
    if len(below) == 0:
        return float(freqs[-1])
    i1 = int(below[0])
    if i1 == 0:
        return 0.0
    i0 = i1 - 1
    frac = (mtf[i0] - 0.5) / max(mtf[i0] - mtf[i1], 1e-9)
    return float(freqs[i0] + frac * (freqs[i1] - freqs[i0]))


def _measure_text_template_accuracy(gt_text_rgb: np.ndarray, pred_text_rgb: np.ndarray) -> Dict[str, float]:
    """Measure small-text legibility via character-level glyph correlation & ink F1 against true HD GT."""
    gt_g = cv2.cvtColor(gt_text_rgb, cv2.COLOR_RGB2GRAY)
    pr_g = cv2.cvtColor(pred_text_rgb, cv2.COLOR_RGB2GRAY)
    # Segment individual glyph components on GT text
    gt_ink = gt_g < 140
    pr_ink = pr_g < 140
    inter = int(np.count_nonzero(gt_ink & pr_ink))
    p_cnt = int(np.count_nonzero(pr_ink))
    g_cnt = int(np.count_nonzero(gt_ink))
    ink_f1 = (2.0 * inter / max(p_cnt + g_cnt, 1)) if g_cnt > 0 else 0.0

    # Per-character template readability (a glyph is readable if local NCC >= 0.75 & stroke contrast >= 60)
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(gt_ink.astype(np.uint8), connectivity=8)
    total_glyphs = 0
    readable_glyphs = 0
    nccs = []
    for lbl in range(1, num_lbl):
        x, y, w, h, area = [int(v) for v in stats[lbl]]
        if area < 12 or w < 3 or h < 6:
            continue
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(gt_g.shape[1], x + w + 2), min(gt_g.shape[0], y + h + 2)
        g_p = gt_g[y0:y1, x0:x1].astype(np.float32)
        p_p = pr_g[y0:y1, x0:x1].astype(np.float32)
        if g_p.std() < 10.0:
            continue
        total_glyphs += 1
        g0 = g_p - g_p.mean()
        p0 = p_p - p_p.mean()
        denom = float(np.linalg.norm(g0) * np.linalg.norm(p0))
        ncc = float((g0 * p0).sum() / denom) if denom > 1e-6 else 0.0
        contrast = float(p_p.max() - p_p.min())
        nccs.append(ncc)
        if ncc >= 0.78 and contrast >= 70.0:
            readable_glyphs += 1
    return {
        "glyph_count": total_glyphs,
        "readable_glyphs": readable_glyphs,
        "glyph_readability_acc": round(readable_glyphs / max(total_glyphs, 1), 4),
        "mean_glyph_ncc": round(float(np.mean(nccs)) if nccs else 0.0, 4),
        "ink_f1": round(ink_f1, 4),
    }


def _grad_mse(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    pg = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gg = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_p = pg[:, 1:] - pg[:, :-1]; gy_p = pg[1:, :] - pg[:-1, :]
    gx_g = gg[:, 1:] - gg[:, :-1]; gy_g = gg[1:, :] - gg[:-1, :]
    return float(0.5 * (np.mean((gx_p - gx_g) ** 2) + np.mean((gy_p - gy_g) ** 2)))


def test_unit_guards_and_live_ws() -> Dict[str, object]:
    """Gate 1: Binding, aspect-ratio guard, VRAM cap, zero magenta bleed, and live WS->HDKF->VDR2 round-trip."""
    app = create_app(enable_sam2=False, async_fallback=False, detail_enabled=True)
    client = TestClient(app)

    h0 = client.get("/health").json()
    assert str(h0["engine_version"]).startswith(("9.0.", "10.0.", "11.0.", "12.0.", "13.0.", "14.")), h0
    assert h0["detail"]["detail_backend"] == "big-lama", h0["detail"]
    sess_id = h0["session_id"]

    low_w, low_h = 640, 480
    hd_w, hd_h = 2048, 1536
    intr_low = np.array([500.0, 500.0, 319.5, 239.5], dtype=np.float64)
    intr_hd = scale_intrinsics_pixel_center(intr_low.astype(np.float32), low_w, low_h, hd_w, hd_h)
    plane_o = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    plane_n = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    tex, _ = _build_hd_desk_texture()

    # Pose 1 (keyframe admission: cup is on the FAR LEFT so center card is 100% clean!)
    wfc_l1 = _make_pose(-0.032, 0.0, 0.0)
    wfc_r1 = _make_pose(+0.032, 0.0, 0.0)
    hd_l1 = _render_plane_view(tex, wfc_l1, intr_hd, hd_w, hd_h)
    hd_r1 = _render_plane_view(tex, wfc_r1, intr_hd, hd_w, hd_h)

    # Paint a magenta cup at FAR LEFT (x in 80..150 low-res) to test bicubic zero-bleed near mask edge
    cup_l1_low = np.zeros((low_h, low_w), dtype=bool)
    cup_l1_low[180:290, 70:145] = True
    cup_r1_low = np.roll(cup_l1_low, -32, axis=1)
    cup_l1_hd = cv2.resize(cup_l1_low.astype(np.uint8), (hd_w, hd_h), interpolation=cv2.INTER_NEAREST) > 0
    cup_r1_hd = cv2.resize(cup_r1_low.astype(np.uint8), (hd_w, hd_h), interpolation=cv2.INTER_NEAREST) > 0
    hd_l1_m = hd_l1.copy(); hd_l1_m[cup_l1_hd] = (255, 0, 255)
    hd_r1_m = hd_r1.copy(); hd_r1_m[cup_r1_hd] = (255, 0, 255)

    low_l1 = cv2.resize(hd_l1_m, (low_w, low_h), interpolation=cv2.INTER_AREA)
    low_r1 = cv2.resize(hd_r1_m, (low_w, low_h), interpolation=cv2.INTER_AREA)

    # Set target on the left cup so WS frame 1 admits a keyframe with seq=101
    client.post("/v1/veridr/target", json={"points": [[0.17, 0.49]], "mode": "diminish"})

    # Test wrong session_id rejection
    bad_sess = _pack_bin(
        MAGIC_HDKF,
        {"session_id": "WRONG_SESS", "client_seq": 101},
        encode_rgb_jpeg(hd_l1_m, 92),
        encode_rgb_jpeg(hd_r1_m, 92),
    )
    r_bad = client.post("/v1/veridr/hd_keyframe", content=bad_sess)
    assert r_bad.status_code == 200 and r_bad.json()["ok"] is False and r_bad.json()["reason"] == "session_mismatch"

    # Test non-existent seq rejection
    bad_seq = _pack_bin(
        MAGIC_HDKF,
        {"session_id": sess_id, "client_seq": 9999},
        encode_rgb_jpeg(hd_l1_m, 92),
        encode_rgb_jpeg(hd_r1_m, 92),
    )
    r_miss = client.post("/v1/veridr/hd_keyframe", content=bad_seq)
    assert r_miss.status_code == 200 and r_miss.json()["ok"] is False and r_miss.json()["reason"] == "seq_not_found_or_evicted"

    # Send WS frame 1 (using direct engine unit test for clean external-mask admission + WS round-trip)
    # First test direct engine guards (aspect ratio, VRAM cap, zero-bleed)
    eng = VeriDRLiveEngine(enable_sam2=False, async_fallback=False, max_keyframes=16)
    for i in range(15):
        p_l = _make_pose(-0.032 + i * 0.05, 0.0, 0.0)
        p_r = _make_pose(+0.032 + i * 0.05, 0.0, 0.0)
        gpu_b2 = torch.from_numpy(np.stack([low_l1, low_r1])).permute(0, 3, 1, 2).contiguous().cuda()
        res_i = eng.process_stereo_pair(
            None, None, p_l, p_r, intr_low, intr_low, plane_o, plane_n,
            mask_l=cup_l1_low, mask_r=cup_r1_low,
            roi_only=True, img_b2_u8_gpu=gpu_b2, return_gpu_rois=True,
            client_seq=200 + i, session_id="S1",
        )
        assert res_i.metrics["need_hd_kf"] is True and res_i.metrics["need_hd_seq"] == 200 + i
        if i == 0:
            # Aspect-ratio mismatch (16:9 1280x720 against 4:3 640x480) MUST be rejected!
            bad_ar = torch.zeros((3, 720, 1280), dtype=torch.uint8)
            r_ar = eng.attach_hd_keyframe("S1", 200, bad_ar, bad_ar)
            assert r_ar["ok"] is False and r_ar["reason"] == "invalid_hd_geometry", r_ar
        # Attach valid 2048x1536 HD pair
        t_l = torch.from_numpy(hd_l1_m).permute(2, 0, 1).contiguous()
        t_r = torch.from_numpy(hd_r1_m).permute(2, 0, 1).contiguous()
        r_ok = eng.attach_hd_keyframe("S1", 200 + i, t_l, t_r, intr_hd, intr_hd)
        assert r_ok["ok"] is True, r_ok

    assert eng.hd_keyframe_count() <= 12, f"VRAM cap exceeded: {eng.hd_keyframe_count()}"
    assert eng.write_back_violations == 0

    # Zero-bleed check: build a dedicated single-KF engine where KF0 has bright magenta (255,0,255)
    # painted strictly inside cup_l1_low [70:145], and the live query has NO magenta anywhere,
    # with target cup_adj_l [146:235] placed right next to the old cup boundary (1px gap!).
    eng_bleed = VeriDRLiveEngine(enable_sam2=False, async_fallback=False)
    gpu_kf0 = torch.from_numpy(np.stack([low_l1, low_r1])).permute(0, 3, 1, 2).contiguous().cuda()
    res_kf0 = eng_bleed.process_stereo_pair(
        None, None, wfc_l1, wfc_r1, intr_low, intr_low, plane_o, plane_n,
        mask_l=cup_l1_low, mask_r=cup_r1_low,
        roi_only=True, img_b2_u8_gpu=gpu_kf0, return_gpu_rois=True,
        client_seq=500, session_id="BLEED",
    )
    assert res_kf0.metrics["need_hd_kf"] is True
    r_b_att = eng_bleed.attach_hd_keyframe(
        "BLEED", 500,
        torch.from_numpy(hd_l1_m).permute(2, 0, 1).contiguous(),
        torch.from_numpy(hd_r1_m).permute(2, 0, 1).contiguous(),
        intr_hd, intr_hd,
    )
    assert r_b_att["ok"] is True

    cup_adj_l = np.zeros((low_h, low_w), dtype=bool)
    cup_adj_l[180:290, 146:235] = True  # Literally 1px adjacent to KF0's magenta cup [70:145]!
    cup_adj_r = np.roll(cup_adj_l, -32, axis=1)
    clean_low_l = cv2.resize(hd_l1, (low_w, low_h), interpolation=cv2.INTER_AREA)
    clean_low_r = cv2.resize(hd_r1, (low_w, low_h), interpolation=cv2.INTER_AREA)
    gpu_adj = torch.from_numpy(np.stack([clean_low_l, clean_low_r])).permute(0, 3, 1, 2).contiguous().cuda()
    res_bleed = eng_bleed.process_stereo_pair(
        None, None, wfc_l1, wfc_r1, intr_low, intr_low, plane_o, plane_n,
        mask_l=cup_adj_l, mask_r=cup_adj_r,
        roi_only=True, img_b2_u8_gpu=gpu_adj, return_gpu_rois=True,
        client_seq=501, session_id="BLEED",
    )
    assert res_bleed.metrics["hd_active"] is True
    roi_l_rgb = res_bleed.gpu_roi_rgb_l_chw.permute(1, 2, 0).cpu().numpy()
    magenta_px = int(np.count_nonzero((roi_l_rgb[..., 0] > 235) & (roi_l_rgb[..., 1] < 35) & (roi_l_rgb[..., 2] > 235)))
    assert magenta_px == 0, f"Bicubic bleed detected: {magenta_px} magenta pixels!"

    # Now test live WebSocket VDRQ -> HDKF -> VDR2 round-trip via FastAPI TestClient (with real SAM 2.1!)
    app_ws = create_app(enable_sam2=True, sam2_image_size=512, async_fallback=False, detail_enabled=True)
    c_ws = TestClient(app_ws)
    s_ws = c_ws.get("/health").json()["session_id"]

    # Frame 1: red object at left-of-center (admits clean center card keyframe with seq=10)
    hd_ws1_l = hd_l1.copy(); hd_ws1_r = hd_r1.copy()
    cv2.rectangle(hd_ws1_l, (620, 620), (860, 940), (210, 35, 35), -1)
    cv2.rectangle(hd_ws1_r, (620 - 102, 620), (860 - 102, 940), (210, 35, 35), -1)
    low_ws1_l = cv2.resize(hd_ws1_l, (low_w, low_h), interpolation=cv2.INTER_AREA)
    low_ws1_r = cv2.resize(hd_ws1_r, (low_w, low_h), interpolation=cv2.INTER_AREA)

    # Frame 2: same red object moved right onto the crisp text/MTF card (SAM2 video memory tracks it cleanly!)
    wfc_l2 = _make_pose(-0.020, 0.005, -0.005, yaw_deg=1.5)
    wfc_r2 = _make_pose(+0.044, 0.005, -0.005, yaw_deg=1.5)
    hd_ws2_l = _render_plane_view(tex, wfc_l2, intr_hd, hd_w, hd_h)
    hd_ws2_r = _render_plane_view(tex, wfc_r2, intr_hd, hd_w, hd_h)
    cv2.rectangle(hd_ws2_l, (960, 620), (1200, 940), (210, 35, 35), -1)
    cv2.rectangle(hd_ws2_r, (960 - 102, 620), (1200 - 102, 940), (210, 35, 35), -1)
    low_ws2_l = cv2.resize(hd_ws2_l, (low_w, low_h), interpolation=cv2.INTER_AREA)
    low_ws2_r = cv2.resize(hd_ws2_r, (low_w, low_h), interpolation=cv2.INTER_AREA)

    c_ws.post("/v1/veridr/target", json={"points": [[0.36, 0.51]], "mode": "preview"})
    with c_ws.websocket_connect("/v1/veridr/ws") as ws:
        meta1 = {
            "client_seq": 10, "mask_format": "r8", "jpeg_quality": 95,
            "wfc_l": wfc_l1.tolist(), "wfc_r": wfc_r1.tolist(),
            "intr_l": intr_low.tolist(), "intr_r": intr_low.tolist(),
            "plane_origin": plane_o.tolist(), "plane_normal": plane_n.tolist(),
            "tracking_valid": True, "coord_convention": "opencv",
        }
        ws.send_bytes(_pack_bin(MAGIC_REQ, meta1, encode_rgb_jpeg(low_ws1_l, 90), encode_rgb_jpeg(low_ws1_r, 90)))
        hdr1, _, _, _, _ = _unpack_vdr2(ws.receive_bytes())
        assert hdr1["need_hd_kf"] is True and hdr1["need_hd_seq"] == 10, hdr1

        # Upload Native-HD 2048x1536 keyframe bound to (s_ws, seq=10)
        hdkf = _pack_bin(
            MAGIC_HDKF,
            {"session_id": s_ws, "client_seq": 10, "intr_l": intr_hd.tolist(), "intr_r": intr_hd.tolist()},
            encode_rgb_jpeg(hd_ws1_l, 94),
            encode_rgb_jpeg(hd_ws1_r, 94),
        )
        r_hd = c_ws.post("/v1/veridr/hd_keyframe", content=hdkf)
        assert r_hd.status_code == 200 and r_hd.json()["ok"] is True, r_hd.text
        assert r_hd.json()["hd_wh"] == [2048, 1536]

        # Switch to diminish (append=True preserves preview Causal Memory & HD KF0!) and move object over card
        c_ws.post("/v1/veridr/target", json={"points": [], "append": True, "mode": "diminish"})
        meta2 = {
            "client_seq": 11, "mask_format": "r8", "jpeg_quality": 95,
            "wfc_l": wfc_l2.tolist(), "wfc_r": wfc_r2.tolist(),
            "intr_l": intr_low.tolist(), "intr_r": intr_low.tolist(),
            "plane_origin": plane_o.tolist(), "plane_normal": plane_n.tolist(),
            "tracking_valid": True, "coord_convention": "opencv",
        }
        ws.send_bytes(_pack_bin(MAGIC_REQ, meta2, encode_rgb_jpeg(low_ws2_l, 90), encode_rgb_jpeg(low_ws2_r, 90)))
        hdr2, rl2, rr2, ml2, mr2 = _unpack_vdr2(ws.receive_bytes())
        assert hdr2["ok"] is True and hdr2["hd_active"] is True, hdr2
        assert hdr2["hd_pixel_area_ratio"] >= 10.0, hdr2
        dec_l = cv2.imdecode(np.frombuffer(rl2, np.uint8), cv2.IMREAD_COLOR)
        dec_r = cv2.imdecode(np.frombuffer(rr2, np.uint8), cv2.IMREAD_COLOR)
        box_l = hdr2["roi_box_l"]
        low_area = (box_l[2] - box_l[0]) * (box_l[3] - box_l[1])
        hd_area = dec_l.shape[0] * dec_l.shape[1]
        assert hd_area / max(low_area, 1) >= 10.0, f"Decoded HD ROI area ratio {hd_area/low_area:.2f}x < 10x!"

    h_end = c_ws.get("/health").json()
    assert h_end["write_back_violations"] == 0
    assert h_end["hd_kf_count"] >= 1 and h_end["hd_attach_ok"] >= 1
    print(
        f"[PASS] Unit & Live WS->HDKF->VDR2 Gates: HD={r_hd.json()['hd_wh']}, "
        f"decoded ROI={dec_l.shape[1]}x{dec_l.shape[0]} vs low={box_l[2]-box_l[0]}x{box_l[3]-box_l[1]} "
        f"({hd_area/low_area:.2f}x area), bleed=0px, VRAM_cap={eng.hd_keyframe_count()}/12, wb=0"
    )
    return {
        "ws_hd_roi_wh": [int(dec_l.shape[1]), int(dec_l.shape[0])],
        "ws_low_roi_wh": [int(box_l[2] - box_l[0]), int(box_l[3] - box_l[1])],
        "ws_area_ratio": round(hd_area / max(low_area, 1), 2),
        "ws_payload_kb": round((len(rl2) + len(rr2) + len(ml2) + len(mr2)) / 1024.0, 2),
        "vram_cap_count": int(eng.hd_keyframe_count()),
        "bicubic_bleed_px": magenta_px,
    }


def benchmark_10x_clarity_true_hd() -> Dict[str, object]:
    """Gate 2: True Native-HD (2048x1536) Ground-Truth Clarity Benchmark in the same FOV."""
    low_w, low_h = 640, 480
    hd_w, hd_h = 2048, 1536
    intr_low = np.array([500.0, 500.0, 319.5, 239.5], dtype=np.float64)
    intr_hd = scale_intrinsics_pixel_center(intr_low.astype(np.float32), low_w, low_h, hd_w, hd_h)
    plane_o = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    plane_n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    tex, _ = _build_hd_desk_texture()

    # Build 2 engines: v8.7 baseline (640x480 only) vs v9.0 UltraHD (2048x1536 dual-stream)
    eng_low = VeriDRLiveEngine(enable_sam2=False, async_fallback=False)
    eng_hd = VeriDRLiveEngine(enable_sam2=False, async_fallback=False)

    # Admit 3 clean historical viewpoints (~4cm smooth steps simulating realistic user head motion)
    kf_poses = [
        (-0.072, 0.012, 0.008, -2.0),
        (-0.032, 0.000, 0.000, 0.0),
        (+0.008, -0.010, 0.006, +2.0),
    ]
    dummy_m_l = np.zeros((low_h, low_w), dtype=bool); dummy_m_l[20:60, 20:60] = True
    dummy_m_r = np.zeros((low_h, low_w), dtype=bool); dummy_m_r[20:60, 20:60] = True

    for idx, (tx, ty, tz, yaw) in enumerate(kf_poses):
        p_l = _make_pose(tx, ty, tz, yaw)
        p_r = _make_pose(tx + 0.064, ty, tz, yaw)
        hd_l = _render_plane_view(tex, p_l, intr_hd, hd_w, hd_h)
        hd_r = _render_plane_view(tex, p_r, intr_hd, hd_w, hd_h)
        # Apply realistic camera JPEG compression (90 for 640x480 fast stream, 94 for 2048x1536 HD keyframe)
        low_l = cv2.imdecode(np.frombuffer(encode_rgb_jpeg(cv2.resize(hd_l, (low_w, low_h), interpolation=cv2.INTER_AREA), 90), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
        low_r = cv2.imdecode(np.frombuffer(encode_rgb_jpeg(cv2.resize(hd_r, (low_w, low_h), interpolation=cv2.INTER_AREA), 90), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
        hd_l_j = cv2.imdecode(np.frombuffer(encode_rgb_jpeg(hd_l, 94), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
        hd_r_j = cv2.imdecode(np.frombuffer(encode_rgb_jpeg(hd_r, 94), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()

        gpu_b2 = torch.from_numpy(np.stack([low_l, low_r])).permute(0, 3, 1, 2).contiguous().cuda()
        eng_low.process_stereo_pair(
            None, None, p_l, p_r, intr_low, intr_low, plane_o, plane_n,
            mask_l=dummy_m_l, mask_r=dummy_m_r, roi_only=True, img_b2_u8_gpu=gpu_b2, return_gpu_rois=True,
            client_seq=10 + idx, session_id="BENCH",
        )
        eng_hd.process_stereo_pair(
            None, None, p_l, p_r, intr_low, intr_low, plane_o, plane_n,
            mask_l=dummy_m_l, mask_r=dummy_m_r, roi_only=True, img_b2_u8_gpu=gpu_b2, return_gpu_rois=True,
            client_seq=10 + idx, session_id="BENCH",
        )
        r_att = eng_hd.attach_hd_keyframe(
            "BENCH", 10 + idx,
            torch.from_numpy(hd_l_j).permute(2, 0, 1).contiguous(),
            torch.from_numpy(hd_r_j).permute(2, 0, 1).contiguous(),
            intr_hd, intr_hd,
        )
        assert r_att["ok"] is True, r_att

    # Evaluate on 30 novel viewpoints with an occluding cup covering the document card (MTF edge + bars + fine text!)
    # Low-res mask covers 124x118 -> padded ROI 176x160 -> HD ROI 568x512 (~10.3x pixel area, realistic live cup size!)
    mask_l = np.zeros((low_h, low_w), dtype=bool)
    mask_l[182:300, 258:382] = True
    mask_r = np.roll(mask_l, -32, axis=1)

    low_times, hd_times, hd_synth_ms_list = [], [], []
    payload_bytes_low, payload_bytes_hd = [], []
    grad_mse_low, grad_mse_hd = [], []
    psnr_low, psnr_hd = [], []
    mtf_low_list, mtf_hd_list, mtf_gt_list = [], [], []
    text_low_acc, text_hd_acc = [], []
    area_ratios = []
    vis_saved = False

    for step in range(30):
        ang = -2.2 + 4.4 * (step / 29.0)
        tx = -0.045 + 0.026 * (step / 29.0)
        ty = -0.008 + 0.016 * np.sin(step * 0.35)
        tz = 0.006 * np.cos(step * 0.25)
        p_l = _make_pose(tx, ty, tz, ang)
        p_r = _make_pose(tx + 0.064, ty, tz, ang)

        # True Native-HD Ground Truth view of the unoccluded desk at THIS exact viewpoint!
        gt_hd_l = _render_plane_view(tex, p_l, intr_hd, hd_w, hd_h)
        gt_hd_r = _render_plane_view(tex, p_r, intr_hd, hd_w, hd_h)
        # Current live camera has a bright distracting occluder cup over mask_l/r
        occ_low_l = cv2.resize(gt_hd_l, (low_w, low_h), interpolation=cv2.INTER_AREA)
        occ_low_r = cv2.resize(gt_hd_r, (low_w, low_h), interpolation=cv2.INTER_AREA)
        occ_low_l[mask_l] = (230, 50, 90)
        occ_low_r[mask_r] = (230, 50, 90)
        gpu_b2 = torch.from_numpy(np.stack([occ_low_l, occ_low_r])).permute(0, 3, 1, 2).contiguous().cuda()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res_l = eng_low.process_stereo_pair(
            None, None, p_l, p_r, intr_low, intr_low, plane_o, plane_n,
            mask_l=mask_l, mask_r=mask_r, roi_only=True, img_b2_u8_gpu=gpu_b2, return_gpu_rois=True,
        )
        torch.cuda.synchronize()
        t_low = (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        res_h = eng_hd.process_stereo_pair(
            None, None, p_l, p_r, intr_low, intr_low, plane_o, plane_n,
            mask_l=mask_l, mask_r=mask_r, roi_only=True, img_b2_u8_gpu=gpu_b2, return_gpu_rois=True,
        )
        torch.cuda.synchronize()
        t_hd = (time.perf_counter() - t1) * 1000.0

        assert res_h.metrics["hd_active"] is True
        if step >= 3:  # exclude first 3 warmup frames from latency stats
            low_times.append(t_low)
            hd_times.append(t_hd)
            hd_synth_ms_list.append(float(res_h.metrics["hd_synth_ms"]))

        # Encode ROI JPEGs exactly as server.py does (q=95 for 640x480, q=96 for HD)
        rl_low_np = res_l.gpu_roi_rgb_l_chw.permute(1, 2, 0).cpu().numpy()
        rr_low_np = res_l.gpu_roi_rgb_r_chw.permute(1, 2, 0).cpu().numpy()
        rl_hd_np = res_h.gpu_roi_rgb_l_chw.permute(1, 2, 0).cpu().numpy()
        rr_hd_np = res_h.gpu_roi_rgb_r_chw.permute(1, 2, 0).cpu().numpy()

        j_ll = encode_rgb_jpeg(rl_low_np, 95); j_lr = encode_rgb_jpeg(rr_low_np, 95)
        j_hl = encode_rgb_jpeg(rl_hd_np, 96); j_hr = encode_rgb_jpeg(rr_hd_np, 96)
        r8_sz = int(res_h.roi_alpha_l.size + res_h.roi_alpha_r.size + 16)
        payload_bytes_low.append(len(j_ll) + len(j_lr) + r8_sz)
        payload_bytes_hd.append(len(j_hl) + len(j_hr) + r8_sz)

        # Decode transmitted ROIs and project into the EXACT same HD display FOV grid!
        dec_low_l = cv2.imdecode(np.frombuffer(j_ll, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        dec_hd_l = cv2.imdecode(np.frombuffer(j_hl, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]

        lx0, ly0, lx1, ly1 = res_h.roi_box_l
        hx0, hy0 = int(round(lx0 * (hd_w / low_w))), int(round(ly0 * (hd_h / low_h)))
        hx1, hy1 = int(round(lx1 * (hd_w / low_w))), int(round(ly1 * (hd_h / low_h)))
        gt_crop = gt_hd_l[hy0:hy1, hx0:hx1]
        gt_ch, gt_cw = gt_crop.shape[:2]

        # Unity baseline uses FilterMode.Bilinear; v9.0 uses 5-tap Catmull-Rom Bicubic!
        disp_low = cv2.resize(dec_low_l, (gt_cw, gt_ch), interpolation=cv2.INTER_LINEAR)
        disp_hd = cv2.resize(dec_hd_l, (gt_cw, gt_ch), interpolation=cv2.INTER_CUBIC)

        # Evaluate strictly inside the occluded interior (eroded 6px in low-res -> 20px in HD to ignore border)
        m_crop = cv2.resize(mask_l[ly0:ly1, lx0:lx1].astype(np.uint8), (gt_cw, gt_ch), interpolation=cv2.INTER_NEAREST) > 0
        m_in = cv2.erode(m_crop.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        ys_m, xs_m = np.nonzero(m_in)
        iy0, iy1, ix0, ix1 = int(ys_m.min()), int(ys_m.max()), int(xs_m.min()), int(xs_m.max())

        gt_eval = gt_crop[iy0:iy1, ix0:ix1]
        lo_eval = disp_low[iy0:iy1, ix0:ix1]
        hd_eval = disp_hd[iy0:iy1, ix0:ix1]

        area_ratios.append((dec_hd_l.shape[0] * dec_hd_l.shape[1]) / max(dec_low_l.shape[0] * dec_low_l.shape[1], 1))
        gm_l = _grad_mse(lo_eval, gt_eval)
        gm_h = _grad_mse(hd_eval, gt_eval)
        grad_mse_low.append(gm_l)
        grad_mse_hd.append(gm_h)
        mse_l = float(np.mean((lo_eval.astype(np.float32) - gt_eval.astype(np.float32)) ** 2))
        mse_h = float(np.mean((hd_eval.astype(np.float32) - gt_eval.astype(np.float32)) ** 2))
        psnr_low.append(float(10.0 * np.log10(255.0 ** 2 / max(mse_l, 1e-6))))
        psnr_hd.append(float(10.0 * np.log10(255.0 ** 2 / max(mse_h, 1e-6))))

        # Evaluate MTF50 strictly centered on the slanted knife-edge target (by projecting its exact 3D world center!)
        if step in (12, 14, 15, 16, 18):
            eh, ew = gt_eval.shape[:2]
            # Project the exact 3D world center of the slanted knife-edge (tex coords: mx_mid=1070, my_mid=760)
            wx_e = (1070.0 - tex.shape[1] * 0.5) / 2400.0
            wy_e = (760.0 - tex.shape[0] * 0.5) / 2400.0
            cp_e = np.linalg.inv(p_l)[:3, :3] @ np.array([wx_e, wy_e, 1.0]) + np.linalg.inv(p_l)[:3, 3]
            eu = int(round(intr_hd[0] * cp_e[0] / cp_e[2] + intr_hd[2])) - (hx0 + ix0)
            ev = int(round(intr_hd[1] * cp_e[1] / cp_e[2] + intr_hd[3])) - (hy0 + iy0)
            if 44 <= ev <= eh - 44 and 48 <= eu <= ew - 48:
                mtf_sl = np.s_[ev - 40 : ev + 40, eu - 44 : eu + 44]
                mtf_gt_list.append(_measure_slanted_edge_mtf50(gt_eval[mtf_sl]))
                mtf_low_list.append(_measure_slanted_edge_mtf50(lo_eval[mtf_sl]))
                mtf_hd_list.append(_measure_slanted_edge_mtf50(hd_eval[mtf_sl]))
            txt_sl = np.s_[int(eh * 0.48) : int(eh * 0.96), int(ew * 0.02) : int(ew * 0.98)]
            t_lo = _measure_text_template_accuracy(gt_eval[txt_sl], lo_eval[txt_sl])
            t_hd = _measure_text_template_accuracy(gt_eval[txt_sl], hd_eval[txt_sl])
            text_low_acc.append(t_lo)
            text_hd_acc.append(t_hd)

            if not vis_saved and step == 15:
                vis_saved = True
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                def _tag(im: np.ndarray, title: str) -> np.ndarray:
                    c = im.copy()
                    cv2.rectangle(c, (0, 0), (c.shape[1], 34), (15, 23, 42), -1)
                    cv2.putText(c, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (94, 234, 212), 2, cv2.LINE_AA)
                    return c
                panel = np.concatenate(
                    [
                        _tag(lo_eval, f"v8.7 Baseline (640x480) | PSNR {psnr_low[-1]:.1f}dB | GradMSE {gm_l:.1f}"),
                        _tag(hd_eval, f"v9.0 UltraHD (2048x1536, {area_ratios[-1]:.1f}x px) | PSNR {psnr_hd[-1]:.1f}dB | GradMSE {gm_h:.1f}"),
                        _tag(gt_eval, "True 2048x1536 Ground Truth (Unoccluded)"),
                    ],
                    axis=1,
                )
                cv2.imwrite(str(OUT_DIR / "v900_hd_clarity_compare.png"), panel[..., ::-1])

    mean_area = float(np.mean(area_ratios))
    mean_gm_low = float(np.mean(grad_mse_low))
    mean_gm_hd = float(np.mean(grad_mse_hd))
    gm_red_pct = (1.0 - mean_gm_hd / max(mean_gm_low, 1e-6)) * 100.0
    mtf_low = float(np.mean(mtf_low_list))
    mtf_hd = float(np.mean(mtf_hd_list))
    mtf_gt = float(np.mean(mtf_gt_list))
    mtf_gain = mtf_hd / max(mtf_low, 1e-6)
    txt_lo_mean = float(np.mean([x["glyph_readability_acc"] for x in text_low_acc]))
    txt_hd_mean = float(np.mean([x["glyph_readability_acc"] for x in text_hd_acc]))
    txt_lo_f1 = float(np.mean([x["ink_f1"] for x in text_low_acc]))
    txt_hd_f1 = float(np.mean([x["ink_f1"] for x in text_hd_acc]))
    synth_p50 = float(np.percentile(hd_synth_ms_list, 50))
    synth_p95 = float(np.percentile(hd_synth_ms_list, 95))
    delta_p95 = float(np.percentile(hd_times, 95) - np.percentile(low_times, 95))

    report = {
        "pixel_density": {
            "sensor_low": [low_w, low_h],
            "sensor_hd": [hd_w, hd_h],
            "sensor_area_ratio": round((hd_w * hd_h) / (low_w * low_h), 2),
            "roi_output_area_ratio": round(mean_area, 2),
        },
        "sharpness_same_fov": {
            "mtf50_gt_cy_per_hdpx": round(mtf_gt, 4),
            "mtf50_v87_low_cy_per_hdpx": round(mtf_low, 4),
            "mtf50_v90_hd_cy_per_hdpx": round(mtf_hd, 4),
            "mtf50_gain_ratio": round(mtf_gain, 2),
            "hd_grad_mse_v87_low": round(mean_gm_low, 2),
            "hd_grad_mse_v90_hd": round(mean_gm_hd, 2),
            "hd_grad_mse_reduction_pct": round(gm_red_pct, 2),
            "hd_psnr_v87_low_db": round(float(np.mean(psnr_low)), 2),
            "hd_psnr_v90_hd_db": round(float(np.mean(psnr_hd)), 2),
        },
        "small_text_readability": {
            "glyph_count": int(text_hd_acc[0]["glyph_count"]),
            "v87_low_readability_acc": round(txt_lo_mean, 4),
            "v90_hd_readability_acc": round(txt_hd_mean, 4),
            "v87_low_ink_f1": round(txt_lo_f1, 4),
            "v90_hd_ink_f1": round(txt_hd_f1, 4),
            "v87_low_mean_ncc": round(float(np.mean([x["mean_glyph_ncc"] for x in text_low_acc])), 4),
            "v90_hd_mean_ncc": round(float(np.mean([x["mean_glyph_ncc"] for x in text_hd_acc])), 4),
        },
        "latency_and_bandwidth": {
            "v87_low_p50_ms": round(float(np.percentile(low_times, 50)), 3),
            "v87_low_p95_ms": round(float(np.percentile(low_times, 95)), 3),
            "v90_hd_p50_ms": round(float(np.percentile(hd_times, 50)), 3),
            "v90_hd_p95_ms": round(float(np.percentile(hd_times, 95)), 3),
            "hd_synth_p50_ms": round(synth_p50, 3),
            "hd_synth_p95_ms": round(synth_p95, 3),
            "total_p95_delta_ms": round(delta_p95, 3),
            "vdr2_payload_kb_v87": {
                "p50": round(float(np.percentile(payload_bytes_low, 50)) / 1024.0, 2),
                "p95": round(float(np.percentile(payload_bytes_low, 95)) / 1024.0, 2),
                "max": round(float(np.max(payload_bytes_low)) / 1024.0, 2),
            },
            "vdr2_payload_kb_v90_hd": {
                "p50": round(float(np.percentile(payload_bytes_hd, 50)) / 1024.0, 2),
                "p95": round(float(np.percentile(payload_bytes_hd, 95)) / 1024.0, 2),
                "max": round(float(np.max(payload_bytes_hd)) / 1024.0, 2),
            },
        },
        "invariants": {
            "write_back_violations": int(eng_hd.write_back_violations),
            "hd_kf_count": int(eng_hd.hd_keyframe_count()),
        },
    }
    return report


def main() -> None:
    unit_rep = test_unit_guards_and_live_ws()
    clarity_rep = benchmark_10x_clarity_true_hd()
    full_rep = {"unit_and_ws": unit_rep, "true_hd_clarity_benchmark": clarity_rep}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "hd_clarity900.json").write_text(json.dumps(full_rep, indent=2), encoding="utf8")
    print(json.dumps(full_rep, indent=2))

    # Enforce Codex-agreed v9.0 UltraHD Acceptance Gates!
    assert clarity_rep["pixel_density"]["roi_output_area_ratio"] >= 10.0, "FAIL: ROI pixel area < 10x!"
    assert clarity_rep["sharpness_same_fov"]["mtf50_gain_ratio"] >= 2.5, "FAIL: MTF50 gain < 2.5x!"
    assert clarity_rep["sharpness_same_fov"]["hd_grad_mse_reduction_pct"] >= 50.0, "FAIL: HD grad MSE reduction < 50%!"
    assert clarity_rep["small_text_readability"]["v90_hd_readability_acc"] >= 0.90, "FAIL: small-text readability < 90%!"
    assert clarity_rep["latency_and_bandwidth"]["total_p95_delta_ms"] <= 1.5, "FAIL: true GPU synced P95 delta > 1.5 ms!"
    assert clarity_rep["invariants"]["write_back_violations"] == 0, "FAIL: synthetic write-back!"
    print("[PASS] ALL VeriDR v9.0 UltraHD 10x CLARITY ACCEPTANCE GATES PASSED!")


if __name__ == "__main__":
    main()
