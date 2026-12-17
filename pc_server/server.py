"""VeriDR Live MR Split-Compute Server v3 (Zero-Base64 Binary ROI-Patch + Stereo SAM2 + AI Diagnostics).

Upgrades in v3:
  - Zero-Base64 binary frame endpoint `POST /v1/veridr/frame_bin` (VDRQ -> VDR2 framing):
    eliminates multipart + Base64 (+33%) CPU/GC overhead on both PICO XR2 Gen 2 and PC.
  - Off-critical-path background monitor grid renderer so `/monitor` preview never adds
    encoding latency to the headset's frame response.
  - Motion-adaptive Left-only SAM 2.1 Tiny + stereo homography mask lock, GPU narrow-ring
    photometric exposure alignment, and 3D world `hand_spheres` exclusion guard.
  - Full backwards compatibility with `POST /v1/veridr/frame` JSON endpoint & `/monitor`.
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from detail_repair import DetailRepair
from reveal_audit import RevealAudit
import asyncio
import base64
import json
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

try:
    import torchvision.io as tvio
    _HAS_TVIO = True
except Exception:
    tvio = None  # type: ignore[assignment]
    _HAS_TVIO = False

from session_recorder import ERROR_CATALOG, SessionRecorder
from veridr_live_engine import (
    DEFAULT_MIGAN_ONNX,
    FrameResult,
    VeriDRLiveEngine,
    _fast_se3_inv_np,
    colorize_provenance,
    extract_roi_patch,
)

MAGIC_REQ = b"VDRQ"
MAGIC_RESP = b"VDR2"
MAGIC_HDKF = b"HDKF"


class TargetRequest(BaseModel):
    points: List[List[float]] = []
    world_points: Optional[List[List[float]]] = None
    negative_points: Optional[List[List[float]]] = None
    dr_enabled: Optional[bool] = None
    mode: Optional[str] = None  # "passthrough" | "preview" | "diminish"
    append: bool = False
    mask_scope: Optional[str] = None  # "auto" | "whole" | "part" | "subpart"


class ClientEventRequest(BaseModel):
    event: str
    error_code: Optional[str] = None
    detail: Optional[Dict[str, object]] = None


class FlagBugRequest(BaseModel):
    note: str = "User flagged issue"


class LiveConfigRequest(BaseModel):
    enable_detail: Optional[bool] = None
    enable_exposure_align: Optional[bool] = None
    enable_shadow_removal: Optional[bool] = None
    enable_hd_synth: Optional[bool] = None
    sam2_stride: Optional[int] = None


class EvalStepRequest(BaseModel):
    step_id: str = ""
    label: str = ""
    sam2_stride: Optional[int] = None
    reset_memory: bool = False


def decode_rgb_jpeg(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_mask_png(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Failed to decode mask PNG")
    return gray > 127


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 84) -> bytes:
    if rgb.size == 0:
        return b""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def encode_gray_png(gray: np.ndarray) -> bytes:
    if gray.size == 0:
        return b""
    # Compression level 1 is ~3x faster than level 3 on small ROI alpha masks with <200B size diff
    ok, buf = cv2.imencode(".png", gray, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


MAGIC_MASK_R8 = b"R8V7"


def encode_gray_r8(gray: np.ndarray) -> bytes:
    """Zero-compression bottom-up raw R8 mask packet for Unity LoadRawTextureData (~0.01 ms vs ~2-5 ms PNG!).

    Format: [4B 'R8V7'][2B uint16 width][2B uint16 height][W*H bytes bottom-up uint8 alpha].
    """
    if gray.size == 0:
        return b""
    h, w = gray.shape[:2]
    return MAGIC_MASK_R8 + struct.pack("<HH", int(w), int(h)) + np.ascontiguousarray(gray[::-1]).tobytes()


def encode_gray_r8_bottom_up(alpha_bot: np.ndarray) -> bytes:
    """Zero-flip bottom-up raw R8 mask packet when alpha is ALREADY flipped bottom-up inside CUDAGraph!"""
    if alpha_bot.size == 0:
        return b""
    h, w = alpha_bot.shape[:2]
    return MAGIC_MASK_R8 + struct.pack("<HH", int(w), int(h)) + np.ascontiguousarray(alpha_bot).tobytes()


def parse_binary_frame_request(body: bytes) -> Tuple[Dict, bytes, bytes]:
    """Decode VDRQ request: [4B 'VDRQ'][4B meta_len][meta][4B l_len][left_jpg][4B r_len][right_jpg]."""
    if len(body) < 16 or body[:4] != MAGIC_REQ:
        raise ValueError("Invalid VDRQ binary frame header")
    off = 4
    (meta_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + meta_len + 8 > len(body):
        raise ValueError("Truncated VDRQ metadata")
    meta = json.loads(body[off : off + meta_len].decode("utf-8"))
    off += meta_len

    (l_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + l_len + 4 > len(body):
        raise ValueError("Truncated VDRQ left JPEG")
    left_jpg = body[off : off + l_len]
    off += l_len

    (r_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + r_len > len(body):
        raise ValueError("Truncated VDRQ right JPEG")
    right_jpg = body[off : off + r_len]
    return meta, left_jpg, right_jpg


def parse_hd_keyframe_request(body: bytes) -> Tuple[Dict, bytes, bytes]:
    """Decode HDKF request: [4B 'HDKF'][4B meta_len][meta][4B l_len][left_hd_jpg][4B r_len][right_hd_jpg]."""
    if len(body) < 16 or body[:4] != MAGIC_HDKF:
        raise ValueError("Invalid HDKF binary keyframe header")
    off = 4
    (meta_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + meta_len + 8 > len(body):
        raise ValueError("Truncated HDKF metadata")
    meta = json.loads(body[off : off + meta_len].decode("utf-8"))
    off += meta_len

    (l_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + l_len + 4 > len(body):
        raise ValueError("Truncated HDKF left JPEG")
    left_jpg = body[off : off + l_len]
    off += l_len

    (r_len,) = struct.unpack_from("<I", body, off)
    off += 4
    if off + r_len > len(body):
        raise ValueError("Truncated HDKF right JPEG")
    right_jpg = body[off : off + r_len]
    return meta, left_jpg, right_jpg


def pack_binary_frame_response(
    header: Dict[str, object],
    roi_l_jpg: bytes,
    roi_r_jpg: bytes,
    mask_l_png: bytes,
    mask_r_png: bytes,
) -> bytes:
    """Encode VDR2 response: [4B 'VDR2'][4B hdr_len][hdr_utf8][4B rl][rl][4B rr][rr][4B ml][ml][4B mr][mr]."""
    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return b"".join(
        [
            MAGIC_RESP,
            struct.pack("<I", len(hdr_bytes)),
            hdr_bytes,
            struct.pack("<I", len(roi_l_jpg)),
            roi_l_jpg,
            struct.pack("<I", len(roi_r_jpg)),
            roi_r_jpg,
            struct.pack("<I", len(mask_l_png)),
            mask_l_png,
            struct.pack("<I", len(mask_r_png)),
            mask_r_png,
        ]
    )


def make_monitor_grid(
    in_l: np.ndarray,
    out_l: np.ndarray,
    out_r: np.ndarray,
    prov_vis: np.ndarray,
    mask_l: np.ndarray,
    metrics: Dict,
    roi_kb: float,
) -> bytes:
    h, w = in_l.shape[:2]
    in_draw = in_l.copy()
    if np.any(mask_l):
        cnts, _ = cv2.findContours(mask_l.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col_c = (34, 197, 94) if metrics.get("mode") == "preview_mask" else (250, 204, 21)
        cv2.drawContours(in_draw, cnts, -1, col_c, 2)

    def label(img: np.ndarray, txt: str, col=(255, 255, 255)) -> np.ndarray:
        c = img.copy()
        cv2.rectangle(c, (6, 6), (min(w - 6, 14 + len(txt) * 9), 34), (15, 23, 42), -1)
        cv2.putText(c, txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
        return c

    t1 = label(in_draw, f"Input | Mode: {metrics.get('mode', 'idle')}")
    t2 = label(out_l, f"VeriDR L ({metrics.get('latency_ms', 0):.1f} ms | ROI {roi_kb:.1f} KB)", (94, 234, 212))
    t3 = label(out_r, f"VeriDR R ({metrics.get('fps_avg', 0):.0f} FPS)", (94, 234, 212))
    svg_txt = f"Provenance | SVG r={metrics.get('svg_ratio', 1.0)*100:.0f}%"
    t4 = label(prov_vis, svg_txt, (253, 224, 71))

    top = np.concatenate([t1, t2], axis=1)
    bot = np.concatenate([t3, t4], axis=1)
    return encode_rgb_jpeg(np.concatenate([top, bot], axis=0), quality=80)


MONITOR_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>VeriDR Live MR Console v3 (Zero-Base64 ROI + Stereo SAM2 + AI Diagnostics)</title>
<style>
  body { margin:0; font-family:"Segoe UI",sans-serif; background:#0f172a; color:#f8fafc; }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 22px; background:#1e293b; border-bottom:1px solid #334155; }
  .brand { font-size:19px; font-weight:700; color:#5eead4; }
  .controls button { margin-left:8px; padding:8px 14px; border:0; border-radius:8px; font-weight:600; cursor:pointer; }
  .btn-green { background:#16a34a; color:white; }
  .btn-teal { background:#0d9488; color:white; }
  .btn-amber { background:#d97706; color:white; }
  .btn-red { background:#dc2626; color:white; }
  .btn-slate { background:#334155; color:#f8fafc; }
  #errBanner { display:none; padding:10px 22px; background:#7f1d1d; color:#fecaca; font-weight:600; border-bottom:1px solid #dc2626; }
  main { display:grid; grid-template-columns: 1fr 340px; gap:18px; padding:16px 22px; }
  .stage { background:#020617; border-radius:14px; overflow:hidden; border:1px solid #334155; }
  #feed { width:100%; display:block; cursor:crosshair; }
  .panel { background:#1e293b; border-radius:14px; padding:16px; border:1px solid #334155; }
  .kpi-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:12px; }
  .kpi { padding:10px 12px; background:#0f172a; border-radius:10px; }
  .kpi-val { font-size:22px; font-weight:700; color:#5eead4; }
  .kpi-lbl { font-size:12px; color:#94a3b8; }
  .hint { font-size:12.5px; color:#cbd5e1; line-height:1.5; margin-top:8px; }
  .sess { font-family:Consolas,monospace; font-size:11.5px; color:#94a3b8; word-break:break-all; margin-top:10px; }
</style>
</head>
<body>
<header>
  <div class="brand">VeriDR Live MR 10.0.2 UltraHD</div>
  <div class="controls">
    <button class="btn-green" onclick="setMode('preview')">Preview Mask</button>
    <button class="btn-teal" onclick="setMode('diminish')">Start Diminishing</button>
    <button class="btn-slate" onclick="setMode('passthrough')">Passthrough</button>
    <button class="btn-slate" id="btnExp" onclick="toggleCfg('exp')">Exposure: ON</button>
    <button class="btn-slate" id="btnShd" onclick="toggleCfg('shd')">Shadow: OFF</button>
    <button class="btn-teal" id="btnDetail" onclick="toggleDetail()">MI-GAN</button>
    <button class="btn-teal" id="deskBtn" onclick="rememberDesk()">Remember desk</button>
    <button class="btn-amber" onclick="flagBug()">Flag Bug Snapshot</button>
    <button class="btn-red" onclick="resetMem()">Reset Memory</button>
  </div>
</header>
<div id="errBanner"></div>
<main>
  <div class="stage">
    <img id="feed" src="/v1/veridr/latest.jpg" alt="Waiting for PICO stereo stream..."
         onclick="onClickFeed(event, false)" oncontextmenu="onClickFeed(event, true); return false;"/>
  </div>
  <div class="panel">
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-val" id="hfps">--</div><div class="kpi-lbl">Headset FPS (P50)</div></div>
      <div class="kpi"><div class="kpi-val" id="pfps">--</div><div class="kpi-lbl">PC GPU FPS</div></div>
      <div class="kpi"><div class="kpi-val" id="lat">--</div><div class="kpi-lbl">PC GPU ms</div></div>
      <div class="kpi"><div class="kpi-val" id="roikb">--</div><div class="kpi-lbl">ROI Payload KB</div></div>
      <div class="kpi"><div class="kpi-val" id="svg">--</div><div class="kpi-lbl">SVG Pass Rate</div></div>
      <div class="kpi"><div class="kpi-val" id="wb">0</div><div class="kpi-lbl">Write-Back Err</div></div>
    </div>
    <div class="sess" id="detailInfo"></div>
    <p class="hint">
      <b>Left-click top-left Input</b>: add positive target point (green preview first).<br/>
      <b>Right-click top-left Input</b>: add negative exclude point.<br/>
      <b>Remember desk</b> (optional): after mesh lock, move the cup and hands out of view.
      Click before selecting a target. Hold still until ready, replace cup and select within 45 s.<br/>
      <b>Flag Bug Snapshot</b>: saves exact 2x2 frame + JSONL logs for AI agent debugging.
    </p>
    <div class="sess" id="sessInfo">Session: --</div>
  </div>
</main>
<script>
async function rememberDesk() {
  const r = await fetch('/v1/veridr/desk_reference', {method:'POST'});
  if (!r.ok) alert('Clear the current target before capturing an empty desk.');
}
async function syncDetail() {
  const h = await (await fetch('/health')).json();
  const btn = document.getElementById('btnDetail');
  btn.disabled = !h.detail_available;
  btn.dataset.enabled = h.detail_enabled ? '1' : '0';
  btn.textContent = h.detail_enabled ? 'MI-GAN ON' : 'MI-GAN OFF';
}
async function toggleDetail() {
  const enabled = document.getElementById('btnDetail').dataset.enabled !== '1';
  await fetch('/v1/veridr/config',{method:'POST',headers:{'Content-Type':'application/json'},
    body: JSON.stringify({enable_detail:enabled})});
  await syncDetail();
}
syncDetail();
async function poll() {
  try {
    const r = await fetch('/v1/veridr/debug/summary');
    const j = await r.json();
    const m = j.last_metrics || {};
    const desk = document.getElementById('deskBtn');
    desk.textContent = 'Remember desk · ' + (j.desk_reference || 'off');
    desk.disabled = ['attached','waiting'].includes(j.desk_reference);
    document.getElementById('detailInfo').textContent =
      (m.mode || 'idle') + ' · MI-GAN pixels L/R ' + (m.detail_px_l || 0) + '/' + (m.detail_px_r || 0)
      + ' · Observed L ' + Math.round(100*(m.real_coverage || 0)) + '%' + (m.desk_anchor ? ' · Desk anchor' : '')
      + ' · PC pipeline ' + (m.pipeline_ms ?? '--') + ' ms';
    document.getElementById('hfps').textContent = (j.headset_fps?.p50 ? j.headset_fps.p50.toFixed(0) : '--') + ' Hz';
    document.getElementById('pfps').textContent = (m.fps_avg ?? '--') + ' FPS';
    document.getElementById('lat').textContent = (m.latency_ms ?? '--') + ' ms';
    document.getElementById('roikb').textContent = (j.roi_payload_kb?.p50 ?? '--') + ' KB';
    document.getElementById('svg').textContent = m.svg_ratio !== undefined ? Math.round(m.svg_ratio*100) + '%' : '--';
    document.getElementById('wb').textContent = j.write_back_violations ?? 0;
    document.getElementById('sessInfo').textContent = 'Session: ' + j.session_id + ' | Snapshots: ' + (j.recent_snapshots?.length ?? 0);
    const eb = document.getElementById('errBanner');
    if (j.active_error) {
      eb.style.display = 'block';
      eb.textContent = '[' + j.active_error.code + '] ' + j.active_error.hint_zh;
    } else {
      eb.style.display = 'none';
    }
    document.getElementById('feed').src = '/v1/veridr/latest.jpg?t=' + Date.now();
  } catch (e) {}
}
setInterval(poll, 180);
async function onClickFeed(ev, isNeg) {
  const rect = ev.target.getBoundingClientRect();
  const nx = (ev.clientX - rect.left) / rect.width;
  const ny = (ev.clientY - rect.top) / rect.height;
  if (nx <= 0.5 && ny <= 0.5) {
    const u = nx * 2.0, v = ny * 2.0;
    const payload = isNeg
      ? {points: [], negative_points: [[u, v]], append: true, mode: 'preview'}
      : {points: [[u, v]], append: ev.shiftKey, mode: 'preview'};
    await fetch('/v1/veridr/target', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  }
}
async function setMode(m) {
  await fetch('/v1/veridr/target', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({points: [], append: true, mode: m})});
}
async function flagBug() {
  const note = prompt('Optional note for AI agent:', 'Visual artifact or stall observed') || 'User flagged issue';
  await fetch('/v1/veridr/flag_bug', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({note})});
}
let cfgExp = true, cfgShd = false;
async function syncInitialCfg() {
  try {
    const r = await fetch('/health');
    const h = await r.json();
    if (typeof h.exposure_align === 'boolean') cfgExp = h.exposure_align;
    if (typeof h.shadow_removal === 'boolean') cfgShd = h.shadow_removal;
    document.getElementById('btnExp').textContent = 'Exposure: ' + (cfgExp ? 'ON' : 'OFF');
    document.getElementById('btnShd').textContent = 'Shadow: ' + (cfgShd ? 'ON' : 'OFF');
  } catch (e) {}
}
syncInitialCfg();
async function toggleCfg(which) {
  if (which === 'exp') cfgExp = !cfgExp;
  if (which === 'shd') cfgShd = !cfgShd;
  document.getElementById('btnExp').textContent = 'Exposure: ' + (cfgExp ? 'ON' : 'OFF');
  document.getElementById('btnShd').textContent = 'Shadow: ' + (cfgShd ? 'ON' : 'OFF');
  await fetch('/v1/veridr/config', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({enable_exposure_align: cfgExp, enable_shadow_removal: cfgShd})});
}
async function resetMem() { await fetch('/v1/veridr/reset', {method:'POST'}); }
</script>
</body>
</html>
"""


def create_app(
    migan_onnx: Path = DEFAULT_MIGAN_ONNX,
    enable_sam2: bool = False,
    sam2_image_size: int = 512,
    async_fallback: bool = True,
    sam2_stride: int = 1,
    session_id: Optional[str] = None,
    detail_enabled: bool = False,
    sam2_ckpt: Optional[Path] = None,
    sam2_cfg: Optional[str] = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            gpu_executor.shutdown(wait=True)
            codec_pool.shutdown(wait=True)
            if detail is not None:
                detail.close()
            recorder.close()

    app = FastAPI(title="VeriDR Live MR Server", version="14.1.0", lifespan=lifespan)
    engine = VeriDRLiveEngine(
        migan_onnx=migan_onnx,
        enable_sam2=enable_sam2,
        sam2_image_size=sam2_image_size,
        async_fallback=async_fallback,
        sam2_stride=sam2_stride,
        max_keyframes=20,
        sam2_ckpt=sam2_ckpt,
        sam2_cfg=sam2_cfg,
    )
    detail = DetailRepair(migan_onnx) if detail_enabled else None
    use_detail = detail_enabled
    recorder = SessionRecorder(session_id=session_id)
    state_lock = threading.Lock()
    pipeline_lock = threading.Lock()
    latest_monitor_jpg: Dict[str, object] = {"data": None, "frame_id": 0}
    last_metrics: Dict[str, object] = {}
    last_proj_debug: Dict[str, object] = {}
    err_state = {"in_e04": False, "healthy_lat_streak": 0}
    eval_state: Dict[str, object] = {
        "step_id": "",
        "label": "",
        "init_saved": False,
        "mid_saved": False,
        "clean_cnt": 0,
        "last_clean_ts": 0.0,
    }

    # Persistent 2-thread codec pool for parallel L+R JPEG decode & ROI encode (zero per-frame thread spawn!)
    codec_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veridr-codec")
    # Dedicated pre-warmed single-thread GPU pipeline executor (zero default-pool thread wakeup jitter & sticky CUDA TLS!)
    gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="veridr-gpu")
    gpu_executor.submit(lambda: torch.cuda.set_device(0) if torch.cuda.is_available() else None).result()
    decode_stats: Dict[str, object] = {"gpu_decode_failures": 0, "last_warn_ts": 0.0}
    proj_dbg_state: Dict[str, object] = {"last_ts": 0.0, "last_cver": -1}
    hd_diag_saved: Dict[str, bool] = {"kf": False, "roi": False}

    def decode_stereo_jpegs(left_raw: bytes, right_raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
        fut_r = codec_pool.submit(decode_rgb_jpeg, right_raw)
        img_l = decode_rgb_jpeg(left_raw)
        img_r = fut_r.result()
        return img_l, img_r

    @torch.inference_mode()
    def decode_stereo_jpegs_gpu(left_raw: bytes, right_raw: bytes) -> Optional[torch.Tensor]:
        """Hardware GPU nvJPEG batched stereo decode (~1.04 ms for both 640x480 eyes directly into [2,3,H,W] CUDA uint8!)."""
        if (not _HAS_TVIO) or (not torch.cuda.is_available()) or (not left_raw) or (not right_raw):
            return None
        try:
            jt_l = torch.frombuffer(bytearray(left_raw), dtype=torch.uint8)
            jt_r = torch.frombuffer(bytearray(right_raw), dtype=torch.uint8)
            imgs = tvio.decode_jpeg([jt_l, jt_r], mode=tvio.ImageReadMode.RGB, device="cuda")
            if (
                len(imgs) == 2
                and imgs[0].ndim == 3
                and imgs[0].shape[0] == 3
                and imgs[0].shape == imgs[1].shape
                and imgs[0].dtype == torch.uint8
                and imgs[1].dtype == torch.uint8
                and imgs[0].is_cuda
                and imgs[1].is_cuda
            ):
                return torch.stack(imgs, dim=0)
            decode_stats["gpu_decode_failures"] = int(decode_stats["gpu_decode_failures"]) + 1
        except Exception as exc:
            decode_stats["gpu_decode_failures"] = int(decode_stats["gpu_decode_failures"]) + 1
            now_err = time.monotonic()
            if (now_err - float(decode_stats["last_warn_ts"])) >= 5.0:
                decode_stats["last_warn_ts"] = now_err
                recorder.record_event(
                    "gpu_jpeg_decode_failed",
                    source="pc_server",
                    detail={"error": str(exc), "count": decode_stats["gpu_decode_failures"]},
                )
        return None

    if detail is not None and _HAS_TVIO:
        def warm_codecs():
            data = encode_rgb_jpeg(np.zeros((480, 640, 3), dtype=np.uint8), quality=90)
            decoded = decode_stereo_jpegs_gpu(data, data)
            if decoded is not None:
                tvio.encode_jpeg([t[:, :160, :160].contiguous() for t in decoded], quality=95)
        gpu_executor.submit(warm_codecs).result()

    if detail is not None and engine.sam2 is not None and engine.sam2.available:
        # CUDA initialization on the constructor thread does not warm the worker's
        # first transition from prompt decoding to memory tracking at 512.
        def warm_live_worker():
            img = np.full((480,640,3), 105, dtype=np.uint8)
            img[190:302,288:368] = (222,120,84)
            left = np.eye(4)
            right = left.copy()
            right[0,3] = .064
            intr = np.array([500.,500.,320.,240.])
            args = (img, np.roll(img,-32,axis=1), left, right, intr, intr,
                    np.array([0.,0.,1.]), np.array([0.,0.,-1.]))
            try:
                engine.set_targets([(.51,.50)],mode="preview")
                engine.process_stereo_pair(*args,roi_only=True)
                engine.set_targets([],mode="diminish",append=True)
                engine.process_stereo_pair(*args,roi_only=True,return_gpu_rois=True)
                from hd_synth import prewarm_hd_buckets
                prewarm_hd_buckets(engine.device, buckets=(512, 608))
                torch.cuda.synchronize()
            finally:
                engine.reset()
        gpu_executor.submit(warm_live_worker).result()

    # Persistent single-thread monitor grid renderer (bounded snapshot queue + latest-wins live slot, short lock!)
    mon_lock = threading.Lock()
    mon_evt = threading.Event()
    mon_slot: Dict[str, object] = {"job": None, "last_ts": 0.0}
    snap_queue: "queue.Queue[tuple]" = queue.Queue(maxsize=32)

    reveal_audit = RevealAudit()

    def _render_monitor_job(job: tuple) -> None:
        in_copy, out_l_copy, out_r_copy, prov_copy, mask_copy, metrics_copy, roi_kb_v, fid_v, snap_r, reveal = job
        prov_vis = colorize_provenance(in_copy, prov_copy)
        mon_jpg = make_monitor_grid(in_copy, out_l_copy, out_r_copy, prov_vis, mask_copy, metrics_copy, roi_kb_v)
        with state_lock:
            latest_monitor_jpg["data"] = mon_jpg
            latest_monitor_jpg["frame_id"] = fid_v
            if metrics_copy.get("dr_mode") == "diminish" and metrics_copy.get("has_target"):
                latest_monitor_jpg["active"] = (time.monotonic(), fid_v, mon_jpg)
        if snap_r:
            recorder.maybe_save_snapshot(snap_r, fid_v, mon_jpg)
        if reveal is None:
            reveal_audit.clear()
        else:
            ts, right_raw, right_mask, geometry = reveal
            try:
                report = reveal_audit.observe(fid_v, ts, metrics_copy["control_version"],
                    (in_copy, right_raw), (out_l_copy, out_r_copy), (mask_copy, right_mask), geometry)
                if report:
                    recorder.record_event("revealed_background_proxy", detail=report)
            except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
                reveal_audit.clear()
                recorder.record_event("reveal_audit_error",detail={"reason":str(exc)[:160]})

    def _monitor_worker_loop() -> None:
        while True:
            if not mon_evt.wait(timeout=1.0):
                reveal_audit.clear()
            mon_evt.clear()
            while True:
                try:
                    sjob = snap_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    _render_monitor_job(sjob)
                except Exception:
                    pass
            with mon_lock:
                job = mon_slot["job"]
                mon_slot["job"] = None
            if job is None:
                continue
            try:
                _render_monitor_job(job)
            except Exception:
                pass

    threading.Thread(target=_monitor_worker_loop, daemon=True, name="veridr-monitor-worker").start()

    def schedule_monitor_render(
        in_l: Optional[np.ndarray],
        in_r: Optional[np.ndarray],
        res: FrameResult,
        roi_kb: float,
        geometry: tuple,
        snapshot_reason: Optional[str] = None,
        img_b2_u8_gpu: Optional[torch.Tensor] = None,
    ) -> None:
        now = time.monotonic()
        # Gate snapshot eligibility & 8 Hz monitor rate-limit BEFORE any GPU->CPU copy!
        want_snap = bool(snapshot_reason) and recorder.should_capture_snapshot(snapshot_reason)
        with mon_lock:
            active = res.metrics.get("dr_mode") == "diminish" and res.metrics.get("has_target")
            first_active = active and mon_slot.get("last_active_version") != res.metrics.get("control_version")
            if not want_snap and not first_active and (now - float(mon_slot["last_ts"])) < 0.12:
                return
            if active:
                mon_slot["last_active_version"] = res.metrics.get("control_version")
            mon_slot["last_ts"] = now

        # Perform all GPU->CPU copies & ROI compositing OUTSIDE mon_lock so worker & pipeline never contend!
        if (in_l is None or in_r is None) and img_b2_u8_gpu is not None:
            hwc_cpu = img_b2_u8_gpu.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            in_l = hwc_cpu[0]
            in_r = hwc_cpu[1]
        if in_l is None or in_r is None:
            return

        h_i, w_i = in_l.shape[:2]
        roi_l_np = res.roi_rgb_l
        roi_r_np = res.roi_rgb_r
        if roi_l_np is None and res.gpu_roi_rgb_l_chw is not None and res.gpu_roi_rgb_l_chw.numel() > 0:
            roi_l_np = res.gpu_roi_rgb_l_chw.permute(1, 2, 0).contiguous().cpu().numpy()
        if roi_r_np is None and res.gpu_roi_rgb_r_chw is not None and res.gpu_roi_rgb_r_chw.numel() > 0:
            roi_r_np = res.gpu_roi_rgb_r_chw.permute(1, 2, 0).contiguous().cpu().numpy()

        if (res.prov_l_u8.size == 0 or res.metrics.get("mode") == "hybrid_detail") and res.roi_box_l is not None and roi_l_np is not None:
            in_l_c = in_l.copy()
            out_l_c = in_l_c.copy()
            lx0, ly0, lx1, ly1 = res.roi_box_l
            if roi_l_np.size > 0:
                roi_l_use = roi_l_np
                if roi_l_use.shape[:2] != (ly1 - ly0, lx1 - lx0):
                    roi_l_use = cv2.resize(roi_l_use, (lx1 - lx0, ly1 - ly0), interpolation=cv2.INTER_AREA)
                if res.roi_alpha_l is not None and res.roi_alpha_l.shape == roi_l_use.shape[:2]:
                    al_f = res.roi_alpha_l.astype(np.float32)[..., None] * (1.0 / 255.0)
                    base_l = out_l_c[ly0:ly1, lx0:lx1].astype(np.float32)
                    out_l_c[ly0:ly1, lx0:lx1] = np.clip(
                        roi_l_use.astype(np.float32) * al_f + base_l * (1.0 - al_f) + 0.5, 0.0, 255.0
                    ).astype(np.uint8)
                else:
                    out_l_c[ly0:ly1, lx0:lx1] = roi_l_use
            out_r_c = in_r.copy()
            if res.roi_box_r is not None and roi_r_np is not None and roi_r_np.size > 0:
                rx0, ry0, rx1, ry1 = res.roi_box_r
                roi_r_use = roi_r_np
                if roi_r_use.shape[:2] != (ry1 - ry0, rx1 - rx0):
                    roi_r_use = cv2.resize(roi_r_use, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_AREA)
                if res.roi_alpha_r is not None and res.roi_alpha_r.shape == roi_r_use.shape[:2]:
                    ar_f = res.roi_alpha_r.astype(np.float32)[..., None] * (1.0 / 255.0)
                    base_r = out_r_c[ry0:ry1, rx0:rx1].astype(np.float32)
                    out_r_c[ry0:ry1, rx0:rx1] = np.clip(
                        roi_r_use.astype(np.float32) * ar_f + base_r * (1.0 - ar_f) + 0.5, 0.0, 255.0
                    ).astype(np.uint8)
                else:
                    out_r_c[ry0:ry1, rx0:rx1] = roi_r_use
            prov_c = np.zeros((h_i, w_i), dtype=np.uint8)
            if res.gpu_prov_l_roi is not None and res.gpu_prov_l_roi.numel() > 0:
                pr_np = res.gpu_prov_l_roi.cpu().numpy()
                if pr_np.shape == (ly1 - ly0, lx1 - lx0):
                    prov_c[ly0:ly1, lx0:lx1] = pr_np
            mask_c = np.zeros((h_i, w_i), dtype=bool)
            if res.roi_alpha_l is not None and res.roi_alpha_l.size > 0:
                mask_c[ly0:ly1, lx0:lx1] = res.roi_alpha_l >= 128
        else:
            in_l_c = in_l.copy()
            out_l_c = res.out_l_u8.copy() if res.out_l_u8.size > 0 else in_l_c.copy()
            out_r_c = res.out_r_u8.copy() if res.out_r_u8.size > 0 else in_r.copy()
            prov_c = res.prov_l_u8.copy() if res.prov_l_u8.size > 0 else np.zeros((h_i, w_i), dtype=np.uint8)
            mask_c = res.mask_l.copy() if res.mask_l.size > 0 else np.zeros((h_i, w_i), dtype=bool)

        reveal = None
        if (active and res.metrics.get("stereo_verified") and res.metrics.get("svg_passed")
                and res.roi_box_r is not None and res.roi_alpha_r is not None
                and res.metrics.get("desk_reference")=="off" and mask_c.any()):
            x0,y0,x1,y1 = res.roi_box_r
            if res.roi_alpha_r.shape==(y1-y0,x1-x0):
                mask_r_c = np.zeros_like(mask_c, dtype=bool)
                mask_r_c[y0:y1,x0:x1] = res.roi_alpha_r>=128
                reveal = (now, in_r.copy(), mask_r_c, geometry)
        job = (
            in_l_c,
            out_l_c,
            out_r_c,
            prov_c,
            mask_c,
            dict(res.metrics),
            roi_kb,
            res.frame_id,
            snapshot_reason if want_snap else None,
            reveal,
        )
        if want_snap:
            try:
                snap_queue.put_nowait(job)
            except queue.Full:
                try:
                    snap_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    snap_queue.put_nowait(job)
                except queue.Full:
                    pass
        else:
            with mon_lock:
                mon_slot["job"] = job
        mon_evt.set()

    def _run_frame_pipeline(
        img_l: Optional[np.ndarray],
        img_r: Optional[np.ndarray],
        meta: Dict,
        ml: Optional[np.ndarray],
        mr: Optional[np.ndarray],
        jpeg_quality: int,
        need_full: bool = False,
        left_raw: Optional[bytes] = None,
        right_raw: Optional[bytes] = None,
    ) -> Tuple[FrameResult, List[int], List[int], bytes, bytes, bytes, bytes, int, str, str, str, int, str]:
        pipeline_start = time.perf_counter()
        wfc_l = np.asarray(meta["wfc_l"], dtype=np.float64).reshape(4, 4)
        wfc_r = np.asarray(meta["wfc_r"], dtype=np.float64).reshape(4, 4)
        intr_l = np.asarray(meta["intr_l"], dtype=np.float64).reshape(4)
        intr_r = np.asarray(meta["intr_r"], dtype=np.float64).reshape(4)
        plane_origin = np.asarray(meta.get("plane_origin", [0.0, 0.73, 0.41]), dtype=np.float64).reshape(3)
        plane_normal = np.asarray(meta.get("plane_normal", [0.0, 1.0, 0.0]), dtype=np.float64).reshape(3)
        tracking_valid = bool(meta.get("tracking_valid", True))
        coord_convention = str(meta.get("coord_convention", "opencv"))
        hand_spheres = meta.get("hand_spheres", None)
        client_has_shader_lead = bool(meta.get("shader_lead", False))
        mask_fmt = str(meta.get("mask_format", "png")).lower()

        # Keep 100% of live WebSocket/binary ROI frames on the GPU-direct roi_only=True path; /monitor composites lazily off-critical-path!
        use_roi_only = (not need_full) and (ml is None) and (mr is None)

        img_b2_u8_gpu: Optional[torch.Tensor] = None
        if use_roi_only and (img_l is None or img_r is None) and (left_raw is not None) and (right_raw is not None) and (engine.dr_mode != "preview"):
            img_b2_u8_gpu = decode_stereo_jpegs_gpu(left_raw, right_raw)
        if img_b2_u8_gpu is None and (img_l is None or img_r is None):
            assert left_raw is not None and right_raw is not None
            img_l, img_r = decode_stereo_jpegs(left_raw, right_raw)

        want_gpu_rois = bool(use_roi_only and (img_b2_u8_gpu is not None))
        client_seq_in = int(meta.get("client_seq", -1)) if ("client_seq" in meta and meta.get("client_seq") is not None) else -1
        hd_stashed_in = bool(meta.get("hd_stashed", True))
        defer_hd = bool(use_detail and detail is not None and want_gpu_rois)
        res = engine.process_stereo_pair(
            img_l_rgb=img_l,
            img_r_rgb=img_r,
            wfc_l=wfc_l,
            wfc_r=wfc_r,
            intr_l=intr_l,
            intr_r=intr_r,
            plane_origin=plane_origin,
            plane_normal=plane_normal,
            mask_l=ml,
            mask_r=mr,
            tracking_valid=tracking_valid,
            hand_spheres=hand_spheres,
            coord_convention=coord_convention,
            client_has_shader_lead=client_has_shader_lead,
            roi_only=use_roi_only,
            img_b2_u8_gpu=img_b2_u8_gpu,
            return_gpu_rois=want_gpu_rois,
            client_seq=client_seq_in,
            session_id=recorder.session_id,
            defer_hd_synth=defer_hd,
            hd_stashed=hd_stashed_in,
        )

        res.metrics["desk_reference"] = engine.desk_reference_status()
        res.metrics["desk_anchor"] = bool(engine._plate_active and engine._plate is not None
                                          and engine.anchor_id == engine._plate[0].frame_id)
        frame_dr_mode = str(res.metrics.get("dr_mode", engine.dr_mode))
        is_preview = (frame_dr_mode == "preview")
        if (
            (not is_preview)
            and res.roi_box_l is not None
            and res.roi_box_r is not None
            and res.gpu_roi_rgb_l_chw is not None
            and res.gpu_roi_rgb_r_chw is not None
            and res.roi_alpha_l is not None
            and res.roi_alpha_r is not None
            and _HAS_TVIO
        ):
            if use_detail and detail is not None and img_b2_u8_gpu is not None and res.metrics.get("has_target"):
                t_detail = time.perf_counter()
                eff_plane_origin = np.asarray(res.metrics.get("plane_origin_eff", plane_origin), dtype=np.float64).reshape(3)
                detail.apply(res, img_b2_u8_gpu, (wfc_l, wfc_r), (intr_l, intr_r), eff_plane_origin, plane_normal,
                             coord_convention.lower() in ("unity", "opengl", "yup", "y_up"))
                res.metrics["detail_submit_blend_ms"] = round((time.perf_counter()-t_detail)*1000, 3)
                res.metrics.update(detail.stats())
                res.metrics["neural_calls_total"] = engine.neural_calls + detail.calls
            if defer_hd:
                engine.apply_hd_roi_upgrade(res)
            # v9.0 Zero-CPU-JPEG Fast Path: Batched GPU nvJPEG ROI encode (quality=96 for Native-HD ROIs) + zero-flip R8V7!
            box_l, box_r = res.roi_box_l, res.roi_box_r
            if res.gpu_roi_rgb_l_chw.numel() > 0 and res.gpu_roi_rgb_r_chw.numel() > 0:
                enc_q = max(int(jpeg_quality), 92) if bool(res.metrics.get("hd_active", False)) else int(jpeg_quality)
                enc_l_t, enc_r_t = tvio.encode_jpeg(
                    [res.gpu_roi_rgb_l_chw, res.gpu_roi_rgb_r_chw], quality=enc_q
                )
                roi_l_jpg = enc_l_t.cpu().numpy().tobytes()
                roi_r_jpg = enc_r_t.cpu().numpy().tobytes()
                if (not hd_diag_saved["roi"]) and bool(res.metrics.get("hd_active", False)) and len(roi_l_jpg) > 100:
                    hd_diag_saved["roi"] = True
                    try:
                        (recorder.snapshots_dir / f"diag_hd_roi_f{res.frame_id:05d}_l.jpg").write_bytes(roi_l_jpg)
                        (recorder.snapshots_dir / f"diag_hd_roi_f{res.frame_id:05d}_r.jpg").write_bytes(roi_r_jpg)
                    except Exception:
                        pass
            else:
                roi_l_jpg, roi_r_jpg = b"", b""
            if mask_fmt == "r8" and res.roi_alpha_l_bot is not None and res.roi_alpha_r_bot is not None:
                mask_l_bytes = encode_gray_r8_bottom_up(res.roi_alpha_l_bot)
                mask_r_bytes = encode_gray_r8_bottom_up(res.roi_alpha_r_bot)
            else:
                mask_enc = encode_gray_r8 if mask_fmt == "r8" else encode_gray_png
                mask_l_bytes = mask_enc(res.roi_alpha_l)
                mask_r_bytes = mask_enc(res.roi_alpha_r)
        else:
            if is_preview:
                box_l, roi_rgb_l, roi_mask_l = extract_roi_patch(res.out_l_u8, res.mask_l, pad_px=10, core_radius_px=0, feather_px=3)
                box_r, roi_rgb_r, roi_mask_r = extract_roi_patch(res.out_r_u8, res.mask_r, pad_px=10, core_radius_px=0, feather_px=3)
            elif (
                res.roi_box_l is not None
                and res.roi_box_r is not None
                and res.roi_rgb_l is not None
                and res.roi_rgb_r is not None
                and res.roi_alpha_l is not None
                and res.roi_alpha_r is not None
            ):
                box_l, roi_rgb_l, roi_mask_l = res.roi_box_l, res.roi_rgb_l, res.roi_alpha_l
                box_r, roi_rgb_r, roi_mask_r = res.roi_box_r, res.roi_rgb_r, res.roi_alpha_r
            else:
                box_l, roi_rgb_l, roi_mask_l = extract_roi_patch(res.out_l_u8, res.mask_l, pad_px=24, core_radius_px=4, feather_px=5)
                box_r, roi_rgb_r, roi_mask_r = extract_roi_patch(res.out_r_u8, res.mask_r, pad_px=24, core_radius_px=4, feather_px=5)

            mask_encoder = encode_gray_r8 if mask_fmt == "r8" else encode_gray_png
            if roi_rgb_l.size > 0 and roi_rgb_r.size > 0:
                fut_r = codec_pool.submit(lambda: (encode_rgb_jpeg(roi_rgb_r, quality=jpeg_quality), mask_encoder(roi_mask_r)))
                roi_l_jpg = encode_rgb_jpeg(roi_rgb_l, quality=jpeg_quality)
                mask_l_bytes = mask_encoder(roi_mask_l)
                roi_r_jpg, mask_r_bytes = fut_r.result()
            else:
                roi_l_jpg = encode_rgb_jpeg(roi_rgb_l, quality=jpeg_quality)
                roi_r_jpg = encode_rgb_jpeg(roi_rgb_r, quality=jpeg_quality)
                mask_l_bytes = mask_encoder(roi_mask_l)
                mask_r_bytes = mask_encoder(roi_mask_r)
        res.metrics["pipeline_ms"] = round((time.perf_counter() - pipeline_start) * 1000, 2)
        roi_bytes_total = len(roi_l_jpg) + len(roi_r_jpg) + len(mask_l_bytes) + len(mask_r_bytes)

        if img_b2_u8_gpu is not None:
            h_img, w_img = int(img_b2_u8_gpu.shape[2]), int(img_b2_u8_gpu.shape[3])
        elif img_l is not None:
            h_img, w_img = img_l.shape[:2]
        else:
            h_img, w_img = 480, 640

        frame_sess_id = recorder.session_id
        frame_cver = int(res.metrics.get("control_version", engine.control_version))
        now_dbg = time.monotonic()
        need_proj_dbg = (frame_cver != int(proj_dbg_state["last_cver"])) or ((now_dbg - float(proj_dbg_state["last_ts"])) >= 0.12)
        new_proj_dict: Optional[Dict[str, object]] = None
        if need_proj_dbg:
            proj_dbg_state["last_ts"] = now_dbg
            proj_dbg_state["last_cver"] = frame_cver
            R_l = wfc_l[:3, :3]
            det3 = (
                float(R_l[0, 0]) * (float(R_l[1, 1]) * float(R_l[2, 2]) - float(R_l[1, 2]) * float(R_l[2, 1]))
                - float(R_l[0, 1]) * (float(R_l[1, 0]) * float(R_l[2, 2]) - float(R_l[1, 2]) * float(R_l[2, 0]))
                + float(R_l[0, 2]) * (float(R_l[1, 0]) * float(R_l[2, 1]) - float(R_l[1, 1]) * float(R_l[2, 0]))
            )
            with engine._lock:
                wpts_snap = list(engine.target_world_points)
            proj_list = []
            if wpts_snap:
                y_up_dbg = coord_convention.lower() in ("unity", "opengl", "yup", "y_up")
                cfw_l_dbg = _fast_se3_inv_np(wfc_l)
                for wp in wpts_snap:
                    cp = cfw_l_dbg[:3, :3] @ wp + cfw_l_dbg[:3, 3]
                    if cp[2] > 0.05:
                        u_n = float((intr_l[0] * cp[0] / max(cp[2], 1e-4) + intr_l[2]) / max(w_img, 1))
                        v_px = (intr_l[3] - intr_l[1] * cp[1] / max(cp[2], 1e-4)) if y_up_dbg else (intr_l[1] * cp[1] / max(cp[2], 1e-4) + intr_l[3])
                        v_n = float(v_px / max(h_img, 1))
                    else:
                        u_n, v_n = -1.0, -1.0
                    proj_list.append({"wp": [round(float(x), 4) for x in wp], "cp": [round(float(x), 4) for x in cp], "uv": [round(u_n, 4), round(v_n, 4)]})
            new_proj_dict = {
                "img_wh": [int(w_img), int(h_img)],
                "wfc_l_pos": [round(float(x), 4) for x in wfc_l[:3, 3]],
                "wfc_r_pos": [round(float(x), 4) for x in wfc_r[:3, 3]],
                "wfc_l_colX": [round(float(x), 4) for x in wfc_l[:3, 0]],
                "wfc_l_colY": [round(float(x), 4) for x in wfc_l[:3, 1]],
                "wfc_l_colZ": [round(float(x), 4) for x in wfc_l[:3, 2]],
                "wfc_l_det3": round(det3, 4),
                "intr_l": [round(float(x), 2) for x in intr_l],
                "intr_r": [round(float(x), 2) for x in intr_r],
                "coord_convention": coord_convention,
                "world_pts_proj": proj_list,
                "dr_mode": frame_dr_mode,
            }

        with state_lock:
            last_metrics.clear()
            last_metrics.update(res.metrics)
            if roi_l_jpg:
                latest_monitor_jpg["hd_roi_l"] = (int(res.frame_id), roi_l_jpg)
            if new_proj_dict is not None:
                last_proj_debug.clear()
                last_proj_debug.update(new_proj_dict)

        with state_lock:
            cur_eval_step = str(eval_state["step_id"])
        if cur_eval_step:
            res.metrics["eval_step"] = cur_eval_step

        recorder.record_metrics(res.metrics, roi_bytes_total)

        err_code = str(res.metrics.get("error_code", ""))
        lat_ms = float(res.metrics.get("latency_ms", 0.0))
        snap_reason: Optional[str] = None
        # Auto-capture clean milestone 4-quadrant + HD ROI snapshots during guided paper evaluation!
        if cur_eval_step and cur_eval_step != "done" and frame_dr_mode == "diminish" and bool(res.metrics.get("has_target", False)):
            cov_ev = float(res.metrics.get("real_coverage", 0.0))
            hole_ev = float(res.metrics.get("hole_fraction_l", 0.0))
            hd_ev = bool(res.metrics.get("hd_active", False))
            now_ev = time.monotonic()
            with state_lock:
                if (not eval_state["init_saved"]) and hole_ev >= 0.35:
                    eval_state["init_saved"] = True
                    snap_reason = f"EVAL_{cur_eval_step}_init"
                elif (not eval_state["mid_saved"]) and cov_ev >= 0.65:
                    eval_state["mid_saved"] = True
                    snap_reason = f"EVAL_{cur_eval_step}_mid"
                elif cov_ev >= 0.85 and hd_ev and int(eval_state["clean_cnt"]) < 3 and (now_ev - float(eval_state["last_clean_ts"])) >= 6.0:
                    eval_state["clean_cnt"] = int(eval_state["clean_cnt"]) + 1
                    eval_state["last_clean_ts"] = now_ev
                    snap_reason = f"EVAL_{cur_eval_step}_clean{eval_state['clean_cnt']}"
                    if roi_l_jpg:
                        try:
                            (recorder.snapshots_dir / f"f{res.frame_id:05d}_{snap_reason}_HD_L.jpg").write_bytes(roi_l_jpg)
                        except Exception:
                            pass
        # Deduplicate E04 episode transitions (1 event per failure episode, not 30/sec!) and clear independently of SVG/latency!
        if err_code:
            if not err_state["in_e04"]:
                err_state["in_e04"] = True
                recorder.record_event("target_error", source="pc_server", error_code=err_code)
            snap_reason = err_code
        elif bool(res.metrics.get("has_target", False)) or frame_dr_mode == "passthrough":
            if err_state["in_e04"]:
                err_state["in_e04"] = False
                recorder.record_event("error_cleared", source="pc_server", detail={"error_code": "E04_NO_TARGET_FOUND"})

        if not bool(res.metrics.get("svg_passed", True)):
            recorder.record_event("svg_rejected", source="pc_server", detail={"svg_ratio": res.metrics.get("svg_ratio")})
            if snap_reason is None:
                snap_reason = "SVG_REJECT"

        if lat_ms > 150.0:
            err_state["healthy_lat_streak"] = 0
            recorder.record_event("latency_spike", source="pc_server", error_code="E05_HIGH_LATENCY", detail={"latency_ms": lat_ms})
            if snap_reason is None:
                snap_reason = "E05_HIGH_LATENCY"
        else:
            err_state["healthy_lat_streak"] += 1
            if err_state["healthy_lat_streak"] >= 5 and recorder.active_error and recorder.active_error.get("code") == "E05_HIGH_LATENCY" and recorder.active_error.get("source") == "pc_server":
                recorder.clear_error(error_code="E05_HIGH_LATENCY", source="pc_server")

        schedule_monitor_render(
            img_l, img_r, res, roi_bytes_total / 1024.0,
            geometry=((wfc_l,wfc_r),(intr_l,intr_r),plane_origin,plane_normal,
                      coord_convention.lower() in ("unity","opengl","yup","y_up")),
            snapshot_reason=snap_reason, img_b2_u8_gpu=img_b2_u8_gpu,
        )
        err_hint = ERROR_CATALOG.get(err_code, {}).get("human_zh", "") if err_code else ""
        return (
            res, box_l, box_r, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes,
            roi_bytes_total, err_code, err_hint, frame_sess_id, frame_cver, frame_dr_mode,
        )

    @app.get("/health")
    def health() -> Dict[str, object]:
        with state_lock:
            lm = dict(last_metrics)
        fsg_h = getattr(engine, "_fast_stereo_graph", None)
        return {
            "ok": True,
            "build_id": "veridr-live-rtx5070-v14.1.0",
            "engine_codename": "veridr-live-rtx5070-v14.1.0",
            "engine_version": "14.1.0",
            "eval_step": str(eval_state["step_id"]),
            "desk_reference": engine.desk_reference_status(),
            "detail_available": detail is not None,
            "detail_enabled": use_detail,
            "detail": detail.stats() if detail else {},
            "gpu_nvjpeg_ws": bool(_HAS_TVIO),
            "compact_viewport_cudagraph": bool(fsg_h is not None and getattr(fsg_h, "vp_sm_ready", False)),
            "gpu_decode_failures": int(decode_stats["gpu_decode_failures"]),
            "metrics_dropped": int(getattr(recorder, "metrics_dropped", 0)),
            "mask_formats_supported": ["png", "r8"],
            "fallback_mode": engine.fallback_mode,
            "binary_endpoint": "/v1/veridr/frame_bin",
            "ws_endpoint": "/v1/veridr/ws",
            "hd_endpoint": "/v1/veridr/hd_keyframe",
            "hd_synth_enabled": bool(engine.enable_hd_synth),
            "hd_kf_count": engine.hd_keyframe_count(),
            "hd_attach_ok": engine.hd_attach_ok,
            "hd_attach_rejected": engine.hd_attach_rejected,
            "session_id": recorder.session_id,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "sam2_enabled": bool(engine.sam2 is not None and engine.sam2.available),
            "sam2_model": engine.sam2.ckpt_name if engine.sam2 is not None else "",
            "sam2_image_size": engine.sam2.image_size if engine.sam2 is not None else 0,
            "sam2_cudagraph": bool(engine.sam2 is not None and engine.sam2.cudagraph_ready),
            "sam2_batch2_cudagraph": bool(engine.sam2 is not None and engine.sam2.batch2_ready),
            "sam2_track_cudagraph": bool(engine.sam2 is not None and getattr(engine.sam2, "track_cudagraph_ready", False)),
            "sam2_memenc_cudagraph": bool(engine.sam2 is not None and getattr(engine.sam2, "mem_enc_cudagraph_ready", False)),
            "sam2_video_memory": bool(engine.sam2 is not None and engine.sam2.video_memory_ready),
            "sam2_stride": engine.sam2_stride,
            "mask_scope": engine.mask_scope,
            "exposure_align": engine.enable_exposure_align,
            "shadow_removal": engine.enable_shadow_removal,
            "async_fallback": engine.async_fallback,
            "dr_mode": engine.dr_mode,
            "memory_count": len(engine.memory),
            "blur_skips_total": engine.blur_skips,
            "neural_calls_total": engine.neural_calls + (detail.calls if detail else 0),
            "sam2_calls_total": engine.sam2_calls,
            "svg_rejections_total": engine.svg_rejections,
            "write_back_violations": engine.write_back_violations,
            "active_error": recorder.active_error,
            "last_metrics": lm,
        }

    @app.post("/v1/veridr/config")
    def update_live_config(req: LiveConfigRequest) -> Dict[str, object]:
        nonlocal use_detail
        with pipeline_lock:
            if req.enable_detail is not None and detail is not None:
                use_detail = req.enable_detail
                detail.patch = None
                detail.future = None if detail.future is None or detail.future.done() else detail.future
                detail.ignore_pending = detail.future is not None
            if req.enable_exposure_align is not None:
                engine.enable_exposure_align = bool(req.enable_exposure_align)
            if req.enable_shadow_removal is not None:
                engine.enable_shadow_removal = bool(req.enable_shadow_removal)
            if req.enable_hd_synth is not None:
                engine.enable_hd_synth = bool(req.enable_hd_synth)
            if req.sam2_stride is not None:
                engine.sam2_stride = max(1, min(12, int(req.sam2_stride)))
            exp_v = engine.enable_exposure_align
            shd_v = engine.enable_shadow_removal
            hd_v = engine.enable_hd_synth
            str_v = engine.sam2_stride
        recorder.record_event(
            "config_updated",
            source="control",
            detail={
                "exposure_align": exp_v,
                "shadow_removal": shd_v,
                "hd_synth": hd_v,
                "sam2_stride": str_v,
            },
        )
        return {
            "ok": True,
            "detail_enabled": use_detail,
            "exposure_align": exp_v,
            "shadow_removal": shd_v,
            "hd_synth_enabled": hd_v,
            "sam2_stride": str_v,
        }

    @app.post("/v1/veridr/eval_step")
    def set_eval_step(req: EvalStepRequest) -> Dict[str, object]:
        with pipeline_lock:
            if req.sam2_stride is not None:
                engine.sam2_stride = max(1, min(12, int(req.sam2_stride)))
            if req.reset_memory:
                engine.reset()
                engine.dr_mode = "passthrough"
                engine.dr_enabled = False
                if detail is not None:
                    detail.patch = None
                    detail.ignore_pending = detail.future is not None
            cur_stride = engine.sam2_stride
            cur_fid = engine.frame_counter
        with state_lock:
            eval_state["step_id"] = str(req.step_id or "")
            eval_state["label"] = str(req.label or "")
            eval_state["init_saved"] = False
            eval_state["mid_saved"] = False
            eval_state["clean_cnt"] = 0
            eval_state["last_clean_ts"] = 0.0
        recorder.record_event(
            "eval_step_started",
            source="control",
            detail={
                "step_id": str(req.step_id or ""),
                "label": str(req.label or ""),
                "sam2_stride": cur_stride,
                "reset_memory": bool(req.reset_memory),
                "frame_id": cur_fid,
            },
        )
        return {"ok": True, "eval_step": str(req.step_id or ""), "sam2_stride": cur_stride}

    @app.post("/v1/veridr/hd_keyframe")
    async def upload_hd_keyframe(request: Request) -> JSONResponse:
        """Async Native-HD stereo keyframe attachment bound strictly by (session_id, client_seq)."""
        try:
            body = await request.body()
            meta, left_jpg, right_jpg = parse_hd_keyframe_request(body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid HDKF payload: {exc}")

        req_sess = str(meta.get("session_id", "") or "")
        if req_sess and req_sess != recorder.session_id:
            return JSONResponse({"ok": False, "reason": "session_mismatch", "expected_session_id": recorder.session_id})
        seq_i = int(meta.get("client_seq", -1))
        intr_l_hd = np.asarray(meta["intr_l"], dtype=np.float32).reshape(4) if "intr_l" in meta and meta["intr_l"] is not None else None
        intr_r_hd = np.asarray(meta["intr_r"], dtype=np.float32).reshape(4) if "intr_r" in meta and meta["intr_r"] is not None else None

        loop = asyncio.get_running_loop()
        # Decode full-res JPEGs on CPU codec_pool off the GPU critical path (0.0 ms tracking contention!)
        try:
            img_l_np, img_r_np = await loop.run_in_executor(codec_pool, decode_stereo_jpegs, left_jpg, right_jpg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid HD JPEG: {exc}")

        def _attach_gpu() -> Dict[str, object]:
            t_l = torch.from_numpy(img_l_np).permute(2, 0, 1).contiguous()
            t_r = torch.from_numpy(img_r_np).permute(2, 0, 1).contiguous()
            # attach_hd_keyframe builds the GPU HD pack unlocked and uses fine-grained self._lock for atomic swap!
            return engine.attach_hd_keyframe(
                session_id=req_sess or recorder.session_id,
                client_seq=seq_i,
                hd_l_u8_chw=t_l,
                hd_r_u8_chw=t_r,
                hd_intr_l=intr_l_hd,
                hd_intr_r=intr_r_hd,
            )

        res_hd = await loop.run_in_executor(gpu_executor, _attach_gpu)
        if res_hd.get("ok"):
            if not hd_diag_saved["kf"]:
                hd_diag_saved["kf"] = True
                try:
                    (recorder.snapshots_dir / f"diag_hd_kf_seq{seq_i}_l.jpg").write_bytes(left_jpg)
                except Exception:
                    pass
            res_hd["hd_l_mean"] = round(float(img_l_np[::4, ::4].mean()), 1)
            res_hd["hd_l_black_frac"] = round(float((img_l_np[::4, ::4].max(axis=2) < 6).mean()), 5)
            recorder.record_event("hd_keyframe_attached", source="pc_server", detail=res_hd)
        return JSONResponse(res_hd)

    @app.post("/v1/veridr/desk_reference")
    def remember_desk() -> Dict[str, object]:
        with pipeline_lock:
            if not engine.arm_desk_reference():
                raise HTTPException(409, "Clear current selection first")
        recorder.record_event("desk_reference_armed", source="control")
        return {"ok": True, "desk_reference": "waiting"}

    @app.post("/v1/veridr/target")
    def set_target(req: TargetRequest) -> Dict[str, object]:
        pos = [(p[0], p[1]) for p in req.points if len(p) == 2]
        neg = [(p[0], p[1]) for p in req.negative_points if len(p) == 2] if req.negative_points is not None else None
        with pipeline_lock:
            engine.set_targets(
                pos,
                neg_points=neg,
                world_points=req.world_points,
                dr_enabled=req.dr_enabled,
                mode=req.mode,
                append=req.append,
                mask_scope=req.mask_scope,
            )
            err_state["in_e04"] = False
            tgt_pts = list(engine.target_points)
            w_pts = [wp.tolist() for wp in engine.target_world_points]
            neg_pts = list(engine.negative_points)
            cur_mode = engine.dr_mode
            cur_en = engine.dr_enabled
            cur_cver = engine.control_version
            cur_scope = engine.mask_scope
        recorder.clear_error(error_code="E04_NO_TARGET_FOUND")
        recorder.record_event(
            "target_updated",
            source="control",
            detail={
                "pos": tgt_pts,
                "world_pts": w_pts,
                "neg": neg_pts,
                "mode": cur_mode,
                "mask_scope": cur_scope,
                "control_version": cur_cver,
            },
        )
        return {
            "ok": True,
            "control_version": cur_cver,
            "targets": tgt_pts,
            "world_targets": w_pts,
            "negative_targets": neg_pts,
            "dr_mode": cur_mode,
            "dr_enabled": cur_en,
            "mask_scope": cur_scope,
        }

    @app.post("/v1/veridr/event")
    def ingest_client_event(req: ClientEventRequest) -> Dict[str, object]:
        entry = recorder.record_event(req.event, source="pico_client", error_code=req.error_code, detail=req.detail)
        return {"ok": True, "recorded": entry}

    @app.post("/v1/veridr/flag_bug")
    def flag_bug(req: FlagBugRequest) -> Dict[str, object]:
        with state_lock:
            jpg = latest_monitor_jpg["data"]
            fid = int(latest_monitor_jpg["frame_id"] or last_metrics.get("frame_id", 0))
            recent = latest_monitor_jpg.get("active")
            hd_snap = latest_monitor_jpg.get("hd_roi_l")
        # Preserve the exact flag frame AND the most recent active output when
        # a button sequence has already returned the headset to passthrough.
        previous = None
        if recent and recent[1] != fid and time.monotonic() - recent[0] < 12.:
            path = recorder.maybe_save_snapshot("BEFORE_USER_FLAG", recent[1], recent[2], force=True)
            previous = str(path) if path else None
        hd_snap_path = None
        if hd_snap and isinstance(hd_snap[1], bytes):
            hp = recorder.maybe_save_snapshot("USER_BUG_FLAG_HD_L", int(hd_snap[0]), hd_snap[1], force=True)
            hd_snap_path = str(hp) if hp else None
        snap_path = None
        if isinstance(jpg, bytes):
            p = recorder.maybe_save_snapshot("USER_BUG_FLAG", fid, jpg, force=True)
            snap_path = str(p) if p else None
        recorder.record_event("user_bug_flag", source="user", detail={"note": req.note, "frame_id": fid, "snapshot": snap_path, "hd_roi_l": hd_snap_path, "prior_active": previous})
        return {"ok": True, "session_id": recorder.session_id, "frame_id": fid, "snapshot": snap_path}

    @app.post("/v1/veridr/reset")
    def reset_engine() -> Dict[str, object]:
        with pipeline_lock:
            engine.reset()
            err_state["in_e04"] = False
            err_state["healthy_lat_streak"] = 0
            cur_cver = engine.control_version
        with state_lock:
            last_metrics.clear()
            latest_monitor_jpg.pop("active", None)
        recorder.record_event("memory_reset", source="control", detail={"control_version": cur_cver})
        return {"ok": True, "memory_count": 0, "control_version": cur_cver}

    @app.get("/v1/veridr/debug/proj")
    def debug_proj() -> Dict[str, object]:
        with state_lock:
            return dict(last_proj_debug)

    @app.get("/v1/veridr/debug/summary")
    def debug_summary() -> Dict[str, object]:
        with state_lock:
            lm = dict(last_metrics)
        return recorder.build_ai_summary(
            extra={
                "dr_mode": engine.dr_mode,
                "desk_reference": engine.desk_reference_status(),
                "memory_count": len(engine.memory),
                "sam2_calls_total": engine.sam2_calls,
                "write_back_violations": engine.write_back_violations,
                "last_metrics": lm,
            }
        )

    def _run_frame_pipeline_serialized(
        img_l: Optional[np.ndarray],
        img_r: Optional[np.ndarray],
        meta: Dict,
        ml: Optional[np.ndarray],
        mr: Optional[np.ndarray],
        jpeg_quality: int,
        need_full: bool = False,
        left_raw: Optional[bytes] = None,
        right_raw: Optional[bytes] = None,
    ) -> Tuple[FrameResult, List[int], List[int], bytes, bytes, bytes, bytes, int, str, str, str, int, str]:
        with pipeline_lock:
            return _run_frame_pipeline(
                img_l, img_r, meta, ml, mr, jpeg_quality,
                need_full=need_full, left_raw=left_raw, right_raw=right_raw,
            )

    @app.websocket("/v1/veridr/ws")
    async def process_frame_ws(ws: WebSocket) -> None:
        """Full-duplex latest-wins binary WebSocket stream (VDRQ -> VDR2 with zero queue buildup)."""
        await ws.accept()
        recorder.record_event("ws_client_connected", source="pc_server")
        latest_body: List[Optional[bytes]] = [None]
        new_frame_evt = asyncio.Event()
        closed_evt = asyncio.Event()

        async def _recv_loop() -> None:
            try:
                while True:
                    body = await ws.receive_bytes()
                    latest_body[0] = body
                    new_frame_evt.set()
            except WebSocketDisconnect:
                pass
            except Exception:
                pass
            finally:
                closed_evt.set()
                new_frame_evt.set()

        loop = asyncio.get_running_loop()
        recv_task = asyncio.create_task(_recv_loop())
        try:
            while not closed_evt.is_set():
                await new_frame_evt.wait()
                if closed_evt.is_set():
                    break
                body = latest_body[0]
                latest_body[0] = None
                new_frame_evt.clear()
                if body is None:
                    continue
                client_seq = 0
                try:
                    meta, left_jpg, right_jpg = parse_binary_frame_request(body)
                    jpeg_quality = int(meta.get("jpeg_quality", 82))
                    client_seq = int(meta.get("client_seq", 0))

                    def _exec_ws():
                        return _run_frame_pipeline_serialized(
                            None, None, meta, None, None, jpeg_quality,
                            left_raw=left_jpg, right_raw=right_jpg,
                        )

                    (
                        res, box_l, box_r, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes,
                        roi_bytes_total, err_code, err_hint, frame_sess_id, frame_cver, frame_dr_mode,
                    ) = await loop.run_in_executor(gpu_executor, _exec_ws)
                    header: Dict[str, object] = {
                        "ok": True,
                        "client_seq": client_seq,
                        "control_version": frame_cver,
                        "est_depth_m": float(res.metrics.get("est_depth_m", 0.0)),
                        "session_id": frame_sess_id,
                        "dr_mode": frame_dr_mode,
                        "mask_scope": str(res.metrics.get("mask_scope", "auto")),
                        "has_target": bool(res.metrics.get("has_target", False)),
                        "error_code": err_code,
                        "error_hint": err_hint,
                        "metrics": res.metrics,
                        "roi_bytes": roi_bytes_total,
                        "roi_box_l": box_l,
                        "roi_box_r": box_r,
                        "vel_uv_l": res.metrics.get("vel_uv_l", [0.0, 0.0]),
                        "vel_uv_r": res.metrics.get("vel_uv_r", [0.0, 0.0]),
                        "need_hd_kf": bool(res.metrics.get("need_hd_kf", False)),
                        "need_hd_seq": int(res.metrics.get("need_hd_seq", -1)),
                        "hd_active": bool(res.metrics.get("hd_active", False)),
                        "hd_scale": float(res.metrics.get("hd_scale", 1.0)),
                        "hd_pixel_area_ratio": float(res.metrics.get("hd_pixel_area_ratio", 1.0)),
                    }
                    payload = pack_binary_frame_response(header, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes)
                    if not closed_evt.is_set():
                        await ws.send_bytes(payload)
                except Exception as exc:
                    recorder.record_event("ws_pipeline_error", source="pc_server", detail={"client_seq": client_seq, "error": str(exc)})
                    if not closed_evt.is_set():
                        err_hdr = {"ok": False, "client_seq": client_seq, "error_code": "E03_PC_UNREACHABLE", "error_hint": str(exc)}
                        try:
                            await ws.send_bytes(pack_binary_frame_response(err_hdr, b"", b"", b"", b""))
                        except Exception:
                            break
        finally:
            recv_task.cancel()
            try:
                await recv_task
            except BaseException:
                pass
            recorder.record_event("ws_client_disconnected", source="pc_server")

    @app.post("/v1/veridr/frame_bin")
    async def process_frame_binary(request: Request) -> Response:
        """Zero-Base64 compact binary stereo frame endpoint (VDRQ -> VDR2), off event loop."""
        try:
            body = await request.body()
            meta, left_jpg, right_jpg = parse_binary_frame_request(body)
            jpeg_quality = int(meta.get("jpeg_quality", 84))

            def _exec_bin():
                return _run_frame_pipeline_serialized(
                    None, None, meta, None, None, jpeg_quality,
                    left_raw=left_jpg, right_raw=right_jpg,
                )

            (
                res, box_l, box_r, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes,
                roi_bytes_total, err_code, err_hint, frame_sess_id, frame_cver, frame_dr_mode,
            ) = await asyncio.get_running_loop().run_in_executor(gpu_executor, _exec_bin)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid binary frame payload: {exc}")

        header: Dict[str, object] = {
            "ok": True,
            "client_seq": int(meta.get("client_seq", 0)),
            "control_version": frame_cver,
            "est_depth_m": float(res.metrics.get("est_depth_m", 0.0)),
            "session_id": frame_sess_id,
            "dr_mode": frame_dr_mode,
            "mask_scope": str(res.metrics.get("mask_scope", "auto")),
            "has_target": bool(res.metrics.get("has_target", False)),
            "error_code": err_code,
            "error_hint": err_hint,
            "metrics": res.metrics,
            "roi_bytes": roi_bytes_total,
            "roi_box_l": box_l,
            "roi_box_r": box_r,
            "vel_uv_l": res.metrics.get("vel_uv_l", [0.0, 0.0]),
            "vel_uv_r": res.metrics.get("vel_uv_r", [0.0, 0.0]),
            "need_hd_kf": bool(res.metrics.get("need_hd_kf", False)),
            "need_hd_seq": int(res.metrics.get("need_hd_seq", -1)),
            "hd_active": bool(res.metrics.get("hd_active", False)),
            "hd_scale": float(res.metrics.get("hd_scale", 1.0)),
            "hd_pixel_area_ratio": float(res.metrics.get("hd_pixel_area_ratio", 1.0)),
        }
        payload = pack_binary_frame_response(header, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes)
        return Response(content=payload, media_type="application/octet-stream")

    @app.post("/v1/veridr/frame")
    async def process_frame(
        left_jpg: UploadFile = File(...),
        right_jpg: UploadFile = File(...),
        meta_json: str = Form(...),
        mask_l_png: Optional[UploadFile] = File(None),
        mask_r_png: Optional[UploadFile] = File(None),
        jpeg_quality: int = Form(84),
        return_full: bool = Form(False),
    ) -> JSONResponse:
        try:
            meta = json.loads(meta_json)
            raw_l = await left_jpg.read()
            raw_r = await right_jpg.read()
            raw_ml = await mask_l_png.read() if mask_l_png is not None else None
            raw_mr = await mask_r_png.read() if mask_r_png is not None else None

            def _exec_json():
                img_l, img_r = decode_stereo_jpegs(raw_l, raw_r)
                ml = decode_mask_png(raw_ml) if raw_ml is not None else None
                mr = decode_mask_png(raw_mr) if raw_mr is not None else None
                return _run_frame_pipeline_serialized(img_l, img_r, meta, ml, mr, jpeg_quality, need_full=return_full)

            (
                res, box_l, box_r, roi_l_jpg, roi_r_jpg, mask_l_bytes, mask_r_bytes,
                roi_bytes_total, err_code, err_hint, frame_sess_id, frame_cver, frame_dr_mode,
            ) = await asyncio.get_running_loop().run_in_executor(gpu_executor, _exec_json)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid frame payload: {exc}")

        resp_body: Dict[str, object] = {
            "ok": True,
            "session_id": frame_sess_id,
            "dr_mode": frame_dr_mode,
            "mask_scope": str(res.metrics.get("mask_scope", "auto")),
            "has_target": bool(res.metrics.get("has_target", False)),
            "error_code": err_code,
            "error_hint": err_hint,
            "metrics": res.metrics,
            "roi_bytes": roi_bytes_total,
            "roi_box_l": box_l,
            "roi_box_r": box_r,
            "roi_l_b64": base64.b64encode(roi_l_jpg).decode("ascii"),
            "roi_r_b64": base64.b64encode(roi_r_jpg).decode("ascii"),
            "mask_l_b64": base64.b64encode(mask_l_bytes).decode("ascii"),
            "mask_r_b64": base64.b64encode(mask_r_bytes).decode("ascii"),
        }
        if return_full:
            resp_body["out_l_b64"] = base64.b64encode(encode_rgb_jpeg(res.out_l_u8, jpeg_quality)).decode("ascii")
            resp_body["out_r_b64"] = base64.b64encode(encode_rgb_jpeg(res.out_r_u8, jpeg_quality)).decode("ascii")
        return JSONResponse(resp_body)

    @app.get("/v1/veridr/latest.jpg")
    def latest_jpg() -> Response:
        with state_lock:
            data = latest_monitor_jpg["data"]
        if data is None:
            blank = np.full((360, 640, 3), 24, dtype=np.uint8)
            cv2.putText(blank, "Waiting for PICO stereo stream...", (90, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (148, 163, 184), 2, cv2.LINE_AA)
            data = encode_rgb_jpeg(blank, quality=75)
        return Response(content=data, media_type="image/jpeg")

    @app.get("/monitor", response_class=HTMLResponse)
    def monitor() -> HTMLResponse:
        return HTMLResponse(MONITOR_HTML)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriDR Live MR Split-Compute Server v14.0.0 (WS + CUDAGraph SAM2.1 Base+@512 + Complex-Fill)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--migan-onnx", type=Path, default=DEFAULT_MIGAN_ONNX)
    parser.add_argument("--enable-sam2", action="store_true", help="Load warmed-up CUDAGraph SAM 2.1 (Base+ default, Tiny fallback)")
    parser.add_argument("--sam2-ckpt", type=Path, default=None, help="Optional SAM 2.1 checkpoint override")
    parser.add_argument("--sam2-cfg", type=str, default=None, help="Optional SAM 2.1 config name override")
    parser.add_argument("--sam2-size", type=int, default=512, help="SAM 2.1 input size (512=13ms Base+ / 6.5ms Tiny)")
    parser.add_argument("--sam2-stride", type=int, default=1, help="Stereo SAM 2.1 keyframe stride")
    parser.add_argument("--sync-fallback", action="store_true", help="Force synchronous MI-GAN fallback instead of async thread")
    parser.add_argument("--no-detail", action="store_true", help="Disable display-only asynchronous MI-GAN")
    parser.add_argument("--session-id", default=None, help="Optional explicit session ID")
    args = parser.parse_args()

    app = create_app(
        migan_onnx=args.migan_onnx,
        enable_sam2=args.enable_sam2,
        sam2_image_size=args.sam2_size,
        async_fallback=not args.sync_fallback,
        sam2_stride=args.sam2_stride,
        session_id=args.session_id,
        detail_enabled=not args.no_detail,
        sam2_ckpt=args.sam2_ckpt,
        sam2_cfg=args.sam2_cfg,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
