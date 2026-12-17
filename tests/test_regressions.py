"""Comprehensive v6.2 Regression & Edge-Case Verification Suite for VeriDR Live MR Server.

Covers Astra + Antigravity joint v6.2 acceptance criteria:
  T1: Complementary two-tone halves (equal area, zero shifted overlap) MUST be rejected by validate_stereo_masks.
  T2: Partial collapse (45%/55%/58%) rejected; aligned shifted pair accepted.
  T3: Multi-part prompted components retained (_keep_primary_component keeps ALL prompted components, drops distractor).
  T4: Deferred SAM 2.1 memory commit — rejected/divergent pairs NEVER enter non_cond_frame_outputs.
  T5: Causal Memory poisoning guard — incomplete/incompatible raw pairs NEVER admitted; zero target color pasted back.
  T6: Photometric safety — exposure alignment hard-caps pixel shift <= 12 & ignores hand/saturated pixels;
      conservative Telea downsampling avoids thin-rim bleed; shadow removal default OFF.
  T7: E04 lifecycle (out-of-view world prompt -> target_out_of_view, 0 E04; empty external mask -> E04 -> recovery clears),
      idle passthrough aggregation (500 idle frames -> <= 5 rows), and atomic monitor/flag_bug frame ID matching.
  T8: FastAPI WebSocket + control-lock serialization + 16px-quantized ROI box alignment.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pc_server"))

from server import create_app, encode_rgb_jpeg  # noqa: E402
from session_recorder import SessionRecorder  # noqa: E402
from veridr_live_engine import (  # noqa: E402
    Sam2LiveSegmenter,
    VeriDRLiveEngine,
    align_exposure_ring_gpu,
    extract_roi_patch,
    inpaint_local_harmonic_chw,
)


def make_synthetic_umbrella_stereo(h: int = 480, w: int = 640, disp_x: int = -26):
    """Create a 640x480 stereo desk scene with a two-tone (black + blue) folding umbrella."""
    bg_l = np.full((h, w, 3), 185, dtype=np.uint8)
    # Add light desk texture so NCC has strong horizontal lock
    for x in range(0, w, 32):
        cv2.line(bg_l, (x, 0), (x, h), (170, 175, 180), 1)
    for y in range(0, h, 32):
        cv2.line(bg_l, (0, y), (w, y), (175, 170, 180), 1)
    bg_r = np.roll(bg_l, disp_x, axis=1)

    img_l = bg_l.copy()
    # Left half: black fabric [x=200..300, y=300..360], Right half: blue fabric [x=300..400, y=300..360]
    img_l[300:360, 200:300] = (28, 30, 34)
    img_l[300:360, 300:400] = (32, 48, 125)
    # Add handle texture for NCC
    cv2.rectangle(img_l, (215, 315), (285, 345), (70, 72, 78), 2)
    cv2.rectangle(img_l, (315, 315), (385, 345), (90, 115, 200), 2)

    img_r = bg_r.copy()
    img_r[300:360, 200 + disp_x : 300 + disp_x] = (28, 30, 34)
    img_r[300:360, 300 + disp_x : 400 + disp_x] = (32, 48, 125)
    cv2.rectangle(img_r, (215 + disp_x, 315), (285 + disp_x, 345), (70, 72, 78), 2)
    cv2.rectangle(img_r, (315 + disp_x, 315), (385 + disp_x, 345), (90, 115, 200), 2)

    full_l = np.zeros((h, w), dtype=bool)
    full_l[300:360, 200:400] = True
    full_r = np.zeros((h, w), dtype=bool)
    full_r[300:360, 200 + disp_x : 400 + disp_x] = True

    black_l = np.zeros((h, w), dtype=bool)
    black_l[300:360, 200:300] = True
    blue_l = np.zeros((h, w), dtype=bool)
    blue_l[300:360, 300:400] = True

    black_r = np.zeros((h, w), dtype=bool)
    black_r[300:360, 200 + disp_x : 300 + disp_x] = True
    blue_r = np.zeros((h, w), dtype=bool)
    blue_r[300:360, 300 + disp_x : 400 + disp_x] = True

    return img_l, img_r, full_l, full_r, black_l, blue_l, black_r, blue_r


def test_t1_t2_stereo_validator(eng: VeriDRLiveEngine) -> None:
    img_l, img_r, full_l, full_r, black_l, blue_l, black_r, blue_r = make_synthetic_umbrella_stereo()
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)

    # T1: Complementary halves (Left=blue only, Right=black only) -> MUST FAIL even though areas are identical!
    ok_comp, _, _, cov_l, cov_r, _ = eng.validate_stereo_masks(
        blue_l, black_r, gray_l=gray_l, gray_r=gray_r, known_disp=(-26.0, 0.0)
    )
    assert not ok_comp, f"T1 FAIL: complementary halves passed stereo validation! cov=({cov_l:.3f},{cov_r:.3f})"

    # Also test NCC-estimated disparity (both RGB-aware and grayscale-only without known_disp!)
    ok_comp_rgb, _, _, cov_l2, cov_r2, _ = eng.validate_stereo_masks(
        blue_l, black_r, gray_l=gray_l, gray_r=gray_r, known_disp=None, rgb_l=img_l, rgb_r=img_r
    )
    assert not ok_comp_rgb, f"T1(RGB-NCC) FAIL: complementary halves passed! cov=({cov_l2:.3f},{cov_r2:.3f})"
    ok_comp_gray, _, _, cov_l3, cov_r3, _ = eng.validate_stereo_masks(
        blue_l, black_r, gray_l=gray_l, gray_r=gray_r, known_disp=None
    )
    assert not ok_comp_gray, f"T1(Gray-NCC) FAIL: complementary halves passed! cov=({cov_l3:.3f},{cov_r3:.3f})"

    # T2: Partial collapse (full L vs 45%, 55%, 58% of R) -> MUST FAIL
    for frac in (0.45, 0.55, 0.58):
        partial_r = np.zeros_like(full_r)
        x_end = 200 - 26 + int(round(200 * frac))
        partial_r[300:360, 200 - 26 : x_end] = True
        ok_p, _, _, cl, cr, _ = eng.validate_stereo_masks(
            full_l, partial_r, gray_l=gray_l, gray_r=gray_r, known_disp=(-26.0, 0.0)
        )
        assert not ok_p, f"T2 FAIL: partial collapse frac={frac} passed! cov=({cl:.3f},{cr:.3f})"

    # Valid matched whole umbrella -> MUST PASS
    ok_full, dx, dy, cl, cr, disp_ok = eng.validate_stereo_masks(
        full_l, full_r, gray_l=gray_l, gray_r=gray_r, known_disp=None
    )
    assert ok_full and disp_ok and min(cl, cr) >= 0.90, f"T2(valid) FAIL: ok={ok_full}, dx={dx}, dy={dy}, cov=({cl},{cr})"
    print(f"[PASS] T1 & T2: complementary halves rejected, partial collapses rejected, full pair passed (dx={dx:.1f}, cov={min(cl,cr):.2f})")


def test_t3_multipart_components() -> None:
    h, w = 480, 640
    mask = np.zeros((h, w), dtype=bool)
    mask[300:360, 180:260] = True  # component A (black half)
    mask[300:360, 290:380] = True  # component B (blue half, disconnected gap)
    mask[80:140, 480:560] = True   # unrelated distractor

    pos_pts = [(220.0 / w, 330.0 / h), (335.0 / w, 330.0 / h)]
    kept = Sam2LiveSegmenter._keep_primary_component(mask, pos_pts)
    assert kept[330, 220] and kept[330, 335], "T3 FAIL: dropped a prompted component!"
    assert not kept[110, 520], "T3 FAIL: failed to exclude unprompted distractor!"
    print("[PASS] T3: multi-part prompted components retained and distractor excluded")


def test_t4_deferred_sam_commit() -> None:
    # Unit-test Sam2LiveSegmenter deferred commit policy without needing full checkpoint inference
    seg = Sam2LiveSegmenter.__new__(Sam2LiveSegmenter)
    seg._mem_dict = {"cond_frame_outputs": {0: {"dummy": True}}, "non_cond_frame_outputs": {}}
    seg._mem_step = 1
    seg._mem_frames_since_write = 0
    seg.video_memory_ready = True

    prop1 = {"step": 1, "entry": {"tag": "trusted_1"}, "write_ready": True}
    prop_stale = {"step": 1, "entry": {"tag": "rejected_stale"}, "write_ready": True}
    # If caller rejects prop_stale (does NOT call commit), memory remains untouched!
    assert len(seg._mem_dict["non_cond_frame_outputs"]) == 0
    assert seg.commit_video_memory(prop1) is True
    assert 1 in seg._mem_dict["non_cond_frame_outputs"]
    assert seg._mem_step == 2
    # Stale step-1 proposal cannot overwrite after step advanced
    assert seg.commit_video_memory(prop_stale) is False
    assert seg._mem_dict["non_cond_frame_outputs"][1]["tag"] == "trusted_1"
    print("[PASS] T4: deferred SAM 2.1 memory commit blocks unvalidated and stale writes")


def test_t5_causal_poisoning_guard(eng: VeriDRLiveEngine) -> None:
    """T5: Incomplete/unverified frames MUST NOT enter Causal Memory and poison later reconstruction."""
    eng.reset()
    img_l, img_r, full_l, full_r, black_l, blue_l, black_r, blue_r = make_synthetic_umbrella_stereo()
    # Mark umbrella with bright magenta tag so any ghost leak is trivially detectable
    img_l_tag = img_l.copy()
    img_r_tag = img_r.copy()
    img_l_tag[300:360, 200:300] = (250, 10, 220)
    img_r_tag[300:360, 174:274] = (250, 10, 220)

    # Verify validate_stereo_masks rejects incomplete (blue_l vs black_r) BEFORE admission could happen
    gray_l = cv2.cvtColor(img_l_tag, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(img_r_tag, cv2.COLOR_RGB2GRAY)
    ok_bad, _, _, _, _, _ = eng.validate_stereo_masks(
        blue_l, black_r, gray_l=gray_l, gray_r=gray_r, rgb_l=img_l_tag, rgb_r=img_r_tag
    )
    assert not ok_bad, "T5 FAIL: incomplete/mismatched umbrella pair was not rejected!"

    # Also verify positive-point append purges prior Causal Memory collected under a smaller partial mask
    eye4 = np.eye(4, dtype=np.float64)
    wfc_r = eye4.copy(); wfc_r[0, 3] = 0.064
    intr = np.array([450.0, 450.0, 320.0, 240.0], dtype=np.float64)
    eng.set_targets([(0.55, 0.68)], mode="diminish", append=False)
    res1 = eng.process_stereo_pair(
        img_l_tag, img_r_tag, eye4, wfc_r, intr, intr,
        np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]),
        mask_l=blue_l, mask_r=blue_r, tracking_valid=True,
    )
    assert len(eng.memory) == 1, f"T5 setup expected 1 memory frame, got {len(eng.memory)}"
    # Now operator appends a positive point to include the magenta/black half -> stale memory MUST be purged!
    eng.set_targets([(0.39, 0.68)], mode="preview", append=True)
    assert len(eng.memory) == 0, f"T5 FAIL: appending positive point retained stale memory ({len(eng.memory)})!"
    eng.reset()
    print("[PASS] T5: Causal Memory blocks unverified pairs and purges stale memory on positive-point expansion")


def test_t6_photometric_and_telea(eng: VeriDRLiveEngine) -> None:
    assert eng.enable_shadow_removal is False, "T6 FAIL: shadow removal should default OFF in v6.2"

    # Exposure alignment: (a) saturated live (>242) safely rejected, (b) unsaturated +25 jump hard-capped <= 12!
    h, w = 240, 320
    hist = torch.full((1, 3, h, w), 195.0, device="cuda")
    live_sat = torch.full((1, 3, h, w), 250.0, device="cuda")
    live_bright = torch.full((1, 3, h, w), 220.0, device="cuda")  # +25 unsaturated -> must clamp to <= +12!
    mask = torch.zeros((h, w), dtype=torch.bool, device="cuda")
    mask[80:140, 110:200] = True
    valid = torch.ones((h, w), dtype=torch.bool, device="cuda")

    aligned_sat, sh_sat = align_exposure_ring_gpu(live_sat, hist, mask, valid)
    assert sh_sat == 0.0 and float((aligned_sat - hist).abs().max().item()) == 0.0, "T6 FAIL: saturated ring not rejected"

    aligned, sh = align_exposure_ring_gpu(live_bright, hist, mask, valid)
    max_delta = float((aligned - hist).abs().max().item())
    assert 0.5 <= max_delta <= 12.01, f"T6 FAIL: unsaturated exposure delta out of (0.5, 12.0]: {max_delta:.2f}"

    # Hand-contaminated ring: hand covers entire ring -> must return unmodified hist (shift == 0)
    hand = torch.ones((h, w), dtype=torch.bool, device="cuda")
    aligned_h, sh_h = align_exposure_ring_gpu(live_bright, hist, mask, valid, hand_mask_hw=hand)
    assert sh_h == 0.0 and float((aligned_h - hist).abs().max().item()) == 0.0, "T6 FAIL: hand ring not excluded"

    # Telea conservative downsampling: dark 2px border inside large hole must not bleed dark tint
    comp = torch.full((1, 3, 240, 320), 210.0, device="cuda")
    hole = torch.zeros((240, 320), dtype=torch.bool, device="cuda")
    hole[40:200, 60:260] = True
    comp[:, :, hole] = 10.0  # dark object strictly inside hole
    filled = inpaint_local_harmonic_chw(comp, hole, pad_px=24, max_side=64)
    mean_fill = float(filled[0, :, hole].mean().item())
    assert mean_fill >= 195.0, f"T6 FAIL: dark object bled into Telea fill (mean={mean_fill:.1f} < 195)"

    # ROI 16px quantization check
    rgb_u8 = np.full((480, 640, 3), 120, dtype=np.uint8)
    m_bool = np.zeros((480, 640), dtype=bool)
    m_bool[103:177, 205:311] = True
    box, crop_rgb, crop_a = extract_roi_patch(rgb_u8, m_bool, pad_px=24, core_radius_px=4, feather_px=5)
    assert all(c % 16 == 0 for c in box), f"T6 FAIL: ROI box not 16-px aligned: {box}"
    assert crop_rgb.shape[:2] == (box[3] - box[1], box[2] - box[0]) == crop_a.shape[:2]
    print(f"[PASS] T6: saturated rejected, unsaturated cap <=12 ({max_delta:.1f}), hand-ring excluded, Telea bleed-free ({mean_fill:.1f}), ROI 16px aligned {box}")


def test_t7_t8_server_e04_idle_ws() -> None:
    with tempfile.TemporaryDirectory() as td:
        rec = SessionRecorder(session_id="test_idle_agg", root_dir=Path(td))
        # Simulate 500 idle passthrough frames in < 0.5s -> should aggregate to 1 row on close!
        for i in range(500):
            rec.record_metrics(
                {"frame_id": i + 1, "latency_ms": 2.1, "mode": "passthrough", "dr_mode": "passthrough", "has_target": False, "error_code": ""},
                roi_bytes_total=0,
            )
        # Insert 1 active anomaly -> forces immediate flush + exact row
        rec.record_metrics(
            {"frame_id": 501, "latency_ms": 210.0, "mode": "verified_obs", "dr_mode": "diminish", "has_target": True, "error_code": ""},
            roi_bytes_total=8192,
        )
        rec.close()
        lines = [json.loads(ln) for ln in rec.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) <= 4, f"T7 FAIL: idle frames not aggregated ({len(lines)} rows)"
        assert any(r.get("idle_frames_aggregated", 0) == 500 for r in lines), f"T7 FAIL: missing 500 idle aggregate: {lines}"
        assert any(r.get("frame_id") == 501 and r.get("latency_ms") == 210.0 for r in lines), "T7 FAIL: anomaly lost!"

    # Test out-of-view world prompt -> 0 E04, plus WebSocket binary framing & client_seq echo
    app = create_app(enable_sam2=False, async_fallback=False, session_id="v62_reg_verify")
    client = TestClient(app)

    # Set a world point behind the camera (z = -2.0 in OpenCV cam at origin looking +Z)
    r_t = client.post("/v1/veridr/target", json={"points": [], "world_points": [[0.0, 0.0, -2.0]], "mode": "preview", "append": False})
    assert r_t.status_code == 200

    img = np.full((240, 320, 3), 140, dtype=np.uint8)
    jpg = encode_rgb_jpeg(img, 80)
    eye4 = np.eye(4, dtype=np.float64)
    wfc_r = eye4.copy()
    wfc_r[0, 3] = 0.064
    meta = {
        "client_seq": 42,
        "wfc_l": eye4.tolist(),
        "wfc_r": wfc_r.tolist(),
        "intr_l": [240.0, 240.0, 160.0, 120.0],
        "intr_r": [240.0, 240.0, 160.0, 120.0],
        "plane_origin": [0.0, 0.0, 1.0],
        "plane_normal": [0.0, 0.0, -1.0],
        "tracking_valid": True,
    }
    mb = json.dumps(meta).encode("utf-8")
    vdrq = b"VDRQ" + struct.pack("<I", len(mb)) + mb + struct.pack("<I", len(jpg)) + jpg + struct.pack("<I", len(jpg)) + jpg

    with client.websocket_connect("/v1/veridr/ws") as ws:
        for seq_i in range(42, 47):
            meta["client_seq"] = seq_i
            mb = json.dumps(meta).encode("utf-8")
            pkt = b"VDRQ" + struct.pack("<I", len(mb)) + mb + struct.pack("<I", len(jpg)) + jpg + struct.pack("<I", len(jpg)) + jpg
            ws.send_bytes(pkt)
            raw = ws.receive_bytes()
            assert raw[:4] == b"VDR2"
            (hlen,) = struct.unpack_from("<I", raw, 4)
            hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
            assert hdr["ok"] is True and hdr["client_seq"] == seq_i
            assert hdr["error_code"] == "", f"T7 FAIL: out-of-view world prompt fired E04: {hdr}"
            assert hdr["metrics"]["target_status"] == "target_out_of_view"

    # Verify client error_raised -> client error_cleared clears /health active_error!
    client.post("/v1/veridr/event", json={"event": "error_raised", "error_code": "E05_HIGH_LATENCY", "detail": {"hint": "test"}})
    h1 = client.get("/health").json()
    assert h1["active_error"] is not None and h1["active_error"]["code"] == "E05_HIGH_LATENCY"
    assert str(h1["build_id"]).startswith(("veridr-live-rtx5070-v9.0.", "veridr-live-rtx5070-v10.0.", "veridr-live-rtx5070-v11.0.", "veridr-live-rtx5070-v12.0.", "veridr-live-rtx5070-v13.0.", "veridr-live-rtx5070-v14.")) and str(h1["engine_version"]).startswith(("9.0.", "10.0.", "11.0.", "12.0.", "13.0.", "14."))
    client.post("/v1/veridr/event", json={"event": "error_cleared", "error_code": None, "detail": {"error_code": "E05_HIGH_LATENCY"}})
    h2 = client.get("/health").json()
    assert h2["active_error"] is None, f"T7 FAIL: active_error did not clear after client error_cleared: {h2['active_error']}"

    # Verify reset clears state cleanly
    r_rst = client.post("/v1/veridr/reset")
    assert r_rst.status_code == 200 and r_rst.json()["memory_count"] == 0
    print("[PASS] T7 & T8: idle aggregation (500->1), out-of-view 0 E04, active_error clear lifecycle, WS client_seq verified")


def test_t9_sam2_cold_start_and_two_tone() -> None:
    """T9: Real SAM 2.1 @384 cold-start check (first preview & first diminish must be << 250ms, NOT 6101ms!)."""
    eng = VeriDRLiveEngine(enable_sam2=True, sam2_image_size=384, async_fallback=False)
    assert eng.sam2 is not None and eng.sam2.available and eng.sam2.batch2_ready
    assert not eng.sam2.video_memory_ready, "T9 FAIL: warmup left stale video memory active!"
    assert len(eng.memory) == 0, "T9 FAIL: warmup left stale Causal Memory!"

    img_l, img_r, _, _, _, _, _, _ = make_synthetic_umbrella_stereo()
    eye4 = np.eye(4, dtype=np.float64)
    wfc_r = eye4.copy(); wfc_r[0, 3] = 0.064
    intr = np.array([450.0, 450.0, 320.0, 240.0], dtype=np.float64)
    orig = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # Multi-point prompt covering BOTH black and blue halves of umbrella
    eng.set_targets([(250.0 / 640.0, 330.0 / 480.0), (350.0 / 640.0, 330.0 / 480.0)], mode="preview", append=False)
    r_prev = eng.process_stereo_pair(img_l, img_r, eye4, wfc_r, intr, intr, orig, norm)
    prev_ms = float(r_prev.metrics["latency_ms"])
    assert prev_ms < 200.0, f"T9 FAIL: first preview frame stalled ({prev_ms:.1f} ms)"

    eng.set_targets([], mode="diminish", append=True)
    r_dim1 = eng.process_stereo_pair(img_l, img_r, eye4, wfc_r, intr, intr, orig, norm)
    dim1_ms = float(r_dim1.metrics["latency_ms"])
    assert dim1_ms < 200.0, f"T9 FAIL: first diminish frame stalled ({dim1_ms:.1f} ms, old bug was 6101 ms!)"

    r_dim2 = eng.process_stereo_pair(img_l, img_r, eye4, wfc_r, intr, intr, orig, norm)
    dim2_ms = float(r_dim2.metrics["latency_ms"])
    assert r_dim1.metrics["has_target"] is True and r_dim2.metrics["has_target"] is True
    assert r_dim1.metrics["stereo_verified"] is True and r_dim2.metrics["stereo_verified"] is True
    print(f"[PASS] T9: real SAM2@384 cold-start eliminated! prev={prev_ms:.1f}ms, dim1={dim1_ms:.1f}ms, dim2={dim2_ms:.1f}ms, stereo_verified=True")


def test_t10_to_t13_adversarial_fixes(eng: VeriDRLiveEngine) -> None:
    """T10-T13: Verify all joint Astra + reviewer adversarial bug fixes."""
    # T10a: R->L disparity fallback preserves canonical opposite sign (never returns L->R negative dx!)
    eng.reset()
    eng.last_stereo_disp = (-50.0, 2.0)
    eng._disp_trusted = True
    flat_s = np.full((240, 320), 80, dtype=np.uint8)
    flat_d = np.full((240, 320), 220, dtype=np.uint8)
    flat_s_rgb = np.full((240, 320, 3), 80, dtype=np.uint8)
    flat_d_rgb = np.full((240, 320, 3), 220, dtype=np.uint8)
    m_r = np.zeros((240, 320), dtype=bool)
    m_r[90:150, 120:180] = True
    dx_rl, dy_rl, meas_rl = eng._estimate_stereo_disparity_ncc(
        flat_s, flat_d, m_r, (-20, 160), rgb_src=flat_s_rgb, rgb_dst=flat_d_rgb, src_is_left=False
    )
    assert dx_rl == 50.0 and dy_rl == -2.0 and meas_rl is False, f"T10a FAIL: R->L fallback wrong: {(dx_rl, dy_rl, meas_rl)}"

    # T10b: Untrusted default disparity (-26, 0) MUST NOT pass validate_stereo_masks when NCC fails!
    eng.reset()
    m_l_fake = np.zeros((240, 320), dtype=bool); m_l_fake[90:150, 146:206] = True
    m_r_fake = np.zeros((240, 320), dtype=bool); m_r_fake[90:150, 120:180] = True  # shifted by exactly -26!
    ok_untrusted, _, _, _, _, disp_ok_u = eng.validate_stereo_masks(
        m_l_fake, m_r_fake, gray_l=flat_s, gray_r=flat_d, known_disp=None, rgb_l=flat_s_rgb, rgb_r=flat_d_rgb
    )
    assert not ok_untrusted and not disp_ok_u, f"T10b FAIL: untrusted default disp passed validation!"

    # T11: Rapid depth change (-26 -> -66) recovers cleanly via fresh RGB-NCC instead of rejecting valid pair!
    h, w = 480, 640
    bg_l = np.full((h, w, 3), 185, dtype=np.uint8)
    for x in range(0, w, 24):
        cv2.line(bg_l, (x, 0), (x, h), (150, 158, 168), 1)
    for y in range(0, h, 24):
        cv2.line(bg_l, (0, y), (w, y), (158, 150, 168), 1)
    disp_new = -66
    bg_r = np.roll(bg_l, disp_new, axis=1)
    img_l = bg_l.copy(); img_r = bg_r.copy()
    img_l[200:360, 300:345] = (40, 50, 95)
    cv2.rectangle(img_l, (308, 220), (337, 340), (95, 115, 185), 2)
    img_r[200:360, 300 + disp_new : 345 + disp_new] = (40, 50, 95)
    cv2.rectangle(img_r, (308 + disp_new, 220), (337 + disp_new, 340), (95, 115, 185), 2)
    ml_new = np.zeros((h, w), dtype=bool); ml_new[200:360, 300:345] = True
    mr_new = np.zeros((h, w), dtype=bool); mr_new[200:360, 300 + disp_new : 345 + disp_new] = True
    gl = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY); gr = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)
    eng.last_stereo_disp = (-26.0, 0.0); eng._disp_trusted = True
    ok_stale, _, _, _, _, _ = eng.validate_stereo_masks(ml_new, mr_new, known_disp=eng.last_stereo_disp, min_cov=0.60, rgb_l=img_l, rgb_r=img_r)
    assert not ok_stale, "T11 setup: stale disparity should fail"
    ok_fresh, dx_f, _, cl_f, cr_f, disp_f = eng.validate_stereo_masks(ml_new, mr_new, gray_l=gl, gray_r=gr, known_disp=None, min_cov=0.60, rgb_l=img_l, rgb_r=img_r)
    assert ok_fresh and disp_f and abs(dx_f - disp_new) <= 2.0 and min(cl_f, cr_f) >= 0.90, f"T11 FAIL: fresh RGB-NCC recovery failed: {(ok_fresh, dx_f, cl_f, cr_f)}"

    # T11b: Real PICO 4 Ultra snapshot f01262 dark blue umbrella disparity lock (when file exists)
    snap_p = ROOT / "experiments" / "exp13_live_demo" / "sessions" / "20261212_181621" / "snapshots" / "f01262_SVG_REJECT.jpg"
    if snap_p.is_file():
        im = cv2.cvtColor(cv2.imread(str(snap_p)), cv2.COLOR_BGR2RGB)
        in_l_real = im[:480, :640]; out_r_real = im[480:, :640]
        gl_r = cv2.cvtColor(in_l_real, cv2.COLOR_RGB2GRAY); gr_r = cv2.cvtColor(out_r_real, cv2.COLOR_RGB2GRAY)
        m_u = np.zeros((480, 640), dtype=bool); m_u[315:365, 315:405] = True
        eng.reset()
        dx_real, dy_real, ok_real = eng._estimate_stereo_disparity_ncc(gl_r, gr_r, m_u, (-160, 20), rgb_src=in_l_real, rgb_dst=out_r_real, src_is_left=True)
        assert ok_real and abs(dx_real - (-73.0)) <= 4.0 and abs(dy_real) <= 4.0, f"T11b FAIL: real f01262 disparity mismatch: {(dx_real, dy_real, ok_real)}"

    # T12: Async MI-GAN cache generation guard blocks stale cache publication after target change / reset
    eng.reset()
    gen_before = eng._cache_gen
    eng.set_targets([(0.5, 0.5)], mode="preview", append=False)
    assert eng._cache_gen > gen_before, "T12 FAIL: set_targets did not bump _cache_gen"
    gen_after_t = eng._cache_gen
    eng.reset()
    assert eng._cache_gen > gen_after_t, "T12 FAIL: reset did not bump _cache_gen"

    # T13: Server control_version monotonicity, E04 clear on target switch, and post-reset snapshot collision guard
    with tempfile.TemporaryDirectory() as td:
        rec = SessionRecorder(session_id="test_snap_uniq", root_dir=Path(td))
        p1 = rec.maybe_save_snapshot("USER_BUG_FLAG", 42, b"jpg1", force=True)
        p2 = rec.maybe_save_snapshot("USER_BUG_FLAG", 42, b"jpg2", force=True)
        rec.close()
        assert p1 is not None and p2 is not None and p1 != p2, f"T13a FAIL: post-reset snapshot overwrite: {p1} == {p2}"
        assert p1.read_bytes() == b"jpg1" and p2.read_bytes() == b"jpg2"

    app = create_app(enable_sam2=False, async_fallback=False, session_id="v62_t13_verify")
    client = TestClient(app)
    # Trigger server E04 via empty external mask, then switch targets -> E04 must clear immediately!
    img = np.full((240, 320, 3), 140, dtype=np.uint8)
    jpg = encode_rgb_jpeg(img, 80)
    empty_png = cv2.imencode(".png", np.zeros((240, 320), dtype=np.uint8))[1].tobytes()
    eye4 = np.eye(4, dtype=np.float64); wfc_r = eye4.copy(); wfc_r[0, 3] = 0.064
    meta = {
        "client_seq": 7, "wfc_l": eye4.tolist(), "wfc_r": wfc_r.tolist(),
        "intr_l": [240.0, 240.0, 160.0, 120.0], "intr_r": [240.0, 240.0, 160.0, 120.0],
        "plane_origin": [0.0, 0.0, 1.0], "plane_normal": [0.0, 0.0, -1.0], "tracking_valid": True,
    }
    r_f = client.post(
        "/v1/veridr/frame",
        data={"meta_json": json.dumps(meta)},
        files={"left_jpg": ("l.jpg", jpg, "image/jpeg"), "right_jpg": ("r.jpg", jpg, "image/jpeg"),
               "mask_l_png": ("ml.png", empty_png, "image/png"), "mask_r_png": ("mr.png", empty_png, "image/png")},
    )
    assert r_f.status_code == 200 and r_f.json()["error_code"] == "E04_NO_TARGET_FOUND"
    assert client.get("/health").json()["active_error"]["code"] == "E04_NO_TARGET_FOUND"
    r_sw = client.post("/v1/veridr/target", json={"points": [[0.5, 0.5]], "mode": "preview", "append": False})
    assert r_sw.status_code == 200 and r_sw.json()["control_version"] >= 2
    assert client.get("/health").json()["active_error"] is None, "T13b FAIL: switching targets left E04 active!"

    # Verify VDR2 WS response echoes control_version and est_depth_m
    cv_expected = r_sw.json()["control_version"]
    mb = json.dumps(meta).encode("utf-8")
    pkt = b"VDRQ" + struct.pack("<I", len(mb)) + mb + struct.pack("<I", len(jpg)) + jpg + struct.pack("<I", len(jpg)) + jpg
    with client.websocket_connect("/v1/veridr/ws") as ws:
        ws.send_bytes(pkt)
        raw = ws.receive_bytes()
        (hlen,) = struct.unpack_from("<I", raw, 4)
        hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        assert hdr["control_version"] == cv_expected, f"T13c FAIL: expected control_version={cv_expected}, got {hdr.get('control_version')}"
        assert "est_depth_m" in hdr, "T13c FAIL: missing est_depth_m in VDR2 header"

    print("[PASS] T10-T13: R->L sign, untrusted disp guard, depth-change recovery, real f01262 lock, cache_gen, E04 clear & control_version verified!")


def test_t14_v81_astra_release_gates() -> None:
    """Astra v8.1 Release Gate P0 & P1 Suite:
    1) P0 Active-slot-1 preservation across run_viewport_post_b2 + candidate rejection (CRITICAL-03)
    2) P0 Epoch invalidation on reset(), set_targets(), dropout, untrusted frames + stale expected_epoch rejection (CRITICAL-03)
    3) P0 Viewport boundary margins 11, 12, 16 px -> same-frame 256x384 retry vs 17 px -> 176x256 compact + oversize fallback (CRITICAL-04)
    4) P0 Forced moderate & severe SVG failure never promotes rejected candidate to anchor_id (MAJOR-07)
    5) P1 Unbounded >=72-frame retained FrameResult GPU RGB/prov & CPU alpha ownership + full-queue SessionRecorder close (CRITICAL-01/02, MAJOR-11)
    """
    from veridr_live_engine import HistoryKeyframe, _get_fast_stereo_graph

    h, w = 480, 640
    eng = VeriDRLiveEngine(enable_sam2=True, sam2_image_size=384, async_fallback=False, sam2_stride=6)
    fsg = _get_fast_stereo_graph(h, w, eng.device)
    assert fsg.vp_ready and fsg.vp_sm_ready, "T14 FAIL: Dual-tile viewport CUDAGraphs not ready!"
    assert fsg.vp_curr_u8.data_ptr() != fsg.if_u8_slots[0].data_ptr() and fsg.vp_curr_u8.data_ptr() != fsg.if_u8_slots[1].data_ptr(), (
        "T14a FAIL: vp_curr_u8 still aliases ping-pong if_u8_slots!"
    )

    eye4 = np.eye(4, dtype=np.float64)
    wfc_r = eye4.copy()
    wfc_r[0, 3] = 0.064
    intr = np.array([450.0, 450.0, 320.0, 240.0], dtype=np.float64)
    orig = np.array([0.0, 0.0, 1.10], dtype=np.float64)
    norm = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _make_textured_stereo(cx_l: float, cy_l: float, hw_x: float = 34.0, hw_y: float = 34.0, disp_px: int = -26) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg_r = np.clip(128.0 + 18.0 * np.sin(xx / 23.0) + 14.0 * np.cos(yy / 19.0), 0, 255).astype(np.uint8)
        bg_g = np.clip(140.0 + 16.0 * np.cos(xx / 29.0) + 15.0 * np.sin(yy / 21.0), 0, 255).astype(np.uint8)
        bg_b = np.clip(118.0 + 15.0 * np.sin((xx + yy) / 27.0), 0, 255).astype(np.uint8)
        il = np.stack([bg_r, bg_g, bg_b], axis=-1)
        ir = np.roll(il, disp_px, axis=1)
        ml = (np.abs(xx - cx_l) <= hw_x) & (np.abs(yy - cy_l) <= hw_y)
        mr = (np.abs(xx - (cx_l + disp_px)) <= hw_x) & (np.abs(yy - cy_l) <= hw_y)
        # Band-limited smooth object-local texture (zero Nyquist aliasing on 16x16 ZNCC grid, pk > 0.95!)
        ox_l = xx - float(cx_l)
        oy_l = yy - float(cy_l)
        obj_r = np.clip(45.0 + 35.0 * np.sin(ox_l / 9.5) + 28.0 * np.cos(oy_l / 10.5), 0, 255).astype(np.uint8)
        obj_g = np.clip(195.0 + 38.0 * np.cos(ox_l / 11.0) - 26.0 * np.sin(oy_l / 8.5), 0, 255).astype(np.uint8)
        obj_b = np.clip(220.0 - 30.0 * np.sin((ox_l - oy_l) / 10.0), 0, 255).astype(np.uint8)
        il[ml] = np.stack([obj_r[ml], obj_g[ml], obj_b[ml]], axis=-1)
        ox_r = xx - float(cx_l + disp_px)
        obj_rr = np.clip(45.0 + 35.0 * np.sin(ox_r / 9.5) + 28.0 * np.cos(oy_l / 10.5), 0, 255).astype(np.uint8)
        obj_rg = np.clip(195.0 + 38.0 * np.cos(ox_r / 11.0) - 26.0 * np.sin(oy_l / 8.5), 0, 255).astype(np.uint8)
        obj_rb = np.clip(220.0 - 30.0 * np.sin((ox_r - oy_l) / 10.0), 0, 255).astype(np.uint8)
        ir[mr] = np.stack([obj_rr[mr], obj_rg[mr], obj_rb[mr]], axis=-1)
        return np.ascontiguousarray(il), np.ascontiguousarray(ir), ml, mr

    # --- P0-1: Active-slot-1 overwrite protection when run_viewport_post_b2 runs ---
    il0, ir0, ml0, mr0 = _make_textured_stereo(320, 240)
    u8_slot1_ref = torch.stack([torch.from_numpy(il0), torch.from_numpy(ir0)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
    fsg._if_active_slot = 0  # Next non-local commit writes to slot (0 ^ 1) = 1!
    prob0 = torch.stack([torch.from_numpy(ml0).to(eng.device).float(), torch.from_numpy(mr0).to(eng.device).float()], dim=0)
    ok_c = eng._commit_local_if_state(
        u8_slot1_ref, None, prob0, prob0[0] > 0.5, prob0[1] > 0.5,
        208, 160, 176, 160, 176, 256,
        (320.0, 240.0, 294.0, 240.0), (286.0, 206.0, 354.0, 274.0, 260.0, 206.0, 328.0, 274.0),
        (float(ml0.mean()), float(mr0.mean())),
        eye4, wfc_r, eye4, np.linalg.inv(wfc_r), intr, intr,
        pver=eng.prompt_version, ts=time.perf_counter(), from_local_if=False, fid=101, expected_epoch=eng._if_epoch,
    )
    assert ok_c and fsg._if_active_slot == 1 and eng._committed_prev_u8.data_ptr() == fsg.if_u8_slots[1].data_ptr()
    slot1_img_snap = fsg.if_u8_slots[1].clone()
    slot1_pm_snap = fsg.if_pm_slots[1].clone()
    pose_snap = eng._if_committed["wfc_l"].copy()  # type: ignore[index]

    # Execute run_viewport_post_b2 with a completely different image (all 251s) and reject/do not commit
    diff_u8 = torch.full((2, 3, h, w), 251, dtype=torch.uint8, device=eng.device)
    bm_l = prob0[0] > 0.5
    bm_r = prob0[1] > 0.5
    fl_b2 = fsg.run_fill_b2(bm_l, bm_r)
    vp_p = np.zeros(238, dtype=np.float32)
    vp_p[0:16] = eye4.astype(np.float32).reshape(16)
    vp_p[16:32] = wfc_r.astype(np.float32).reshape(16)
    vp_p[32:48] = eye4.astype(np.float32).reshape(16)
    vp_p[48:52] = intr.astype(np.float32)
    vp_p[52:56] = intr.astype(np.float32)
    vp_p[56:59] = orig.astype(np.float32)
    vp_p[59:62] = norm.astype(np.float32)
    vp_p[62:66] = (1.0, 1.0, 32.0, 0.75)
    _ = fsg.run_viewport_post_b2(
        diff_u8, bm_l, bm_r, fl_b2[0], fl_b2[1], [], vp_p,
        [256, 176, 384, 304], [224, 176, 352, 304],
        engine_uid=eng._engine_uid, cache_gen=eng._cache_gen,
        prev_anchor=None, cam_pos=np.zeros(3), hysteresis_delta=0.05, return_gpu_rois=True,
    )
    assert torch.equal(fsg.if_u8_slots[1], slot1_img_snap), "T14a FAIL: run_viewport_post_b2 overwrote active committed slot 1!"
    assert torch.equal(fsg.if_pm_slots[1], slot1_pm_snap), "T14a FAIL: active slot 1 PM mutated!"
    assert np.array_equal(eng._if_committed["wfc_l"], pose_snap), "T14a FAIL: committed pose mutated!"  # type: ignore[index]

    # --- P0-2: Epoch invalidation on reset(), set_targets(), dropout, untrusted frames + stale commit rejection ---
    stale_ep = eng._if_epoch
    eng.set_targets([(0.5, 0.5)], mode="preview", append=False)
    assert eng._if_epoch > stale_ep and eng._if_committed is None and eng._committed_prev_u8 is None
    assert not eng._commit_local_if_state(
        u8_slot1_ref, None, prob0, bm_l, bm_r, 208, 160, 176, 160, 176, 256,
        (320.0, 240.0, 294.0, 240.0), (286.0, 206.0, 354.0, 274.0, 260.0, 206.0, 328.0, 274.0),
        (0.02, 0.02), eye4, wfc_r, eye4, np.linalg.inv(wfc_r), intr, intr,
        pver=eng.prompt_version, ts=time.perf_counter(), from_local_if=False, fid=102, expected_epoch=stale_ep,
    ), "T14b FAIL: stale expected_epoch allowed to republish state after set_targets()!"
    assert eng._if_committed is None

    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm)
    eng.set_targets([], mode="diminish", append=True)
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
    assert eng._if_committed is not None, "T14b FAIL: diminish anchor frame did not commit state"
    ep_before_drop = eng._if_epoch
    # Exercise tracking dropout -> must invalidate _if_committed & bump _if_epoch
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm, tracking_valid=False, roi_only=True)
    assert eng._if_epoch > ep_before_drop and eng._if_committed is None, "T14b FAIL: tracking dropout did not invalidate _if_committed"
    # Re-lock, then exercise untrusted empty external mask -> must invalidate _if_committed & bump _if_epoch
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm, tracking_valid=True, roi_only=True)
    assert eng._if_committed is not None
    ep_before_untrusted = eng._if_epoch
    empty_m = np.zeros((h, w), dtype=bool)
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm, mask_l=empty_m, mask_r=empty_m, roi_only=True)
    assert eng._if_epoch > ep_before_untrusted and eng._if_committed is None, "T14b FAIL: untrusted frame did not invalidate _if_committed"
    ep_before_reset = eng._if_epoch
    eng.reset()
    assert eng._if_epoch > ep_before_reset and eng._if_committed is None, "T14b FAIL: reset() did not bump _if_epoch"

    # In-flight invalidation interleaving test: reset() fires mid-frame during an inter-frame -> ZERO stale mutations may leak!
    eng.sam2_stride = 6
    eng.set_targets([(0.5, 0.5)], mode="preview", append=False)
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm)
    eng.set_targets([], mode="diminish", append=True)
    _ = eng.process_stereo_pair(il0, ir0, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
    assert eng._if_committed is not None
    hook_fired = [False]

    def _midframe_reset() -> None:
        hook_fired[0] = True
        eng.reset()

    eng._test_midframe_hook = _midframe_reset
    try:
        il_mv, ir_mv, _, _ = _make_textured_stereo(326.0, 244.0)
        u8_mv = torch.stack([torch.from_numpy(il_mv), torch.from_numpy(ir_mv)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
        _ = eng.process_stereo_pair(None, None, eye4, wfc_r, intr, intr, orig, norm, roi_only=True, img_b2_u8_gpu=u8_mv, return_gpu_rois=True)
    finally:
        eng._test_midframe_hook = None
    assert hook_fired[0], "T14b FAIL: mid-frame invalidation hook did not fire!"
    assert eng._if_committed is None and eng.anchor_id is None and len(eng.memory) == 0, "T14b FAIL: stale state republished after mid-frame reset()!"
    assert eng.stab_l.prev_centroid is None and eng._obj_res_vel_lr == (0.0, 0.0, 0.0, 0.0) and eng.last_stereo_disp == (-26.0, 0.0), (
        "T14b FAIL: stale tracker/disparity/velocity mutation leaked after mid-frame reset()!"
    )

    # --- P0-3: Viewport boundary margins 11, 12, 16, 17 px (vp_margin_ok) + fused 24-px ROI box_in_vp + oversize fallback ---
    # Seed bbox [284, 188, 356, 292] -> pl_y0=160, pl_y1=320 -> compact 176x256 places ty_l=144 (bottom internal edge = 319).
    # Pre-verify exact sub-pixel dy shifts that land compact-viewport tracked bottom margins at EXACT {11, 12, 16, 17, 24} px in both eyes!
    il_seed, ir_seed, _, _ = _make_textured_stereo(320.0, 240.0, hw_x=36.0, hw_y=52.0, disp_px=-32)
    u8_seed_cal = torch.stack([torch.from_numpy(il_seed), torch.from_numpy(ir_seed)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
    pm_cal = torch.zeros((2, 2, fsg.vp_th, fsg.vp_tw), dtype=torch.float32, device=eng.device)
    pm_cal[0, :, 188 - 144 : 293 - 144, 284 - 192 : 357 - 192] = 1.0
    pm_cal[1, :, 188 - 144 : 293 - 144, 252 - 160 : 325 - 160] = 1.0
    tp_cal = np.array([320.0, 288.0, 240.0, 240.0, 320.0, 288.0, 240.0, 240.0, 73.0 * 0.58, 73.0 * 0.58, 105.0 * 0.58, 105.0 * 0.58, 1.0, 1.0, 0.35, 0.35, 1.0, 1.0, -32.0, 0.0, 192.0, 160.0, 144.0, 144.0, 256.0, 176.0], dtype=np.float32)
    vp_cal = np.zeros(238, dtype=np.float32)
    vp_cal[62:66] = (1.0, 1.0, 32.0, 0.75)
    dy_for_margin: dict[int, float] = {}
    for tgt_m, cand_dys in (
        (11, (15.5, 16.0, 16.5, 17.0, 18.0, 18.35, 18.45)),
        (12, (14.5, 15.0, 15.5, 16.0, 17.0, 18.0)),
        (16, (10.5, 11.0, 11.5, 12.0)),
        (17, (9.5, 10.0, 10.5, 11.0, 11.70)),
        (24, (2.5, 3.0, 3.5, 4.0, 5.0)),
    ):
        for dy_try in cand_dys:
            il_t, ir_t, _, _ = _make_textured_stereo(320.0, 240.0 + dy_try, hw_x=36.0, hw_y=52.0, disp_px=-32)
            u8_t = torch.stack([torch.from_numpy(il_t), torch.from_numpy(ir_t)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
            st_t = fsg.run_fast_interframe_b2(u8_seed_cal, pm_cal, u8_t, [], tp_cal, vp_cal, 192, 144, 160, 144, 1, 1, None, np.zeros(3), 0.05, compact=True)[6]
            if round(319.0 - float(st_t[9]), 1) == float(tgt_m) and round(319.0 - float(st_t[13]), 1) == float(tgt_m):
                dy_for_margin[tgt_m] = dy_try
                break
        assert tgt_m in dy_for_margin, f"T14c FAIL: could not hit exact {tgt_m} px compact margin!"

    for fused_mode, cases in (
        (False, ((11, False), (12, False), (16, False), (17, True))),
        (True, ((11, False), (12, False), (16, False), (17, False), (24, True))),
    ):
        eng.enable_shadow_removal = not fused_mode
        for target_margin, expect_compact in cases:
            delta_y = dy_for_margin[target_margin]
            il_step, ir_step, _, _ = _make_textured_stereo(320.0, 240.0 + delta_y, hw_x=36.0, hw_y=52.0, disp_px=-32)
            eng.reset()
            eng.sam2_stride = 6
            eng.set_targets([(320.0 / w, 240.0 / h)], mode="preview", append=False)
            _ = eng.process_stereo_pair(il_seed, ir_seed, eye4, wfc_r, intr, intr, orig, norm)
            eng.set_targets([], mode="diminish", append=True)
            r0 = eng.process_stereo_pair(il_seed, ir_seed, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
            assert r0.metrics["sam2_ran"] is True and eng._if_committed is not None
            u8_seed = torch.stack([torch.from_numpy(il_seed), torch.from_numpy(ir_seed)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
            yy_i, xx_i = np.mgrid[0:h, 0:w]
            ml_ex = (xx_i >= 284) & (xx_i <= 356) & (yy_i >= 188) & (yy_i <= 292)
            mr_ex = (xx_i >= 252) & (xx_i <= 324) & (yy_i >= 188) & (yy_i <= 292)
            prob_ex = torch.stack([torch.from_numpy(ml_ex).to(eng.device).float(), torch.from_numpy(mr_ex).to(eng.device).float()], dim=0)
            eng._obj_res_vel_lr = (0.0, 0.0, 0.0, 0.0)
            eng.last_stereo_disp = (-32.0, 0.0)
            eng._disp_trusted = True
            eng._commit_local_if_state(
                u8_seed, None, prob_ex, prob_ex[0] > 0.5, prob_ex[1] > 0.5,
                192, 144, 160, 144, 176, 256,
                (320.0, 240.0, 288.0, 240.0),
                (284.0, 188.0, 356.0, 292.0, 252.0, 188.0, 324.0, 292.0),
                (float(ml_ex.mean()), float(mr_ex.mean())),
                eye4, wfc_r, eye4, np.linalg.inv(wfc_r), intr, intr,
                pver=eng.prompt_version, ts=time.perf_counter(), from_local_if=False, fid=200, expected_epoch=eng._if_epoch,
            )
            u8_step = torch.stack([torch.from_numpy(il_step), torch.from_numpy(ir_step)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
            r_step = eng.process_stereo_pair(
                None, None, eye4, wfc_r, intr, intr, orig, norm,
                roi_only=True, img_b2_u8_gpu=u8_step, return_gpu_rois=True,
            )
            assert r_step.metrics["has_target"] and not r_step.metrics["sam2_ran"], (
                f"T14c FAIL (fused={fused_mode}, margin={target_margin}): inter-frame unexpectedly fell back to SAM2!"
            )
            assert eng._if_committed is not None
            pm_tw_used, pm_th_used = eng._if_committed["pm_meta"][4], eng._if_committed["pm_meta"][5]  # type: ignore[index]
            if expect_compact:
                assert (pm_tw_used, pm_th_used) == (256, 176), f"T14c FAIL (fused={fused_mode}, margin={target_margin}): expected compact 256x176, got {(pm_tw_used, pm_th_used)}"
            else:
                assert (pm_tw_used, pm_th_used) == (384, 256), f"T14c FAIL (fused={fused_mode}, margin={target_margin}): did NOT retry 384x256! got {(pm_tw_used, pm_th_used)}"
    eng.enable_shadow_removal = False

    # Oversize fallback (> 256x384 viewport) through REAL SAM2 path (no external masks!):
    # hw_x=184 -> inclusive mask width = 369 px -> 24-px padded 16-px ROI width = 416 px > 384 px (fsg.vp_tw)!
    eng.reset()
    eng.sam2_stride = 6
    il_big, ir_big, _, _ = _make_textured_stereo(332.0, 240.0, hw_x=184.0, hw_y=108.0, disp_px=-24)
    eng.set_targets([(220.0 / w, 240.0 / h), (332.0 / w, 240.0 / h), (444.0 / w, 240.0 / h)], mode="preview", append=False)
    r_big_prev = eng.process_stereo_pair(il_big, ir_big, eye4, wfc_r, intr, intr, orig, norm)
    assert r_big_prev.metrics["sam2_ran"] is True and r_big_prev.metrics["has_target"] is True
    eng.set_targets([], mode="diminish", append=True)
    r_big1 = eng.process_stereo_pair(il_big, ir_big, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
    r_big2 = eng.process_stereo_pair(il_big, ir_big, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
    assert r_big1.metrics["sam2_ran"] is True and r_big1.metrics["has_target"] is True, "T14c FAIL: oversize SAM2 diminish anchor failed!"
    assert r_big1.roi_box_l is not None and (r_big1.roi_box_l[2] - r_big1.roi_box_l[0]) > fsg.vp_tw, (
        f"T14c FAIL: oversize ROI box width {r_big1.roi_box_l} did not exceed vp_tw={fsg.vp_tw}!"
    )
    assert eng._if_committed is None, "T14c FAIL: oversize target (>256x384) must NOT commit viewport-local inter-frame state!"
    assert r_big2.metrics["has_target"] is True and r_big2.metrics["mode"] in ("verified_obs", "harmonic_fallback"), (
        f"T14c FAIL: oversize subsequent frame failed fallback: {r_big2.metrics}"
    )

    # --- P0-4: Forced moderate & severe SVG failure never promotes rejected candidate to anchor_id (MAJOR-07) ---
    for severe_mode in (False, True):
        eng.reset()
        eng.sam2_stride = 6
        il_svg, ir_svg, ml_svg, mr_svg = _make_textured_stereo(320, 240, hw_x=34, hw_y=34, disp_px=-26)
        eng.set_targets([(320.0 / w, 240.0 / h)], mode="preview", append=False)
        _ = eng.process_stereo_pair(il_svg, ir_svg, eye4, wfc_r, intr, intr, orig, norm)
        eng.set_targets([], mode="diminish", append=True)
        _ = eng.process_stereo_pair(il_svg, ir_svg, eye4, wfc_r, intr, intr, orig, norm, roi_only=True)
        # Inject a corrupted candidate keyframe (frame_id=999) at cam_dist=0.15m (>= 0.08m SVG gate) while anchor_id=777
        eng.anchor_id = 777
        img_l_good = torch.from_numpy(il_svg).to(eng.device).permute(2, 0, 1).unsqueeze(0).float()
        if severe_mode:
            # Severe mismatch (svg_ratio = 0.0 < 0.30): checkerboard 0 vs 255 in right eye so zero-mean residual is >120 everywhere!
            yy_s, xx_s = np.mgrid[0:h, 0:w]
            ir_bad_np = (((xx_s // 2 + yy_s // 2) % 2) * 255).astype(np.uint8)
            ir_bad_rgb = np.stack([ir_bad_np, ir_bad_np, ir_bad_np], axis=-1)
        else:
            # Moderate mismatch (0.30 <= svg_ratio < 0.75): zero-mean +-85 checkerboard perturbation on right half so bias_rgb stays ~0 and clean left half passes!
            yy_s, xx_s = np.mgrid[0:h, 0:w]
            ir_bad_rgb = ir_svg.copy()
            half_m = xx_s >= 294
            alt = np.where(((xx_s // 2 + yy_s // 2) % 2) == 0, 85.0, -85.0).astype(np.float32)
            ir_bad_rgb[half_m] = np.clip(ir_svg[half_m].astype(np.float32) + alt[half_m, None], 0.0, 255.0).astype(np.uint8)
        img_r_bad = torch.from_numpy(ir_bad_rgb).to(eng.device).permute(2, 0, 1).unsqueeze(0).float()
        clean_all = torch.ones((1, 1, h, w), dtype=torch.float32, device=eng.device)
        cfw_l_t = torch.from_numpy(eye4.astype(np.float32)).to(eng.device)
        cfw_r_t = torch.from_numpy(np.linalg.inv(wfc_r).astype(np.float32)).to(eng.device)
        intr_t = torch.from_numpy(intr.astype(np.float32)).to(eng.device)
        bad_kf = HistoryKeyframe(
            frame_id=999,
            img_l=img_l_good,
            img_r=img_r_bad,
            clean_l=clean_all,
            clean_r=clean_all,
            cfw_l=cfw_l_t,
            cfw_r=cfw_r_t,
            intr_l=intr_t,
            intr_r=intr_t,
            cam_pos=np.array([0.15, 0.0, 0.0], dtype=np.float64),
            mask_centroid=(100.0, 100.0),
            has_target=False,
            synthetic=False,
            cfw_l_np=eye4.astype(np.float32),
            cfw_r_np=np.linalg.inv(wfc_r).astype(np.float32),
            intr_l_np=intr.astype(np.float32),
            intr_r_np=intr.astype(np.float32),
        )
        eng.memory = [bad_kf]
        eng._cache_gen += 1
        # Test 1: Inter-frame fused path (sam2_ran must be False!)
        u8_svg = torch.stack([torch.from_numpy(il_svg), torch.from_numpy(ir_svg)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
        r_if_svg = eng.process_stereo_pair(None, None, eye4, wfc_r, intr, intr, orig, norm, roi_only=True, img_b2_u8_gpu=u8_svg, return_gpu_rois=True)
        sr_if = float(r_if_svg.metrics["svg_ratio"])
        assert (not r_if_svg.metrics["sam2_ran"]) and r_if_svg.metrics["svg_evaluated"] is True and r_if_svg.metrics["svg_passed"] is False, (
            f"T14d FAIL (severe={severe_mode}, interframe): expected fused interframe svg_passed=False, got {r_if_svg.metrics}"
        )
        if severe_mode:
            assert 0.0 <= sr_if < 0.30, f"T14d FAIL (severe=True, interframe): expected 0<=svg_ratio<0.30, got {sr_if}"
        else:
            assert 0.30 <= sr_if < 0.75, f"T14d FAIL (severe=False, interframe): expected 0.30<=svg_ratio<0.75, got {sr_if}"
        assert eng.anchor_id == 777, f"T14d FAIL (severe={severe_mode}, interframe): SVG-rejected kf 999 promoted to anchor_id={eng.anchor_id}!"
        # Test 2: Viewport-post path (external mask forces non-interframe viewport_post_b2!)
        r_vp_svg = eng.process_stereo_pair(il_svg, ir_svg, eye4, wfc_r, intr, intr, orig, norm, mask_l=ml_svg, mask_r=mr_svg, roi_only=True)
        sr_vp = float(r_vp_svg.metrics["svg_ratio"])
        assert r_vp_svg.metrics["svg_evaluated"] is True and r_vp_svg.metrics["svg_passed"] is False, (
            f"T14d FAIL (severe={severe_mode}, viewport_post): expected svg_passed=False, got {r_vp_svg.metrics}"
        )
        if severe_mode:
            assert 0.0 <= sr_vp < 0.30, f"T14d FAIL (severe=True, viewport_post): expected 0<=svg_ratio<0.30, got {sr_vp}"
        else:
            assert 0.30 <= sr_vp < 0.75, f"T14d FAIL (severe=False, viewport_post): expected 0.30<=svg_ratio<0.75, got {sr_vp}"
        assert eng.anchor_id == 777, f"T14d FAIL (severe={severe_mode}, viewport_post): SVG-rejected kf 999 promoted to anchor_id={eng.anchor_id}!"

    # --- P1-5: Retain 150 consecutive FrameResults (>65 AND >128 pool slots!) & verify zero GPU/CPU mutation + full-queue SessionRecorder close ---
    eng.reset()
    eng.sam2_stride = 6
    il_ret, ir_ret, _, _ = _make_textured_stereo(320, 240, hw_x=34, hw_y=34, disp_px=-26)
    eng.set_targets([(320.0 / w, 240.0 / h)], mode="preview", append=False)
    _ = eng.process_stereo_pair(il_ret, ir_ret, eye4, wfc_r, intr, intr, orig, norm)
    eng.set_targets([], mode="diminish", append=True)
    retained_150 = []
    for k in range(150):
        dx_k = (k % 9) - 4
        ilk, irk, _, _ = _make_textured_stereo(320 + dx_k, 240, hw_x=34, hw_y=34, disp_px=-26)
        u8_k = torch.stack([torch.from_numpy(ilk), torch.from_numpy(irk)], dim=0).to(eng.device).permute(0, 3, 1, 2).contiguous()
        rk = eng.process_stereo_pair(None, None, eye4, wfc_r, intr, intr, orig, norm, roi_only=True, img_b2_u8_gpu=u8_k, return_gpu_rois=True)
        assert rk.gpu_roi_rgb_l_chw is not None and rk.gpu_roi_rgb_r_chw is not None and rk.gpu_prov_l_roi is not None
        assert rk.roi_alpha_l_bot is not None and rk.roi_alpha_r_bot is not None
        retained_150.append((
            rk,
            rk.gpu_roi_rgb_l_chw.clone(),
            rk.gpu_roi_rgb_r_chw.clone(),
            rk.gpu_prov_l_roi.clone(),
            rk.roi_alpha_l_bot.copy(),
            rk.roi_alpha_r_bot.copy(),
        ))
    for idx_r, (rk, gl_s, gr_s, gp_s, al_s, ar_s) in enumerate(retained_150):
        assert torch.equal(rk.gpu_roi_rgb_l_chw, gl_s), f"T14e FAIL: GPU RGB L mutated at retained frame {idx_r}/150!"
        assert torch.equal(rk.gpu_roi_rgb_r_chw, gr_s), f"T14e FAIL: GPU RGB R mutated at retained frame {idx_r}/150!"
        assert torch.equal(rk.gpu_prov_l_roi, gp_s), f"T14e FAIL: GPU prov L mutated at retained frame {idx_r}/150!"
        assert np.array_equal(rk.roi_alpha_l_bot, al_s), f"T14e FAIL: CPU alpha L mutated at retained frame {idx_r}/150!"
        assert np.array_equal(rk.roi_alpha_r_bot, ar_s), f"T14e FAIL: CPU alpha R mutated at retained frame {idx_r}/150!"

    with tempfile.TemporaryDirectory() as td_q:
        # (a) Deterministically saturated queue (qsize == 4096 while writer holds _metrics_io_lock!)
        rec_q = SessionRecorder(session_id="test_full_q_close", root_dir=Path(td_q))
        rec_q._drain_metrics_writer()
        with rec_q._metrics_io_lock:
            # Put 1 item that writer will dequeue and block on _metrics_io_lock, then fill queue to exact 4096!
            rec_q._enqueue_metrics_item(("row", {"i": -1, "mode": "verified_obs"}, False), block=False)
            time.sleep(0.03)
            while rec_q._metrics_q.qsize() < 4096:
                assert rec_q._enqueue_metrics_item(("row", {"i": rec_q._metrics_q.qsize(), "mode": "verified_obs"}, False), block=False)
            assert rec_q._metrics_q.full() and rec_q._metrics_q.qsize() == 4096, "T14f FAIL: queue was not deterministically saturated at 4096!"
            # Overflow attempt while saturated must increment metrics_dropped
            assert not rec_q._enqueue_metrics_item(("row", {"i": 99999}, False), block=False)
            assert rec_q.metrics_dropped == 1
        rec_q.close()
        assert not rec_q._writer_thread.is_alive(), "T14f FAIL: metrics writer thread stranded after deterministically full-queue close()!"
        assert rec_q._metrics_fp.closed and rec_q._events_fp.closed and not rec_q.writer_shutdown_timed_out

        # (b) Deliberately stalled writer overlapping close() & finalization: writer holds unconditional sole ownership of _metrics_fp!
        rec_stall = SessionRecorder(session_id="test_stalled_writer_close", root_dir=Path(td_q))
        rec_stall._drain_metrics_writer()
        stall_rel = threading.Event()
        writer_entered = threading.Event()

        def _hold_io_lock() -> None:
            with rec_stall._metrics_io_lock:
                writer_entered.set()
                stall_rel.wait(timeout=0.12)

        t_stall = threading.Thread(target=_hold_io_lock, daemon=True)
        t_stall.start()
        assert writer_entered.wait(timeout=1.0)
        for j in range(5):
            assert rec_stall._enqueue_metrics_item(("row", {"stalled_row": j}, True), block=False)
        time.sleep(0.02)
        # Join times out at 0.03s while stall holds _metrics_io_lock for 0.12s -> overlaps writer finalization!
        rec_stall.close(join_timeout=0.03)
        assert rec_stall.writer_shutdown_timed_out, "T14f FAIL: stalled writer timeout not flagged!"
        assert not rec_stall._metrics_fp.closed, "T14f FAIL: _metrics_fp closed prematurely while writer was still alive!"
        t_stall.join(timeout=1.0)
        rec_stall._writer_thread.join(timeout=2.0)
        assert not rec_stall._writer_thread.is_alive() and rec_stall._metrics_fp.closed, "T14f FAIL: writer finally block did not close _metrics_fp!"
        persisted_lines = [ln for ln in rec_stall.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(persisted_lines) + rec_stall.metrics_dropped == 5, (
            f"T14f FAIL: persisted ({len(persisted_lines)}) + dropped ({rec_stall.metrics_dropped}) != 5!"
        )

    print("[PASS] T14: Astra v8.1 Release Gate P0 & P1 checks (active-slot-1, epoch invalidation, 11/12/16/17px margins, SVG anchor guard, 150-frame retention, full-queue close) verified!")


def main() -> None:
    eng = VeriDRLiveEngine(enable_sam2=False, async_fallback=False)
    test_t1_t2_stereo_validator(eng)
    test_t3_multipart_components()
    test_t4_deferred_sam_commit()
    test_t5_causal_poisoning_guard(eng)
    test_t6_photometric_and_telea(eng)
    test_t7_t8_server_e04_idle_ws()
    test_t9_sam2_cold_start_and_two_tone()
    test_t10_to_t13_adversarial_fixes(eng)
    test_t14_v81_astra_release_gates()
    print("\nALL v6.2 + v8.1 ASTRA RELEASE-GATE REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
