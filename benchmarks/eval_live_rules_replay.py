"""Stage 1 P0-2: Offline Causal Replay of Exact Deployed Live Engine Rules on RMM4 (621 Stereo Pairs).

Faithfully replays the deployed live PICO 4 Ultra PC engine rules (veridr_live_engine.py + detail_repair.py):
  - Mean stereo coverage anchor scoring: c = 0.5*(cov_L + cov_R), cost = 2*(1-c) + min(cam_dist, 0.5), hyst=0.03
  - Live overlap-normalized 5x5 SVG with global RGB bias removal: tau=24/255, r_min=0.55, nov>=16,
    anch_dist>=0.08m, severe (<0.50) full reject, moderate (0.50..0.55) 7x7 disputed prune in both eyes
  - Live synchronous dual-eye 96x96 ROI-affine harmonic pull-push fallback (independent per eye, <0.5 ms)
  - Live async DetailRepair: single-eye Big-LaMa when max(hole_L, hole_R) >= 0.08, shared plane-warped
    to both eyes via StereoMixer (world-locked up to 10 cm / 5 s, 0% write-back to real memory)
  - Live dropout rule: hold last valid observation/mask up to 8 frames, then clear mask (>8f -> passthrough)

Variants evaluated on identical 621 ref-gated RMM4 pairs:
  1. live_harmonic_exact:       Deployed live rules (mean cov, live SVG 24/0.55/0.08m, dual-eye harmonic, >8f clear)
  2. live_full_lama_exact:      Deployed live rules + async Big-LaMa StereoMixer (>8f clear)
  3. live_full_lama_no_clear:   Same as #2, keeping fallback active past >8f dropout (isolates >8f clear penalty)
  4. live_full_lama_nodist:     Same as #3, removing anch_dist>=0.08m SVG exemption (isolates 0.08m guard)
  5. live_full_lama_strict_svg: Same as #3, using offline strict SVG (tau=14/255, r_min=0.80, no bias/dist skip)
"""
from __future__ import annotations

import json
import os
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as _sk_ssim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from wsr_eval_harness import (
    EVAL_PHASES,
    HISTORY_BUDGET,
    RMM4_SURFACE,
    TILE_N,
    decode_jpeg,
    decode_request,
    make_source_entry,
    parse_camera_meta,
    pose_distance,
    project_pool,
    select_reference,
    world_points,
    world_to_tile_uv,
)

WEIGHTS_DIR = Path(os.environ.get("VERIDR_WEIGHTS_DIR", str(ROOT / "weights")))
LAMA_PT = Path(os.environ.get("VERIDR_LAMA_PT", str(WEIGHTS_DIR / "big-lama.pt")))
OUT_DIR = ROOT / "outputs" / "live_rules_replay"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RMM4_ORIGIN = np.array([0.03748543267522918, 0.7321074922416081, 0.4135924800430041], np.float64)
RMM4_NORMAL = np.array([0.0, 1.0, 0.0], np.float64)


def psnr_np(ref: np.ndarray, est: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    err = ref[valid].astype(np.float64) - est[valid].astype(np.float64)
    mse = float(np.mean(err * err))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def l1_np(ref: np.ndarray, est: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    return float(np.abs(ref[valid].astype(np.float64) - est[valid].astype(np.float64)).mean())


def masked_ssim_np(ref: np.ndarray, est: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.count_nonzero(mask)) < 64:
        return None
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, int(ys.min()) - 8), min(ref.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(ref.shape[1], int(xs.max()) + 9)
    if (y1 - y0) < 7 or (x1 - x0) < 7:
        return None
    _, smap = _sk_ssim(ref[y0:y1, x0:x1], est[y0:y1, x0:x1], channel_axis=2, data_range=255, full=True)
    if smap.ndim == 3:
        smap = smap.mean(axis=2)
    return float(np.mean(smap[mask[y0:y1, x0:x1]]))


def ray_plane_points_np(wfc: np.ndarray, intr: np.ndarray, h: int, w: int):
    fx, fy, cx, cy = intr
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    R, o = wfc[:3, :3], wfc[:3, 3]
    dirs_w = np.einsum("ij,hwj->hwi", R, dirs_c)
    denom = np.einsum("hwi,i->hw", dirs_w, RMM4_NORMAL)
    num = float(np.dot(RMM4_ORIGIN - o, RMM4_NORMAL))
    t = np.where(np.abs(denom) > 1e-6, num / np.where(np.abs(denom) > 1e-6, denom, 1.0), -1.0)
    valid = (t > 0.05) & (t < 4.0)
    pts = o[None, None, :] + dirs_w * np.where(valid, t, 0.0)[..., None]
    return pts, valid


def warp_between_views_np(src_img: np.ndarray, src_cfw: np.ndarray, src_intr: np.ndarray,
                          dst_pts: np.ndarray, dst_pval: np.ndarray):
    h, w = src_img.shape[:2]
    fx, fy, cx, cy = src_intr
    flat = dst_pts.reshape(-1, 3)
    ph = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    ps = (src_cfw @ ph.T).T
    z = ps[:, 2].reshape(h, w)
    u = (fx * ps[:, 0] / np.maximum(ps[:, 2], 1e-6) + cx).reshape(h, w).astype(np.float32)
    v = (fy * ps[:, 1] / np.maximum(ps[:, 2], 1e-6) + cy).reshape(h, w).astype(np.float32)
    val = dst_pval & (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    warped = cv2.remap(src_img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, val, u, v


def warp_mask_between_views_np(src_mask: np.ndarray, src_cfw: np.ndarray, src_intr: np.ndarray,
                               dst_pts: np.ndarray, dst_pval: np.ndarray):
    h, w = src_mask.shape[:2]
    fx, fy, cx, cy = src_intr
    flat = dst_pts.reshape(-1, 3)
    ph = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    ps = (src_cfw @ ph.T).T
    z = ps[:, 2].reshape(h, w)
    u = (fx * ps[:, 0] / np.maximum(ps[:, 2], 1e-6) + cx).reshape(h, w).astype(np.float32)
    v = (fy * ps[:, 1] / np.maximum(ps[:, 2], 1e-6) + cy).reshape(h, w).astype(np.float32)
    val = dst_pval & (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    wm = cv2.remap((src_mask.astype(np.uint8) * 255), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 127
    return val & wm


class LiveHarmonicFillerGpu:
    """Exact port of deployed live 96x96 ROI-affine pyramid pull-push + wavefront + Jacobi harmonic fill."""

    def __init__(self, device: torch.device):
        self.device = device
        k1 = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], device=device, dtype=torch.float32)
        self._k1 = k1.view(1, 1, 3, 3)
        self._k3 = k1.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    @torch.inference_mode()
    def fill_eye_bgr(self, bgr: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not np.any(hole):
            return bgr.copy()
        h, w = hole.shape
        ys, xs = np.nonzero(hole)
        pad = 24
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)
        y1 = min(h, int(ys.max()) + pad + 1)
        crop = bgr[y0:y1, x0:x1]
        hm = hole[y0:y1, x0:x1]
        ch, cw = hm.shape

        comp = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
        hf = torch.from_numpy(hm.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)
        vf = 1.0 - hf
        p5 = F.interpolate(torch.cat([comp * vf, vf, hf], dim=1), size=(96, 96), mode="bilinear", align_corners=False)
        num_g, den_g, hole_g = p5[:, :3], p5[:, 3:4], (p5[:, 4:5] > 1e-4).float()
        rgb_g = torch.where(den_g > 1e-4, num_g / den_g.clamp(min=1e-6), torch.zeros_like(num_g))
        v0 = 1.0 - F.max_pool2d(hole_g, 3, 1, 1)
        r0 = rgb_g * v0
        pyr_r, pyr_v = [r0], [v0]
        cr_p, cv_p = r0, v0
        for _ in range(3):
            p4d = F.avg_pool2d(torch.cat([cr_p * cv_p, cv_p], dim=1), 2, 2)
            dn = p4d[:, 3:4]
            nv = (dn > 1e-4).float()
            nr = torch.where(nv > 0.5, p4d[:, :3] / dn.clamp(min=1e-6), torch.zeros_like(p4d[:, :3]))
            pyr_r.append(nr); pyr_v.append(nv)
            cr_p, cv_p = nr, nv
        fl, known = pyr_r[-1], pyr_v[-1]
        ones_k = torch.ones_like(known)
        for _ in range(10):
            ws = F.conv2d(F.pad(known, (1, 1, 1, 1), mode="replicate"), self._k1)
            rs = F.conv2d(F.pad(fl * known, (1, 1, 1, 1), mode="replicate"), self._k3, groups=3)
            upd = (known < 0.5) & (ws > 1e-5)
            fl = torch.where(upd, rs / ws.clamp(min=1e-6), fl)
            known = torch.where(upd, ones_k, known)
        for lvl in range(2, -1, -1):
            tr_l, tv_l = pyr_r[lvl], pyr_v[lvl]
            fl = torch.where(tv_l > 0.5, tr_l, F.interpolate(fl, size=tr_l.shape[-2:], mode="bilinear", align_corners=False))
            for _ in range(3):
                fl = torch.where(tv_l > 0.5, tr_l, F.conv2d(F.pad(fl, (1, 1, 1, 1), mode="replicate"), self._k3, groups=3))
        filled_g = torch.where(hole_g > 0.5, fl.clamp(0.0, 255.0), rgb_g)
        filled_up = F.interpolate(filled_g, size=(ch, cw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
        out = bgr.copy()
        out[y0:y1, x0:x1][hm] = filled_up[hm]
        return out


class LamaGpuRunner:
    """Exact port of detail_repair.py LamaGpuPt (single-eye Big-LaMa, shared plane-warped to both eyes)."""

    def __init__(self, pt_path: Path, device: torch.device):
        self.device = device
        self.model = torch.jit.load(str(pt_path), map_location=device).eval()
        with torch.inference_mode():
            for b in (256, 384):
                zi = torch.zeros((1, 3, b, b), dtype=torch.float32, device=device)
                zm = torch.zeros((1, 1, b, b), dtype=torch.float32, device=device)
                for _ in range(2):
                    self.model(zi, zm)

    @torch.inference_mode()
    def inpaint_bgr(self, bgr: np.ndarray, hole: np.ndarray) -> Tuple[np.ndarray, float]:
        if not np.any(hole):
            return bgr.copy(), 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = hole.shape
        ys, xs = np.nonzero(hole)
        margin, min_s = 64, 160

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            sz = ((sz + 7) // 8) * 8
            sz = min(sz, (lim // 8) * 8)
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(xs.min(), xs.max(), w)
        y0, y1 = bnd(ys.min(), ys.max(), h)
        crop = rgb[y0:y1, x0:x1]
        cm = hole[y0:y1, x0:x1]
        ch, cw = cm.shape
        img01 = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        msk01 = torch.from_numpy(cm.astype(np.float32)).to(self.device).unsqueeze(0).unsqueeze(0)
        pred = self.model(img01 * (1.0 - msk01), msk01)
        if float(pred.max()) <= 1.5:
            pred = pred * 255.0
        pred_np = pred[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_rgb = rgb.copy()
        out_rgb[y0:y1, x0:x1][cm] = pred_np[cm]
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), dt_ms


def compute_dis_flow(img_src_bgr: np.ndarray, img_dst_bgr: np.ndarray, dis) -> np.ndarray:
    return dis.calc(cv2.cvtColor(img_dst_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img_src_bgr, cv2.COLOR_BGR2GRAY), None)


def warp_with_flow(src_bgr: np.ndarray, flow_dst_to_src: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = src_bgr.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = xs + flow_dst_to_src[..., 0]
    my = ys + flow_dst_to_src[..., 1]
    val = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return cv2.remap(src_bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), val


def apply_live_svg_np(
    orig_l, orig_r, base_l, base_r, obs_l, obs_r, ml, mr,
    cfw_l, intr_l, pts_r, pval_r, anchor_dist_m: float,
    tau: float = 24.0, r_min: float = 0.55, severe_r: float = 0.50,
    min_anch_dist: float = 0.08, use_bias_removal: bool = True,
):
    """Exact port of veridr_live_engine.py lines 4100-4132 (L->R warp, overlap-normalized 5x5, global RGB bias removal)."""
    obs_l = (obs_l & ml).copy()
    obs_r = (obs_r & mr).copy()
    bl = base_l.copy()
    br = base_r.copy()
    info = {"evaluated": False, "passed": True, "ratio": 1.0, "severe": False, "pruned": False, "skipped_dist": False}
    if np.any(obs_l) and np.any(obs_r):
        l2r, wv, u_svg, v_svg = warp_between_views_np(bl, cfw_l, intr_l, pts_r, pval_r)
        obs_lr = warp_mask_between_views_np(obs_l, cfw_l, intr_l, pts_r, pval_r) & wv
        ov = mr & obs_r & obs_lr
        nov = int(ov.sum())
        if nov >= 16:
            info["evaluated"] = True
            if use_bias_removal:
                bias = (br[ov].astype(np.float32) - l2r[ov].astype(np.float32)).mean(axis=0)
            else:
                bias = np.zeros(3, dtype=np.float32)
            diff = np.abs(br.astype(np.float32) - l2r.astype(np.float32) - bias[None, None, :]).mean(axis=2)
            ovf = ov.astype(np.float32)
            num_s = cv2.boxFilter(diff * ovf, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
            den_s = cv2.boxFilter(ovf, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
            sdiff = num_s / np.maximum(den_s, 1e-6)
            n_cons = int((ov & (sdiff <= tau)).sum())
            ratio = float(n_cons) / float(nov)
            info["ratio"] = ratio
            if ratio < r_min and anchor_dist_m < min_anch_dist:
                info["skipped_dist"] = True
            if anchor_dist_m >= min_anch_dist and ratio < r_min:
                info["passed"] = False
                if ratio < severe_r:
                    info["severe"] = True
                    obs_l[:] = False
                    obs_r[:] = False
                    bl = orig_l.copy()
                    br = orig_r.copy()
                else:
                    info["pruned"] = True
                    bad_r_raw = ov & (sdiff > tau)
                    k7 = np.ones((7, 7), np.uint8)
                    bad_r = (cv2.dilate(bad_r_raw.astype(np.uint8), k7) > 0) & mr
                    # Inverse scatter right disputed pixels into left eye (exact match to lines 4126-4129)
                    h, w = ml.shape
                    ys_b, xs_b = np.nonzero(bad_r_raw)
                    bad_l_raw = np.zeros((h, w), dtype=np.uint8)
                    if ys_b.size > 0:
                        ul_b = np.clip(np.rint(u_svg[ys_b, xs_b]).astype(np.int32), 0, w - 1)
                        vl_b = np.clip(np.rint(v_svg[ys_b, xs_b]).astype(np.int32), 0, h - 1)
                        bad_l_raw[vl_b, ul_b] = 1
                    bad_l = (cv2.dilate(bad_l_raw, k7) > 0) & ml
                    obs_l[bad_l] = False
                    obs_r[bad_r] = False
                    bl[bad_l] = orig_l[bad_l]
                    br[bad_r] = orig_r[bad_r]
    return bl, br, obs_l, obs_r, info


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda")
    harmonic = LiveHarmonicFillerGpu(device)
    lama = LamaGpuRunner(LAMA_PT, device)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    desk_root = Path(os.environ.get("VERIDR_DATA_DIR", str(ROOT / "data"))) / "deskstereo"
    rmm4_dir = desk_root / "capture"
    mask_root = desk_root / "masks"
    report_path = desk_root / "cleanplate_report.json"
    report_rows = {int(r["pair_id"]): r for r in json.loads(report_path.read_text(encoding="utf-8"))["rows"]}

    print("Decoding RMM4 stream and precomputing ref-gated GT + independent DIS flows...", flush=True)
    packets = sorted(rmm4_dir.glob("*.rmm4"))
    decoded, references = [], []
    for pkt in packets:
        req, lj, rj = decode_request(pkt.read_bytes())
        pid = int(req["pair_id"])
        ph = req.get("capture_phase", "")
        cam_l, cam_r = parse_camera_meta(req, "left"), parse_camera_meta(req, "right")
        img_l, img_r = decode_jpeg(lj), decode_jpeg(rj)
        decoded.append((pid, ph, cam_l, cam_r, img_l, img_r))
        if ph == "empty_return":
            references.append({
                "pair_id": pid,
                "pose_left": cam_l["world_from_camera"],
                "record": {
                    "left_camera_from_world": cam_l["camera_from_world"],
                    "left_intrinsics": cam_l["intrinsics"],
                    "right_camera_from_world": cam_r["camera_from_world"],
                    "right_intrinsics": cam_r["intrinsics"],
                },
                "left_image": img_l, "right_image": img_r,
                "left_validity": np.full(img_l.shape[:2], 255, np.uint8),
                "right_validity": np.full(img_r.shape[:2], 255, np.uint8),
            })

    # Preload eval stream (763 eval-phase frames) + ref selection for the 621 ref-gated pairs
    eval_frames = []
    gt_flows = {}
    for pid, ph, cam_l, cam_r, img_l, img_r in decoded:
        if ph not in EVAL_PHASES:
            continue
        idx = pid - 255
        ml = cv2.imread(str(mask_root / "left" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        mr = cv2.imread(str(mask_root / "right" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        geom = {}
        for eye, cam, img in (("left", cam_l, img_l), ("right", cam_r, img_r)):
            pts, pvalid = world_points(cam, RMM4_SURFACE, img.shape[:2])
            ty, tx, in_b = world_to_tile_uv(pts, RMM4_SURFACE)
            geom[eye] = (pts, pvalid, ty, tx, in_b)
        ref = select_reference(
            {"left": img_l, "right": img_r},
            {"left": ml.astype(np.uint8) * 255, "right": mr.astype(np.uint8) * 255},
            geom, cam_l["world_from_camera"], references,
        )
        if ref is not None:
            gt_flows[pid] = compute_dis_flow(ref["warped"]["left"], ref["warped"]["right"], dis)
        auth = bool(report_rows.get(pid, {}).get("replacement_safe", False))
        eval_frames.append({
            "pid": pid, "phase": ph, "auth": auth,
            "cam_l": cam_l, "cam_r": cam_r, "img_l": img_l, "img_r": img_r,
            "ml": ml, "mr": mr, "geom": geom, "ref": ref,
        })

    print(f"Loaded {len(eval_frames)} eval frames ({len(gt_flows)} ref-gated).", flush=True)

    configs = [
        ("live_harmonic_exact", dict(use_lama=False, clear_gt8=True, tau=24.0, r_min=0.55, severe_r=0.50, min_dist=0.08, bias=True)),
        ("live_full_lama_exact", dict(use_lama=True, clear_gt8=True, tau=24.0, r_min=0.55, severe_r=0.50, min_dist=0.08, bias=True)),
        ("live_full_lama_no_clear", dict(use_lama=True, clear_gt8=False, tau=24.0, r_min=0.55, severe_r=0.50, min_dist=0.08, bias=True)),
        ("live_full_lama_nodist", dict(use_lama=True, clear_gt8=False, tau=24.0, r_min=0.55, severe_r=0.50, min_dist=0.00, bias=True)),
        ("live_full_lama_strict_svg", dict(use_lama=True, clear_gt8=False, tau=14.0, r_min=0.80, severe_r=0.80, min_dist=0.00, bias=False)),
    ]

    results = {}
    for cname, cfg in configs:
        history_bank = []
        next_sid = 0
        covered_union = np.zeros((TILE_N, TILE_N), np.float32)
        prev_anchor = None
        last_valid_state = None
        dropout_streak = 0
        prev_l = prev_cfw = prev_intr = None

        # DetailRepair shared world-locked patch state (exact match to detail_repair.py)
        detail_patch = None  # (img_src, cfw_src, intr_src, wfc_src, mask_src, frame_idx)
        lama_calls = 0
        lama_hits = 0
        svg_eval_n = svg_pass_n = svg_skip_dist_n = svg_severe_n = svg_prune_n = 0
        rows = []

        for f_idx, fr in enumerate(eval_frames):
            pid = fr["pid"]
            ph = fr["phase"]
            auth = fr["auth"]
            cam_l, cam_r = fr["cam_l"], fr["cam_r"]
            orig_l, orig_r = fr["img_l"], fr["img_r"]
            ml, mr = fr["ml"], fr["mr"]
            geom = fr["geom"]
            cams = {"left": cam_l, "right": cam_r}
            masks_u8 = {"left": ml.astype(np.uint8) * 255, "right": mr.astype(np.uint8) * 255}
            pts_l, pval_l = geom["left"][0], geom["left"][1]
            pts_r, pval_r = geom["right"][0], geom["right"][1]
            cfw_l, intr_l, wfc_l = cam_l["cfw_mat"], np.asarray(cam_l["intrinsics"], np.float64), cam_l["world_from_camera"]
            cfw_r, intr_r, wfc_r = cam_r["cfw_mat"], np.asarray(cam_r["intrinsics"], np.float64), cam_r["world_from_camera"]
            cam_pos = wfc_l[:3, 3]

            demand_tiles = np.zeros((TILE_N, TILE_N), bool)
            for eye, m_b in (("left", ml), ("right", mr)):
                _, pvalid, ty, tx, in_b = geom[eye]
                sel = m_b & pvalid & in_b
                if np.any(sel):
                    demand_tiles[ty[sel], tx[sel]] = True

            # Causal admission (raw camera frames only, 0% synthetic write-back)
            if auth and (pid - 255) % 6 == 0:
                entry = make_source_entry(next_sid, pid, ph, cam_l, cam_r, orig_l, orig_r, ml, mr)
                new_tiles = int(np.count_nonzero((entry["tile_cov"] >= 0.80) & (covered_union < 0.80)))
                if len(history_bank) < 4 or new_tiles >= 2 or (pid - 255) % 24 == 0:
                    history_bank.append(entry)
                    covered_union = np.maximum(covered_union, entry["tile_cov"])
                    next_sid += 1
                    if len(history_bank) > 10:  # deployed max_keyframes=10
                        history_bank = history_bank[-10:]

            # Select top-4 candidate keyframes (bounded K=4)
            pool = []
            if history_bank and np.any(demand_tiles):
                rem = demand_tiles.copy()
                used = set()
                for _ in range(min(HISTORY_BUDGET, len(history_bank))):
                    best_s, best_key = None, None
                    for s in history_bank:
                        sid = s["source_id"]
                        if sid in used:
                            continue
                        gain = int(np.count_nonzero(rem & (s["tile_cov"] >= 0.80)))
                        tot_cov = float(np.mean(s["tile_cov"][demand_tiles]))
                        t_m, r_d = pose_distance(wfc_l, s["pose_left"])
                        key = (-gain, -tot_cov, t_m + 0.01 * r_d, sid)
                        if best_key is None or key < best_key:
                            best_key, best_s = key, s
                    if best_s is None:
                        break
                    pool.append(best_s)
                    used.add(best_s["source_id"])
                    rem &= ~(best_s["tile_cov"] >= 0.80)
            elif history_bank:
                pool = history_bank[-HISTORY_BUDGET:]

            # Live anchor selection (mean stereo coverage + cam distance + hysteresis=0.03)
            cleared_to_passthrough = False
            anch_dist = 0.0
            if auth and pool:
                dropout_streak = 0
                projs = project_pool(masks_u8, cams, geom, pool)
                src_by_id = {s["source_id"]: s for s in pool}

                def live_cost(sid: int) -> float:
                    c_mean = 0.5 * (projs[sid]["eyes"]["left"]["coverage"] + projs[sid]["eyes"]["right"]["coverage"])
                    d_m = float(np.linalg.norm(cam_pos - src_by_id[sid]["pose_left"][:3, 3]))
                    return 2.0 * (1.0 - c_mean) + min(d_m, 0.5)

                best_a = min(projs, key=lambda s: (live_cost(s), s))
                anchor = best_a
                if prev_anchor in projs and live_cost(prev_anchor) <= live_cost(best_a) + 0.03:
                    anchor = prev_anchor
                prev_anchor = anchor
                anch_dist = float(np.linalg.norm(cam_pos - src_by_id[anchor]["pose_left"][:3, 3]))
                last_valid_state = {"pool": list(pool), "anchor": anchor, "src_by_id": src_by_id}

                # Render anchor + complementary handoff
                base_l, base_r = orig_l.copy(), orig_r.copy()
                obs_l = projs[anchor]["eyes"]["left"]["valid"].copy()
                obs_r = projs[anchor]["eyes"]["right"]["valid"].copy()
                base_l[obs_l] = projs[anchor]["eyes"]["left"]["colour"][obs_l]
                base_r[obs_r] = projs[anchor]["eyes"]["right"]["colour"][obs_r]
                others = sorted([s for s in projs if s != anchor], key=lambda s: (live_cost(s), s))
                for sid in others:
                    gl = ml & (~obs_l) & projs[sid]["eyes"]["left"]["valid"]
                    gr = mr & (~obs_r) & projs[sid]["eyes"]["right"]["valid"]
                    if np.any(gl):
                        base_l[gl] = projs[sid]["eyes"]["left"]["colour"][gl]; obs_l |= gl
                    if np.any(gr):
                        base_r[gr] = projs[sid]["eyes"]["right"]["colour"][gr]; obs_r |= gr
            else:
                dropout_streak += 1
                if last_valid_state is not None and dropout_streak <= 8:
                    h_projs = project_pool(masks_u8, cams, geom, last_valid_state["pool"])
                    h_a = last_valid_state["anchor"] if last_valid_state["anchor"] in h_projs else next(iter(h_projs))
                    anch_dist = float(np.linalg.norm(cam_pos - last_valid_state["src_by_id"][h_a]["pose_left"][:3, 3]))
                    base_l, base_r = orig_l.copy(), orig_r.copy()
                    obs_l = h_projs[h_a]["eyes"]["left"]["valid"].copy()
                    obs_r = h_projs[h_a]["eyes"]["right"]["valid"].copy()
                    base_l[obs_l] = h_projs[h_a]["eyes"]["left"]["colour"][obs_l]
                    base_r[obs_r] = h_projs[h_a]["eyes"]["right"]["colour"][obs_r]
                elif cfg["clear_gt8"]:
                    # Exact live rule: after >8 dropout frames, clear stale mask -> raw passthrough!
                    cleared_to_passthrough = True
                    base_l, base_r = orig_l.copy(), orig_r.copy()
                    obs_l = np.zeros_like(ml)
                    obs_r = np.zeros_like(mr)
                else:
                    base_l, base_r = orig_l.copy(), orig_r.copy()
                    obs_l = np.zeros_like(ml)
                    obs_r = np.zeros_like(mr)

            ms_lama = 0.0
            if cleared_to_passthrough:
                out_l, out_r = orig_l.copy(), orig_r.copy()
                detail_patch = None
                reapp_frac = 1.0
            else:
                # Live SVG
                base_l, base_r, obs_l, obs_r, svg_info = apply_live_svg_np(
                    orig_l, orig_r, base_l, base_r, obs_l, obs_r, ml, mr,
                    cfw_l, intr_l, pts_r, pval_r, anch_dist,
                    tau=cfg["tau"], r_min=cfg["r_min"], severe_r=cfg["severe_r"],
                    min_anch_dist=cfg["min_dist"], use_bias_removal=cfg["bias"],
                )
                if fr["ref"] is not None and svg_info["evaluated"]:
                    svg_eval_n += 1
                    if svg_info["passed"]:
                        svg_pass_n += 1
                    if svg_info["skipped_dist"]:
                        svg_skip_dist_n += 1
                    if svg_info["severe"]:
                        svg_severe_n += 1
                    if svg_info["pruned"]:
                        svg_prune_n += 1

                hole_l = ml & (~obs_l)
                hole_r = mr & (~obs_r)
                frac_l = float(hole_l.sum()) / max(int(ml.sum()), 1)
                frac_r = float(hole_r.sum()) / max(int(mr.sum()), 1)

                # Step 1: Live synchronous dual-eye harmonic fill (per-eye independent)
                out_l = harmonic.fill_eye_bgr(base_l, hole_l) if np.any(hole_l) else base_l.copy()
                out_r = harmonic.fill_eye_bgr(base_r, hole_r) if np.any(hole_r) else base_r.copy()

                # Step 2: Live async DetailRepair (single-eye Big-LaMa -> shared plane warp to both eyes)
                if cfg["use_lama"]:
                    if (not svg_info["passed"]) or max(frac_l, frac_r) < 0.08:
                        detail_patch = None
                    else:
                        need_new = detail_patch is None
                        if detail_patch is not None:
                            age_f = f_idx - detail_patch[5]
                            shift_m = float(np.linalg.norm(cam_pos - detail_patch[3][:3, 3]))
                            if age_f > 75 or shift_m > 0.10:  # ~5s at 15Hz / 10cm world-locked TTL
                                need_new = True
                        if need_new:
                            # Pick eye with larger hole (exact match to detail_repair.py line 391)
                            if frac_r > frac_l:
                                p_img, ms_l = lama.inpaint_bgr(base_r, hole_r)
                                p_msk = cv2.dilate((hole_r.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                                detail_patch = (p_img, cfw_r.copy(), intr_r.copy(), wfc_r.copy(), p_msk, f_idx)
                            else:
                                p_img, ms_l = lama.inpaint_bgr(base_l, hole_l)
                                p_msk = cv2.dilate((hole_l.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                                detail_patch = (p_img, cfw_l.copy(), intr_l.copy(), wfc_l.copy(), p_msk, f_idx)
                            ms_lama += ms_l
                            if fr["ref"] is not None:
                                lama_calls += 1
                        else:
                            if fr["ref"] is not None:
                                lama_hits += 1
                        # StereoMixer: warp single shared patch onto BOTH eyes
                        p_img, p_cfw, p_intr, _, p_msk, _ = detail_patch
                        wl_d, wvl_d, _, _ = warp_between_views_np(p_img, p_cfw, p_intr, pts_l, pval_l)
                        wml_d = warp_mask_between_views_np(p_msk, p_cfw, p_intr, pts_l, pval_l) & wvl_d
                        act_l = hole_l & wml_d
                        if int(act_l.sum()) >= max(40, int(0.18 * int(hole_l.sum()))):
                            out_l[act_l] = wl_d[act_l]
                        wr_d, wvr_d, _, _ = warp_between_views_np(p_img, p_cfw, p_intr, pts_r, pval_r)
                        wmr_d = warp_mask_between_views_np(p_msk, p_cfw, p_intr, pts_r, pval_r) & wvr_d
                        act_r = hole_r & wmr_d
                        if int(act_r.sum()) >= max(40, int(0.18 * int(hole_r.sum()))):
                            out_r[act_r] = wr_d[act_r]
                reapp_frac = 0.0

            # Record metrics only on the exact 621 ref-gated pairs
            if fr["ref"] is not None:
                ref_l, ref_r = fr["ref"]["warped"]["left"], fr["ref"]["warped"]["right"]
                rvl, rvr = fr["ref"]["valids"]["left"], fr["ref"]["valids"]["right"]
                vl, vr = ml & rvl, mr & rvr
                pl, pr = psnr_np(ref_l, out_l, vl), psnr_np(ref_r, out_r, vr)
                ll, lr = l1_np(ref_l, out_l, vl), l1_np(ref_r, out_r, vr)
                sl, sr = masked_ssim_np(ref_l, out_l, vl), masked_ssim_np(ref_r, out_r, vr)
                w_psnr = min(pl, pr) if (pl is not None and pr is not None) else None
                io_gap = abs(pl - pr) if (pl is not None and pr is not None) else None
                bino_gt_l1 = 0.5 * (ll + lr) if (ll is not None and lr is not None) else None
                w_ssim = min(sl, sr) if (sl is not None and sr is not None) else None

                wl_p, wv_p, _, _ = warp_between_views_np(out_l, cfw_l, intr_l, pts_r, pval_r)
                bm_p = mr & wv_p
                self_plane_l1 = float(np.abs(wl_p[bm_p].astype(np.float32) - out_r[bm_p].astype(np.float32)).mean()) if int(bm_p.sum()) >= 20 else None

                fl_gt = gt_flows[pid]
                w_indep, w_indep_v = warp_with_flow(out_l, fl_gt)
                bm_indep = vr & w_indep_v
                indep_l1 = float(np.abs(w_indep[bm_indep].astype(np.float32) - out_r[bm_indep].astype(np.float32)).mean()) if int(bm_indep.sum()) >= 20 else None
                fl_out = compute_dis_flow(out_l, out_r, dis)
                epe_disp = float(np.linalg.norm(fl_out[vr] - fl_gt[vr], axis=-1).mean()) if int(vr.sum()) >= 20 else None

                flick = None
                if prev_l is not None:
                    wp, wpv, _, _ = warp_between_views_np(prev_l, prev_cfw, prev_intr, pts_l, pval_l)
                    fm = ml & wpv
                    if int(fm.sum()) >= 20:
                        flick = float(np.abs(wp[fm].astype(np.float32) - out_l[fm].astype(np.float32)).mean())
                prev_l, prev_cfw, prev_intr = out_l, cfw_l, intr_l

                obs_cov = min(
                    float(obs_l.sum()) / max(int(ml.sum()), 1),
                    float(obs_r.sum()) / max(int(mr.sum()), 1),
                )
                rows.append({
                    "pair_id": pid, "phase": ph, "authorized": auth,
                    "psnr": w_psnr, "ssim": w_ssim, "io_psnr_gap": io_gap, "bino_gt_l1": bino_gt_l1,
                    "obs_cov": obs_cov, "reapp_gt20": reapp_frac > 0.20,
                    "self_plane_l1": self_plane_l1, "indep_gtflow_l1": indep_l1, "dis_disp_epe_px": epe_disp,
                    "flick": flick, "ms_lama": ms_lama,
                })

        def agg(sub):
            def st(k, fn):
                vs = [r[k] for r in sub if r[k] is not None]
                return None if not vs else round(float(fn(vs)), 4)
            return {
                "n": len(sub),
                "psnr_p50": st("psnr", np.median),
                "psnr_mean": st("psnr", np.mean),
                "ssim_p50": st("ssim", np.median),
                "bino_gt_l1_p50": st("bino_gt_l1", np.median),
                "io_psnr_gap_p50": st("io_psnr_gap", np.median),
                "obs_cov_mean": st("obs_cov", np.mean),
                "passthrough_gt20_n": sum(1 for r in sub if r["reapp_gt20"]),
                "self_plane_l1_p50": st("self_plane_l1", np.median),
                "self_plane_l1_mean": st("self_plane_l1", np.mean),
                "indep_gtflow_l1_p50": st("indep_gtflow_l1", np.median),
                "dis_disp_epe_px_p50": st("dis_disp_epe_px", np.median),
                "flick_p50": st("flick", np.median),
                "lama_ms_mean": st("ms_lama", np.mean),
            }

        results[cname] = {
            "lama_calls": lama_calls,
            "lama_cache_hits": lama_hits,
            "svg_stats": {
                "eval_n": svg_eval_n,
                "pass_n": svg_pass_n,
                "pass_pct": round(100.0 * svg_pass_n / max(1, svg_eval_n), 2),
                "skipped_by_008m_dist_n": svg_skip_dist_n,
                "severe_reject_n": svg_severe_n,
                "moderate_prune_n": svg_prune_n,
            },
            "all_621": agg(rows),
            "auth_567": agg([r for r in rows if r["authorized"]]),
            "int_54": agg([r for r in rows if not r["authorized"]]),
            "move_193": agg([r for r in rows if r["phase"] == "move_target"]),
        }
        a = results[cname]["all_621"]
        mt = results[cname]["move_193"]
        print(
            f"[{cname:26s}] PSNR={a['psnr_p50']:.2f}/{a['psnr_mean']:.2f} SSIM={a['ssim_p50']:.4f} "
            f"Obs={a['obs_cov_mean']*100:5.1f}% PT>20={a['passthrough_gt20_n']:2d} "
            f"SelfL1={a['self_plane_l1_p50']:.2f}({a['self_plane_l1_mean']:.2f}) "
            f"GTFlowL1={a['indep_gtflow_l1_p50']:.2f} DispEPE={a['dis_disp_epe_px_p50']:.2f}px "
            f"Flick={a['flick_p50']:.3f} LaMaCalls={lama_calls:3d} | Move={mt['psnr_p50']:.2f}dB | SVG={results[cname]['svg_stats']}",
            flush=True,
        )

    out_path = OUT_DIR / "live_rules_rmm4_replay_summary.json"
    out_path.write_text(json.dumps({"wall_seconds": round(time.perf_counter() - t_start, 2), "variants": results}, indent=2), encoding="utf-8")
    print(f"DONE P0-2 Live-Rules Replay in {time.perf_counter() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
