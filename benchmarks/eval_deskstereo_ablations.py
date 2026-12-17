"""Stage 1 P0-1: Decisive RMM4 Ablations + Independent Binocular Metrics + SVG FAR/FRR + Block-Bootstrap CIs.

Runs on the EXACT same 621 ref-gated RMM4 pairs (exp10_rmm4_621_pack.npz) and exact same
migan_core.onnx (RTX 5070 CUDA ORT) to disentangle:
  1. pure_migan_2eye: Per-eye independent MI-GAN (1,242 calls)
  2. stereo_only_migan: NO real obs memory; 1x left MI-GAN + Eq.(4) L->R warp (621 calls, no cache)
  3. stereo_only_migan_cache: NO real obs memory; 1x left MI-GAN + Eq.(4) L->R warp + volatile cache (TTL=8f)
  4. veridr_no_svg_no_cache: Real obs memory + Eq.(4) L->R MI-GAN fallback (NO SVG, NO cache)
  5. veridr_cache_only: Real obs memory + volatile cache + Eq.(4) L->R MI-GAN (NO SVG)
  6. veridr_svg_only: Real obs memory + Coherent SVG (tau=14/255, r_min=0.80) + Eq.(4) L->R MI-GAN (NO cache)
  7. veridr_full: Real obs memory + Coherent SVG + volatile cache + Eq.(4) L->R MI-GAN
  8. veridr_full_prescan: Full-prescan real obs memory + Eq.(4) L->R MI-GAN + cache

Metrics (both original and strictly independent binocular metrics):
  - Worst-eye masked PSNR (P50, Mean), Mean-eye PSNR, Left/Right PSNR, |PSNR_L - PSNR_R| (Inter-Ocular GT Gap)
  - Worst-eye masked SSIM (P50, Mean), Joint Binocular GT L1 = 0.5*(L1_L + L1_R)
  - Real obs coverage (worst-eye mean), Passthrough >20% count, Neural calls, Synchronized GPU ms (Mean/P50/P95)
  - Original Self-Plane Stereo L1: |warp(out_L; S_t) - out_R| on (mask_r & wval), with exact valid-pixel denominator
  - Independent GT-Flow Stereo Disparity EPE (px): ||DIS(out_L->out_R) - DIS(ref_L->ref_R)||_2 inside masked GT region
  - Independent GT-Flow Stereo L1 (RGB/255): |warp(out_L; flow_gt) - out_R| using clean GT optical flow (ZERO S_t coupling!)
  - Ground-truth SVG FAR / FRR on real observations against clean (ref_l, ref_r)
  - Contiguous-block bootstrap 95% CIs (30-frame non-overlapping blocks & per-phase breakdown)
"""
from __future__ import annotations

import json
import math
import os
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
DATA_DIR = Path(os.environ.get("VERIDR_DATA_DIR", str(ROOT / "data")))
WEIGHTS_DIR = Path(os.environ.get("VERIDR_WEIGHTS_DIR", str(ROOT / "weights")))
PACK_PATH = Path(os.environ.get("VERIDR_DESKSTEREO_PACK", str(DATA_DIR / "deskstereo_621_pack.npz")))
MIGAN_ONNX = Path(os.environ.get("VERIDR_MIGAN_ONNX", str(WEIGHTS_DIR / "migan_core.onnx")))
OUT_DIR = ROOT / "outputs" / "deskstereo_ablations"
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
    return warped, val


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


class MiganGpuOrt:
    def __init__(self, onnx_path: Path):
        torch_lib = str(Path(torch.__file__).parent / "lib")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib)
        os.environ["PATH"] = torch_lib + ";" + os.environ.get("PATH", "")
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert "CUDAExecutionProvider" in self.sess.get_providers()
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.out_buf = torch.empty((1, 3, 512, 512), dtype=torch.float32, device="cuda")

    @torch.inference_mode()
    def inpaint_bgr(self, bgr: np.ndarray, hole: np.ndarray) -> Tuple[np.ndarray, float]:
        if not np.any(hole):
            return bgr.copy(), 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ys, xs = np.nonzero(hole)
        h, w = hole.shape
        margin, min_s = 64, 128

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(xs.min(), xs.max(), w)
        y0, y1 = bnd(ys.min(), ys.max(), h)
        crop_rgb = torch.from_numpy(rgb[y0:y1, x0:x1]).cuda().permute(2, 0, 1).unsqueeze(0).float()
        crop_valid = torch.from_numpy((~hole[y0:y1, x0:x1]).astype(np.float32)).cuda().unsqueeze(0).unsqueeze(0)
        clean = crop_rgb * crop_valid
        resized = F.interpolate(clean, size=(512, 512), mode="bilinear", align_corners=False)
        support = (F.interpolate(crop_valid, size=(512, 512), mode="bilinear", align_corners=False) >= 1.0 - 1e-6).float()
        norm = (resized * (2.0 / 255.0) - 1.0) * support
        inp = torch.cat([support - 0.5, norm], dim=1).contiguous()

        io = self.sess.io_binding()
        io.bind_input(self.in_name, "cuda", 0, np.float32, tuple(inp.shape), inp.data_ptr())
        io.bind_output(self.out_name, "cuda", 0, np.float32, tuple(self.out_buf.shape), self.out_buf.data_ptr())
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io)
        pred = ((self.out_buf * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0)
        prop = F.interpolate(pred, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).byte().cpu().numpy()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_rgb = rgb.copy()
        ch = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][ch] = prop[ch]
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), dt_ms


def compute_dis_flow(img_src_bgr: np.ndarray, img_dst_bgr: np.ndarray, dis) -> np.ndarray:
    """Dense correspondence flow (dst_y, dst_x) -> (src_dx, src_dy) from img_dst to img_src."""
    g_src = cv2.cvtColor(img_src_bgr, cv2.COLOR_BGR2GRAY)
    g_dst = cv2.cvtColor(img_dst_bgr, cv2.COLOR_BGR2GRAY)
    return dis.calc(g_dst, g_src, None)


def warp_with_flow(src_bgr: np.ndarray, flow_dst_to_src: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = src_bgr.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xs + flow_dst_to_src[..., 0]
    map_y = ys + flow_dst_to_src[..., 1]
    val = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
    warped = cv2.remap(src_bgr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, val


def block_bootstrap_ci(vals: List[float], block_size: int = 30, n_boot: int = 2000, seed: int = 42, stat_fn=np.median):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return None
    blocks = [arr[i : i + block_size] for i in range(0, n, block_size)]
    rng = np.random.default_rng(seed)
    n_b = len(blocks)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_b, size=n_b)
        sample = np.concatenate([blocks[j] for j in idx])
        boot.append(float(stat_fn(sample)))
    return [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]


def paired_block_bootstrap_diff_ci(a_vals: List[float], b_vals: List[float], block_size: int = 30, n_boot: int = 2000, seed: int = 42):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    n = min(len(a), len(b))
    blocks_a = [a[i : i + block_size] for i in range(0, n, block_size)]
    blocks_b = [b[i : i + block_size] for i in range(0, n, block_size)]
    rng = np.random.default_rng(seed)
    n_b = len(blocks_a)
    d_med, d_mean = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_b, size=n_b)
        sa = np.concatenate([blocks_a[j] for j in idx])
        sb = np.concatenate([blocks_b[j] for j in idx])
        d_med.append(float(np.median(sa) - np.median(sb)))
        d_mean.append(float(np.mean(sa) - np.mean(sb)))
    return {
        "delta_median": round(float(np.median(a) - np.median(b)), 3),
        "delta_median_95ci": [round(float(np.percentile(d_med, 2.5)), 3), round(float(np.percentile(d_med, 97.5)), 3)],
        "delta_mean": round(float(np.mean(a) - np.mean(b)), 3),
        "delta_mean_95ci": [round(float(np.percentile(d_mean, 2.5)), 3), round(float(np.percentile(d_mean, 97.5)), 3)],
    }


def apply_coherent_svg_np(
    orig_l, orig_r, base_l, base_r, obs_l, obs_r, ml, mr,
    cfw_l, intr_l, cfw_r, intr_r, pts_l, pval_l, pts_r, pval_r,
    tau: float = 14.0, r_min: float = 0.80,
):
    obs_l = (obs_l & ml).copy()
    obs_r = (obs_r & mr).copy()
    bl = base_l.copy()
    br = base_r.copy()
    svg_info = {"evaluated": False, "pass_rate": 1.0, "rejected_full": False, "pruned_px_l": 0}
    if np.any(obs_l):
        wr, wv = warp_between_views_np(br, cfw_r, intr_r, pts_l, pval_l)
        wor = warp_mask_between_views_np(obs_r, cfw_r, intr_r, pts_l, pval_l)
        ov = obs_l & wor & wv
        if int(ov.sum()) >= 20:
            svg_info["evaluated"] = True
            diff = np.abs(bl.astype(np.float32) - wr.astype(np.float32)).mean(axis=2)
            diff_sm = cv2.boxFilter(diff, -1, (5, 5), borderType=cv2.BORDER_REPLICATE)
            pass_rate = float((diff_sm[ov] <= tau).mean())
            svg_info["pass_rate"] = pass_rate
            if pass_rate < r_min:
                obs_l[:] = False
                obs_r[:] = False
                bl = orig_l.copy()
                br = orig_r.copy()
                svg_info["rejected_full"] = True
            else:
                bad_l = ov & (diff_sm > 2.0 * tau)
                if np.any(bad_l):
                    svg_info["pruned_px_l"] = int(bad_l.sum())
                    obs_l[bad_l] = False
                    bl[bad_l] = orig_l[bad_l]
                    bad_r = warp_mask_between_views_np(bad_l, cfw_l, intr_l, pts_r, pval_r) & mr
                    obs_r[bad_r] = False
                    br[bad_r] = orig_r[bad_r]
    return bl, br, obs_l, obs_r, svg_info


def main() -> None:
    t_start = time.perf_counter()
    print("Loading exp10_rmm4_621_pack.npz into RAM once...", flush=True)
    with np.load(PACK_PATH, allow_pickle=True) as pack_f:
        pack = {k: pack_f[k] for k in pack_f.files}
    pids = pack["pair_ids"]
    phases = [str(p) for p in pack["phases"]]
    auths = [bool(a) for a in pack["authorized"]]
    n = len(pids)
    h, w = pack["orig_l"].shape[1:3]
    print(f"Loaded {n} pairs ({h}x{w}) in {time.perf_counter()-t_start:.1f}s", flush=True)

    migan = MiganGpuOrt(MIGAN_ONNX)
    # Warmup GPU
    for _ in range(15):
        _ = migan.inpaint_bgr(pack["orig_l"][100], pack["mask_l"][100])

    # Precompute plane intersections & independent clean-GT stereo flows
    print("Precomputing plane geometry and independent clean-GT stereo flows (DIS Medium)...", flush=True)
    pts_ls, pval_ls, pts_rs, pval_rs = [], [], [], []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gt_flows_r2l = []  # flow mapping Right pixels -> Left pixels on clean GT (ref_l, ref_r)
    ref_plane_stereo_l1s = []
    ref_gtflow_stereo_l1s = []

    for i in range(n):
        pl, pvl = ray_plane_points_np(pack["wfc_l"][i], pack["intr_l"][i], h, w)
        pr, pvr = ray_plane_points_np(pack["wfc_r"][i], pack["intr_r"][i], h, w)
        pts_ls.append(pl); pval_ls.append(pvl)
        pts_rs.append(pr); pval_rs.append(pvr)

        ref_l, ref_r = pack["ref_l"][i], pack["ref_r"][i]
        rvl, rvr = pack["ref_val_l"][i], pack["ref_val_r"][i]
        mr = pack["mask_r"][i]

        # Clean GT natural self-plane stereo L1
        wref_l, wref_v = warp_between_views_np(ref_l, pack["cfw_l"][i], pack["intr_l"][i], pr, pvr)
        bm_gt = mr & rvr & wref_v
        if int(bm_gt.sum()) >= 20:
            ref_plane_stereo_l1s.append(float(np.abs(wref_l[bm_gt].astype(np.float32) - ref_r[bm_gt].astype(np.float32)).mean()))

        # Independent GT stereo correspondence via DIS on clean GT pair (zero S_t coupling)
        fl_gt = compute_dis_flow(ref_l, ref_r, dis)
        gt_flows_r2l.append(fl_gt)
        wref_fl, wref_fv = warp_with_flow(ref_l, fl_gt)
        bm_fl = mr & rvr & wref_fv
        if int(bm_fl.sum()) >= 20:
            ref_gtflow_stereo_l1s.append(float(np.abs(wref_fl[bm_fl].astype(np.float32) - ref_r[bm_fl].astype(np.float32)).mean()))

    gt_stereo_baseline = {
        "clean_gt_plane_stereo_l1_p50": round(float(np.median(ref_plane_stereo_l1s)), 3),
        "clean_gt_plane_stereo_l1_mean": round(float(np.mean(ref_plane_stereo_l1s)), 3),
        "clean_gt_dis_flow_stereo_l1_p50": round(float(np.median(ref_gtflow_stereo_l1s)), 3),
        "clean_gt_dis_flow_stereo_l1_mean": round(float(np.mean(ref_gtflow_stereo_l1s)), 3),
    }
    print("Clean GT natural stereo baseline:", gt_stereo_baseline, flush=True)

    # ---- Ground-Truth SVG FAR / FRR Analysis on RMM4 No-Prescan Real Observations ----
    print("Auditing RMM4 real-observation contamination and SVG FAR/FRR against clean GT...", flush=True)
    svg_gt_stats = {}
    for thresh_err in (20.0, 25.0, 30.0):
        # Evaluate both Offline SVG (tau=14, r=0.80) and Live SVG (tau=24, r=0.55)
        for cfg_name, tau_c, r_c in (("offline_svg_14_080", 14.0, 0.80), ("live_svg_24_055", 24.0, 0.55)):
            tp = fp = tn = fn = 0  # Positive = CONTAMINATED pixel (e_gt > thresh_err) -> should be REJECTED
            acc_psnrs, rej_psnrs = [], []
            for i in range(n):
                ml, mr = pack["mask_l"][i], pack["mask_r"][i]
                rvl, rvr = pack["ref_val_l"][i], pack["ref_val_r"][i]
                obs_l_in = pack["np_obs_l"][i] & ml
                obs_r_in = pack["np_obs_r"][i] & mr
                if not np.any(obs_l_in & rvl):
                    continue
                _, _, obs_l_out, obs_r_out, _ = apply_coherent_svg_np(
                    pack["orig_l"][i], pack["orig_r"][i],
                    pack["np_base_l"][i], pack["np_base_r"][i],
                    obs_l_in, obs_r_in, ml, mr,
                    pack["cfw_l"][i], pack["intr_l"][i], pack["cfw_r"][i], pack["intr_r"][i],
                    pts_ls[i], pval_ls[i], pts_rs[i], pval_rs[i],
                    tau=tau_c, r_min=r_c,
                )
                # Evaluate on left eye GT-valid observed pixels
                eval_px = obs_l_in & rvl
                gt_err = np.abs(pack["np_base_l"][i].astype(np.float32) - pack["ref_l"][i].astype(np.float32)).mean(axis=2)
                is_contam = gt_err > thresh_err
                is_rej = eval_px & (~obs_l_out)
                is_acc = eval_px & obs_l_out
                tp += int(np.count_nonzero(is_rej & is_contam))
                fp += int(np.count_nonzero(is_rej & (~is_contam)))
                fn += int(np.count_nonzero(is_acc & is_contam))
                tn += int(np.count_nonzero(is_acc & (~is_contam)))
                if np.any(is_acc):
                    p_a = psnr_np(pack["ref_l"][i], pack["np_base_l"][i], is_acc)
                    if p_a is not None:
                        acc_psnrs.append(p_a)
                if np.any(is_rej):
                    p_r = psnr_np(pack["ref_l"][i], pack["np_base_l"][i], is_rej)
                    if p_r is not None:
                        rej_psnrs.append(p_r)
            total_acc = tn + fn
            total_clean = tn + fp
            total_contam = tp + fn
            svg_gt_stats[f"{cfg_name}_errgt{int(thresh_err)}"] = {
                "total_obs_eval_px": tp + fp + tn + fn,
                "true_contam_px_pct": round(100.0 * total_contam / max(1, tp + fp + tn + fn), 2),
                "contam_recall_pct": round(100.0 * tp / max(1, total_contam), 2),
                "FAR_wrong_among_accepted_pct": round(100.0 * fn / max(1, total_acc), 2),
                "FRR_rejected_among_clean_pct": round(100.0 * fp / max(1, total_clean), 2),
                "accepted_obs_psnr_p50": round(float(np.median(acc_psnrs)), 2) if acc_psnrs else None,
                "rejected_obs_psnr_p50": round(float(np.median(rej_psnrs)), 2) if rej_psnrs else None,
            }

    # ---- Run all 8 ablation variants ----
    variants = [
        ("pure_migan_2eye", dict(use_obs=False, proto="np", use_svg=False, use_cache=False, stereo_warp=False)),
        ("stereo_only_migan", dict(use_obs=False, proto="np", use_svg=False, use_cache=False, stereo_warp=True)),
        ("stereo_only_migan_cache", dict(use_obs=False, proto="np", use_svg=False, use_cache=True, stereo_warp=True)),
        ("veridr_no_svg_no_cache", dict(use_obs=True, proto="np", use_svg=False, use_cache=False, stereo_warp=True)),
        ("veridr_cache_only", dict(use_obs=True, proto="np", use_svg=False, use_cache=True, stereo_warp=True)),
        ("veridr_svg_only", dict(use_obs=True, proto="np", use_svg=True, use_cache=False, stereo_warp=True)),
        ("veridr_full", dict(use_obs=True, proto="np", use_svg=True, use_cache=True, stereo_warp=True)),
        ("veridr_full_prescan", dict(use_obs=True, proto="fp", use_svg=False, use_cache=True, stereo_warp=True)),
    ]

    all_variant_rows = {}
    all_summaries = {}

    for vname, cfg in variants:
        rows = []
        prev_l = prev_cfw = prev_intr = None
        fb_cache = None  # (img_l, cfw_l, intr_l, wfc_l, valid_mask_l, age)
        calls = 0

        for i in range(n):
            orig_l, orig_r = pack["orig_l"][i], pack["orig_r"][i]
            ml, mr = pack["mask_l"][i], pack["mask_r"][i]
            cfw_l, intr_l, wfc_l = pack["cfw_l"][i], pack["intr_l"][i], pack["wfc_l"][i]
            cfw_r, intr_r = pack["cfw_r"][i], pack["intr_r"][i]

            t0 = time.perf_counter()
            if not cfg["use_obs"]:
                obs_l = np.zeros_like(ml)
                obs_r = np.zeros_like(mr)
                base_l, base_r = orig_l.copy(), orig_r.copy()
            else:
                proto = cfg["proto"]
                base_l = pack[f"{proto}_base_l"][i].copy()
                base_r = pack[f"{proto}_base_r"][i].copy()
                obs_l = (pack[f"{proto}_obs_l"][i] & ml).copy()
                obs_r = (pack[f"{proto}_obs_r"][i] & mr).copy()
                if cfg["use_svg"]:
                    base_l, base_r, obs_l, obs_r, _ = apply_coherent_svg_np(
                        orig_l, orig_r, base_l, base_r, obs_l, obs_r, ml, mr,
                        cfw_l, intr_l, cfw_r, intr_r, pts_ls[i], pval_ls[i], pts_rs[i], pval_rs[i],
                        tau=14.0, r_min=0.80,
                    )

            gap_l = ml & (~obs_l)
            gap_r = mr & (~obs_r)
            ms_neural = 0.0

            if not cfg["stereo_warp"]:
                out_l, ms_l = migan.inpaint_bgr(orig_l, ml)
                out_r, ms_r = migan.inpaint_bgr(orig_r, mr)
                ms_neural = ms_l + ms_r
                calls += 2
            elif not np.any(gap_l) and not np.any(gap_r):
                out_l, out_r = base_l, base_r
                fb_cache = None
            else:
                out_l = base_l.copy()
                if np.any(gap_l):
                    reused = False
                    if cfg["use_cache"] and fb_cache is not None and fb_cache[5] < 8:
                        pose_shift = float(np.linalg.norm(wfc_l[:3, 3] - fb_cache[3][:3, 3]))
                        if pose_shift < 0.04:
                            w_fb, w_val = warp_between_views_np(fb_cache[0], fb_cache[1], fb_cache[2], pts_ls[i], pval_ls[i])
                            w_msk = warp_mask_between_views_np(fb_cache[4], fb_cache[1], fb_cache[2], pts_ls[i], pval_ls[i])
                            usable = gap_l & w_val & w_msk
                            if float(usable.sum()) / max(int(gap_l.sum()), 1) >= 0.88:
                                out_l[usable] = w_fb[usable]
                                rem_g = gap_l & (~usable)
                                if np.any(rem_g):
                                    out_l = cv2.inpaint(out_l, (rem_g.astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)
                                fb_cache = (fb_cache[0], fb_cache[1], fb_cache[2], fb_cache[3], fb_cache[4], fb_cache[5] + 1)
                                reused = True
                    if not reused:
                        out_l, ms_l = migan.inpaint_bgr(base_l, gap_l)
                        ms_neural += ms_l
                        calls += 1
                        if cfg["use_cache"]:
                            fb_valid = cv2.dilate((gap_l.astype(np.uint8) * 255), np.ones((5, 5), np.uint8)) > 127
                            fb_cache = (out_l.copy(), cfw_l.copy(), intr_l.copy(), wfc_l.copy(), fb_valid, 0)
                else:
                    fb_cache = None

                out_r = base_r.copy()
                if np.any(gap_r):
                    wl, wv = warp_between_views_np(out_l, cfw_l, intr_l, pts_rs[i], pval_rs[i])
                    wfill = gap_r & wv
                    out_r[wfill] = wl[wfill]
                    sliver = gap_r & (~wv)
                    if np.any(sliver):
                        out_r = cv2.inpaint(out_r, (sliver.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)

            pair_ms = (time.perf_counter() - t0) * 1000.0

            # Metrics
            ref_l, ref_r = pack["ref_l"][i], pack["ref_r"][i]
            rvl, rvr = pack["ref_val_l"][i], pack["ref_val_r"][i]
            vl = ml & rvl
            vr = mr & rvr
            pl = psnr_np(ref_l, out_l, vl)
            pr = psnr_np(ref_r, out_r, vr)
            ll = l1_np(ref_l, out_l, vl)
            lr = l1_np(ref_r, out_r, vr)
            sl = masked_ssim_np(ref_l, out_l, vl)
            sr = masked_ssim_np(ref_r, out_r, vr)
            w_psnr = min(pl, pr) if (pl is not None and pr is not None) else None
            m_psnr = 0.5 * (pl + pr) if (pl is not None and pr is not None) else None
            io_gap = abs(pl - pr) if (pl is not None and pr is not None) else None
            bino_gt_l1 = 0.5 * (ll + lr) if (ll is not None and lr is not None) else None
            w_ssim = min(sl, sr) if (sl is not None and sr is not None) else None

            # 1. Original self-plane stereo L1
            wl_p, wv_p = warp_between_views_np(out_l, cfw_l, intr_l, pts_rs[i], pval_rs[i])
            bm_p = mr & wv_p
            valid_frac_p = float(bm_p.sum()) / max(int(mr.sum()), 1)
            self_plane_l1 = float(np.abs(wl_p[bm_p].astype(np.float32) - out_r[bm_p].astype(np.float32)).mean()) if int(bm_p.sum()) >= 20 else None

            # 2. Independent GT-flow stereo L1 (zero S_t coupling) & Disparity EPE vs clean GT
            fl_gt = gt_flows_r2l[i]
            w_indep, w_indep_v = warp_with_flow(out_l, fl_gt)
            bm_indep = vr & w_indep_v
            indep_flow_l1 = float(np.abs(w_indep[bm_indep].astype(np.float32) - out_r[bm_indep].astype(np.float32)).mean()) if int(bm_indep.sum()) >= 20 else None
            fl_out = compute_dis_flow(out_l, out_r, dis)
            epe_disp = float(np.linalg.norm(fl_out[vr] - fl_gt[vr], axis=-1).mean()) if int(vr.sum()) >= 20 else None

            # Temporal flicker (left eye)
            flick = None
            if prev_l is not None:
                wp, wpv = warp_between_views_np(prev_l, prev_cfw, prev_intr, pts_ls[i], pval_ls[i])
                fm = ml & wpv
                if int(fm.sum()) >= 20:
                    flick = float(np.abs(wp[fm].astype(np.float32) - out_l[fm].astype(np.float32)).mean())
            prev_l, prev_cfw, prev_intr = out_l, cfw_l, intr_l

            obs_cov = min(
                float(obs_l.sum()) / max(int(ml.sum()), 1),
                float(obs_r.sum()) / max(int(mr.sum()), 1),
            )
            rows.append({
                "pair_id": int(pids[i]),
                "phase": phases[i],
                "authorized": auths[i],
                "psnr": w_psnr,
                "psnr_mean_lr": m_psnr,
                "io_psnr_gap": io_gap,
                "bino_gt_l1": bino_gt_l1,
                "ssim": w_ssim,
                "obs_cov": obs_cov,
                "self_plane_l1": self_plane_l1,
                "self_plane_valid_frac": valid_frac_p,
                "indep_gtflow_l1": indep_flow_l1,
                "dis_disp_epe_px": epe_disp,
                "flick": flick,
                "ms_neural": ms_neural,
                "ms_total": pair_ms,
            })

        def agg(sub):
            def st(k, fn):
                vs = [r[k] for r in sub if r[k] is not None]
                return None if not vs else round(float(fn(vs)), 4)
            ps_list = [r["psnr"] for r in sub if r["psnr"] is not None]
            return {
                "n": len(sub),
                "psnr_p50": st("psnr", np.median),
                "psnr_mean": st("psnr", np.mean),
                "psnr_p50_block30_95ci": block_bootstrap_ci(ps_list, 30, 1500, 42, np.median),
                "psnr_mean_block30_95ci": block_bootstrap_ci(ps_list, 30, 1500, 42, np.mean),
                "ssim_p50": st("ssim", np.median),
                "ssim_mean": st("ssim", np.mean),
                "bino_gt_l1_p50": st("bino_gt_l1", np.median),
                "bino_gt_l1_mean": st("bino_gt_l1", np.mean),
                "io_psnr_gap_p50": st("io_psnr_gap", np.median),
                "io_psnr_gap_mean": st("io_psnr_gap", np.mean),
                "obs_cov_mean": st("obs_cov", np.mean),
                "self_plane_l1_p50": st("self_plane_l1", np.median),
                "self_plane_l1_mean": st("self_plane_l1", np.mean),
                "self_plane_valid_frac_mean": st("self_plane_valid_frac", np.mean),
                "indep_gtflow_l1_p50": st("indep_gtflow_l1", np.median),
                "indep_gtflow_l1_mean": st("indep_gtflow_l1", np.mean),
                "dis_disp_epe_px_p50": st("dis_disp_epe_px", np.median),
                "dis_disp_epe_px_mean": st("dis_disp_epe_px", np.mean),
                "flick_p50": st("flick", np.median),
                "flick_mean": st("flick", np.mean),
                "neural_calls_subset": int(sum(1 for r in sub if r["ms_neural"] > 0.01)) * (2 if not cfg["stereo_warp"] else 1),
                "gpu_neural_ms_mean": st("ms_neural", np.mean),
            }

        all_variant_rows[vname] = rows
        all_summaries[vname] = {
            "total_calls": calls,
            "all_621": agg(rows),
            "auth_567": agg([r for r in rows if r["authorized"]]),
            "int_54": agg([r for r in rows if not r["authorized"]]),
            "place_target": agg([r for r in rows if r["phase"] == "place_target"]),
            "hold_target": agg([r for r in rows if r["phase"] == "hold_target"]),
            "move_target_193": agg([r for r in rows if r["phase"] == "move_target"]),
            "look_away_return": agg([r for r in rows if r["phase"] == "look_away_return"]),
        }
        a = all_summaries[vname]["all_621"]
        mt = all_summaries[vname]["move_target_193"]
        print(
            f"[{vname:24s}] PSNR={a['psnr_p50']:.2f}/{a['psnr_mean']:.2f} SSIM={a['ssim_p50']:.4f} "
            f"Obs={a['obs_cov_mean']*100:5.1f}% Calls={calls:4d} "
            f"SelfL1={a['self_plane_l1_p50']:.2f}({a['self_plane_l1_mean']:.2f}) "
            f"GTFlowL1={a['indep_gtflow_l1_p50']:.2f} DispEPE={a['dis_disp_epe_px_p50']:.2f}px "
            f"IOGap={a['io_psnr_gap_p50']:.2f}dB Flick={a['flick_p50']:.3f} | Move={mt['psnr_p50']:.2f}dB",
            flush=True,
        )

    # Paired block-bootstrap comparisons for the decisive contrasts
    paired = {
        "veridr_full_vs_stereo_only_migan_cache_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in all_variant_rows["veridr_full"]],
            [r["psnr"] for r in all_variant_rows["stereo_only_migan_cache"]],
        ),
        "veridr_full_vs_stereo_only_migan_cache_move193": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in all_variant_rows["veridr_full"] if r["phase"] == "move_target"],
            [r["psnr"] for r in all_variant_rows["stereo_only_migan_cache"] if r["phase"] == "move_target"],
        ),
        "veridr_full_vs_pure_migan_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in all_variant_rows["veridr_full"]],
            [r["psnr"] for r in all_variant_rows["pure_migan_2eye"]],
        ),
        "veridr_full_vs_veridr_svg_only_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in all_variant_rows["veridr_full"]],
            [r["psnr"] for r in all_variant_rows["veridr_svg_only"]],
        ),
        "veridr_full_vs_veridr_cache_only_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in all_variant_rows["veridr_full"]],
            [r["psnr"] for r in all_variant_rows["veridr_cache_only"]],
        ),
    }

    report = {
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "clean_gt_stereo_baseline": gt_stereo_baseline,
        "svg_ground_truth_far_frr": svg_gt_stats,
        "variants": all_summaries,
        "paired_block30_comparisons": paired,
    }
    out_path = OUT_DIR / "rmm4_decisive_ablations_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SVG GROUND-TRUTH FAR / FRR ===")
    print(json.dumps(svg_gt_stats, indent=2))
    print("\n=== PAIRED BLOCK-30 BOOTSTRAP 95% CIs ===")
    print(json.dumps(paired, indent=2))
    print(f"DONE in {report['wall_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
