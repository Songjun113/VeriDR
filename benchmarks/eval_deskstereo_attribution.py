"""v7 Attribution, Write-Back, Retention-Matched Gate, and Live Bypass Audit.

Runs strictly on the exact same DeskStereo 763->621 stream, frozen masks,
MiganGpuOrt (RTX 5070 CUDA ORT), 8-frame volatile stereo fallback cache,
DIS optical flow (GT-Flow L1 & Disparity EPE), and 30-frame block bootstrap CIs:
  1. veridr_full_verify       (sanity match to Table 1 VeriDR Full)
  2. single_kf_scg_cache      (K=1 single-keyframe + SAME SCG + SAME 8-frame cache)
  3. veridr_no_hysteresis     (delta=0.00 vs 0.03: anchor switch count & flicker)
  4. veridr_no_hold           (H_max=0 vs 8: tracking-hold effect on interrupted 54 pairs)
  5. veridr_writeback_enabled (admitting synthesized fallback output into memory bank)
  6. Retention-matched (~37.1% obs) gates on identical candidate observations:
     - gate_random_matched (5-seed average)
     - gate_pose_dist_matched (smallest anchor pose distance)
     - gate_mono_border_matched (left-eye inner/outer rim L1 discontinuity, no stereo)
     - gate_scg_ours (training-free binocular SCG, tau=14, r>=80%)
     - gate_oracle_gt (ideal GT error <=25/255 upper bound)
  7. Saves Stereo-only MI-GAN + Cache visual frames for Pair 711 & Pair 760 (for Fig. 3a).
  8. Audits the 95 live d_anch<0.08m SCG-bypass pairs & 35 reappearance bursts in exp13.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from eval_deskstereo_ablations import (
    MIGAN_ONNX,
    PACK_PATH,
    MiganGpuOrt,
    apply_coherent_svg_np,
    block_bootstrap_ci,
    compute_dis_flow,
    paired_block_bootstrap_diff_ci,
    psnr_np,
    ray_plane_points_np,
    warp_between_views_np,
    warp_mask_between_views_np,
    warp_with_flow,
)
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
    render_persistence_first,
    select_reference,
    world_points,
    world_to_tile_uv,
)

OUT_DIR = ROOT / "outputs" / "deskstereo_attribution"


def eval_variant_stream(
    pack: Dict[str, np.ndarray],
    migan: MiganGpuOrt,
    pts_ls, pval_ls, pts_rs, pval_rs,
    gt_flows_r2l, dis,
    base_ls: List[np.ndarray],
    base_rs: List[np.ndarray],
    obs_ls: List[np.ndarray],
    obs_rs: List[np.ndarray],
    use_cache: bool = True,
    save_vis_prefix: str | None = None,
):
    """Run exact 8-frame cached Eq.(4) stereo MI-GAN fallback & full metrics over 621 pairs."""
    n = len(pack["pair_ids"])
    pids = pack["pair_ids"]
    phases = [str(p) for p in pack["phases"]]
    auths = [bool(a) for a in pack["authorized"]]

    rows = []
    prev_l = prev_cfw = prev_intr = None
    fb_cache = None
    calls = 0

    for i in range(n):
        orig_l, orig_r = pack["orig_l"][i], pack["orig_r"][i]
        ml, mr = pack["mask_l"][i], pack["mask_r"][i]
        cfw_l, intr_l, wfc_l = pack["cfw_l"][i], pack["intr_l"][i], pack["wfc_l"][i]

        base_l = base_ls[i].copy()
        base_r = base_rs[i].copy()
        obs_l = (obs_ls[i] & ml).copy()
        obs_r = (obs_rs[i] & mr).copy()
        gap_l = ml & (~obs_l)
        gap_r = mr & (~obs_r)

        if not np.any(gap_l) and not np.any(gap_r):
            out_l, out_r = base_l, base_r
            fb_cache = None
        else:
            out_l = base_l.copy()
            if np.any(gap_l):
                reused = False
                if use_cache and fb_cache is not None and fb_cache[5] < 8:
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
                    out_l, _ = migan.inpaint_bgr(base_l, gap_l)
                    calls += 1
                    if use_cache:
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

        if save_vis_prefix is not None and int(pids[i]) in (711, 760):
            # Pack stores RGB or BGR? Match exp10 vis convention (check vs ref_l)
            cv2.imwrite(str(OUT_DIR / f"{save_vis_prefix}_{int(pids[i])}_L.png"), out_l)
            cv2.imwrite(str(OUT_DIR / f"{save_vis_prefix}_{int(pids[i])}_R.png"), out_r)

        ref_l, ref_r = pack["ref_l"][i], pack["ref_r"][i]
        rvl, rvr = pack["ref_val_l"][i], pack["ref_val_r"][i]
        vl, vr = ml & rvl, mr & rvr
        pl = psnr_np(ref_l, out_l, vl)
        pr = psnr_np(ref_r, out_r, vr)
        w_psnr = min(pl, pr) if (pl is not None and pr is not None) else None

        wl_p, wv_p = warp_between_views_np(out_l, cfw_l, intr_l, pts_rs[i], pval_rs[i])
        bm_p = mr & wv_p
        self_l1 = float(np.abs(wl_p[bm_p].astype(np.float32) - out_r[bm_p].astype(np.float32)).mean()) if int(bm_p.sum()) >= 20 else None

        fl_gt = gt_flows_r2l[i]
        w_ind, w_ind_v = warp_with_flow(out_l, fl_gt)
        bm_ind = vr & w_ind_v
        flow_l1 = float(np.abs(w_ind[bm_ind].astype(np.float32) - out_r[bm_ind].astype(np.float32)).mean()) if int(bm_ind.sum()) >= 20 else None
        fl_out = compute_dis_flow(out_l, out_r, dis)
        epe = float(np.linalg.norm(fl_out[vr] - fl_gt[vr], axis=-1).mean()) if int(vr.sum()) >= 20 else None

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
            "pair_id": int(pids[i]), "phase": phases[i], "authorized": auths[i],
            "psnr": w_psnr, "obs_cov": obs_cov, "self_l1": self_l1,
            "flow_l1": flow_l1, "epe": epe, "flick": flick,
        })

    def agg(sub):
        def st(k, fn):
            vs = [r[k] for r in sub if r[k] is not None]
            return None if not vs else round(float(fn(vs)), 4)
        return {
            "n": len(sub),
            "psnr_p50": st("psnr", np.median),
            "psnr_mean": st("psnr", np.mean),
            "obs_pct": round(100.0 * float(np.mean([r["obs_cov"] for r in sub])), 2),
            "self_l1_p50": st("self_l1", np.median),
            "flow_l1_p50": st("flow_l1", np.median),
            "epe_p50": st("epe", np.median),
            "flick_p50": st("flick", np.median),
        }

    return {
        "calls": calls,
        "all_621": agg(rows),
        "auth_567": agg([r for r in rows if r["authorized"]]),
        "int_54": agg([r for r in rows if not r["authorized"]]),
        "move_193": agg([r for r in rows if r["phase"] == "move_target"]),
    }, rows


def run_causal_memory_variant(
    decoded_eval,
    migan: MiganGpuOrt | None,
    single_kf: bool = False,
    hysteresis: float = 0.03,
    max_hold: int = 8,
    write_back: bool = False,
    apply_scg: bool = True,
):
    """Run exact causal no-prescan memory protocol (prepare_exp10_rmm4_pack.py match)."""
    history_bank = []
    next_sid = 0
    covered_union = np.zeros((TILE_N, TILE_N), np.float32)
    prev_anchor = None
    last_valid_hybrid = None
    interruption_streak = 0
    anchor_switches = 0
    anchor_eval_frames = 0
    fb_cache = None

    out_by_pid = {}
    anchor_pose_dist_by_pid = {}

    for fr in decoded_eval:
        pid, ph = fr["pid"], fr["phase"]
        cam_l, cam_r = fr["cam_l"], fr["cam_r"]
        img_l, img_r = fr["img_l"], fr["img_r"]
        ml_u8, mr_u8 = fr["ml_u8"], fr["mr_u8"]
        ml, mr = ml_u8 > 0, mr_u8 > 0
        geom, demand_tiles = fr["geom"], fr["demand_tiles"]
        track_auth = fr["auth"]
        originals = {"left": img_l, "right": img_r}
        masks = {"left": ml_u8, "right": mr_u8}
        cams = {"left": cam_l, "right": cam_r}

        # Standard raw admission (before render) when write_back=False
        if (not write_back) and (pid - 255) % 6 == 0:
            entry = make_source_entry(next_sid, pid, ph, cam_l, cam_r, img_l, img_r, ml, mr)
            new_tiles = int(np.count_nonzero((entry["tile_cov"] >= 0.80) & (covered_union < 0.80)))
            if len(history_bank) < 4 or new_tiles >= 2 or (pid - 255) % 24 == 0:
                history_bank.append(entry)
                covered_union = np.maximum(covered_union, entry["tile_cov"])
                next_sid += 1

        # Select resident pool (K=1 for Single-Keyframe vs K=4 for Persistence-First Handoff)
        k_cap = 1 if single_kf else HISTORY_BUDGET
        pool = []
        if history_bank and np.any(demand_tiles):
            rem = demand_tiles.copy()
            used = set()
            for _ in range(min(k_cap, len(history_bank))):
                best_s, best_key = None, None
                for s in history_bank:
                    sid = s["source_id"]
                    if sid in used:
                        continue
                    gain = int(np.count_nonzero(rem & (s["tile_cov"] >= 0.80)))
                    tot_cov = float(np.mean(s["tile_cov"][demand_tiles]))
                    t_m, r_d = pose_distance(cam_l["world_from_camera"], s["pose_left"])
                    key = (-gain, -tot_cov, t_m + 0.01 * r_d, sid)
                    if best_key is None or key < best_key:
                        best_key, best_s = key, s
                if best_s is None:
                    break
                pool.append(best_s)
                used.add(best_s["source_id"])
                rem &= ~(best_s["tile_cov"] >= 0.80)
        elif history_bank:
            pool = history_bank[-k_cap:]

        projs = project_pool(masks, cams, geom, pool) if pool else {}

        cur_pose_dist = 9.99
        if projs and track_auth:
            def anchor_cost(sid: int) -> float:
                c = min(projs[sid]["eyes"]["left"]["coverage"], projs[sid]["eyes"]["right"]["coverage"])
                p = max(projs[sid]["eyes"]["left"]["pose_score"], projs[sid]["eyes"]["right"]["pose_score"])
                return 2.0 * (1.0 - c) + min(p, 0.5)

            best_anchor = min(projs, key=lambda s: (anchor_cost(s), s))
            anchor = best_anchor
            if prev_anchor in projs and anchor_cost(prev_anchor) <= anchor_cost(best_anchor) + hysteresis:
                anchor = prev_anchor
            anchor_eval_frames += 1
            if prev_anchor is not None and anchor != prev_anchor:
                anchor_switches += 1
            prev_anchor = anchor
            cur_pose_dist = max(projs[anchor]["eyes"]["left"]["pose_score"], projs[anchor]["eyes"]["right"]["pose_score"])

            if single_kf:
                # Render ONLY the single chosen anchor (no complementary handoff)
                b_l, b_r = img_l.copy(), img_r.copy()
                v_l = projs[anchor]["eyes"]["left"]["valid"] & ml
                v_r = projs[anchor]["eyes"]["right"]["valid"] & mr
                b_l[v_l] = projs[anchor]["eyes"]["left"]["colour"][v_l]
                b_r[v_r] = projs[anchor]["eyes"]["right"]["colour"][v_r]
                base_outs = {"left": b_l, "right": b_r}
                base_obs = {"left": v_l, "right": v_r}
            else:
                base_outs, base_obs, _ = render_persistence_first(originals, masks, projs, anchor)
            interruption_streak = 0
            last_valid_hybrid = {"pool": list(pool), "anchor": anchor}
        else:
            interruption_streak += 1
            if max_hold > 0 and last_valid_hybrid is not None and interruption_streak <= max_hold:
                h_projs = project_pool(masks, cams, geom, last_valid_hybrid["pool"])
                h_anchor = last_valid_hybrid["anchor"] if last_valid_hybrid["anchor"] in h_projs else next(iter(h_projs))
                cur_pose_dist = max(h_projs[h_anchor]["eyes"]["left"]["pose_score"], h_projs[h_anchor]["eyes"]["right"]["pose_score"])
                if single_kf:
                    b_l, b_r = img_l.copy(), img_r.copy()
                    v_l = h_projs[h_anchor]["eyes"]["left"]["valid"] & ml
                    v_r = h_projs[h_anchor]["eyes"]["right"]["valid"] & mr
                    b_l[v_l] = h_projs[h_anchor]["eyes"]["left"]["colour"][v_l]
                    b_r[v_r] = h_projs[h_anchor]["eyes"]["right"]["colour"][v_r]
                    base_outs = {"left": b_l, "right": b_r}
                    base_obs = {"left": v_l, "right": v_r}
                else:
                    base_outs, base_obs, _ = render_persistence_first(originals, masks, h_projs, h_anchor)
            else:
                base_outs = {e: originals[e].copy() for e in ("left", "right")}
                base_obs = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}

        bl, br = base_outs["left"], base_outs["right"]
        ol, or_ = base_obs["left"] & ml, base_obs["right"] & mr
        cfw_l, intr_l, wfc_l = cam_l["cfw_mat"], np.asarray(cam_l["intrinsics"], np.float64), cam_l["world_from_camera"]
        cfw_r, intr_r = cam_r["cfw_mat"], np.asarray(cam_r["intrinsics"], np.float64)
        pts_l, pval_l = geom["left"][0], geom["left"][1]
        pts_r, pval_r = geom["right"][0], geom["right"][1]

        if apply_scg:
            bl, br, ol, or_, _ = apply_coherent_svg_np(
                img_l, img_r, bl, br, ol, or_, ml, mr,
                cfw_l, intr_l, cfw_r, intr_r, pts_l, pval_l, pts_r, pval_r,
                tau=14.0, r_min=0.80,
            )

        out_by_pid[pid] = (bl, br, ol, or_)
        anchor_pose_dist_by_pid[pid] = cur_pose_dist

        # If write_back=True: synthesize current frame via cached stereo MI-GAN and admit
        # the FULL completed image (zeros exclusion mask -> synthesized pixels written back!)
        if write_back:
            assert migan is not None
            gap_l = ml & (~ol)
            gap_r = mr & (~or_)
            if not np.any(gap_l) and not np.any(gap_r):
                out_l, out_r = bl, br
                fb_cache = None
            else:
                out_l = bl.copy()
                if np.any(gap_l):
                    reused = False
                    if fb_cache is not None and fb_cache[5] < 8:
                        if float(np.linalg.norm(wfc_l[:3, 3] - fb_cache[3][:3, 3])) < 0.04:
                            w_fb, w_val = warp_between_views_np(fb_cache[0], fb_cache[1], fb_cache[2], pts_l, pval_l)
                            w_msk = warp_mask_between_views_np(fb_cache[4], fb_cache[1], fb_cache[2], pts_l, pval_l)
                            usable = gap_l & w_val & w_msk
                            if float(usable.sum()) / max(int(gap_l.sum()), 1) >= 0.88:
                                out_l[usable] = w_fb[usable]
                                rem_g = gap_l & (~usable)
                                if np.any(rem_g):
                                    out_l = cv2.inpaint(out_l, (rem_g.astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)
                                fb_cache = (fb_cache[0], fb_cache[1], fb_cache[2], fb_cache[3], fb_cache[4], fb_cache[5] + 1)
                                reused = True
                    if not reused:
                        out_l, _ = migan.inpaint_bgr(bl, gap_l)
                        fb_valid = cv2.dilate((gap_l.astype(np.uint8) * 255), np.ones((5, 5), np.uint8)) > 127
                        fb_cache = (out_l.copy(), cfw_l.copy(), intr_l.copy(), wfc_l.copy(), fb_valid, 0)
                else:
                    fb_cache = None
                out_r = br.copy()
                if np.any(gap_r):
                    wl, wv = warp_between_views_np(out_l, cfw_l, intr_l, pts_r, pval_r)
                    wfill = gap_r & wv
                    out_r[wfill] = wl[wfill]
                    sliver = gap_r & (~wv)
                    if np.any(sliver):
                        out_r = cv2.inpaint(out_r, (sliver.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)

            if (pid - 255) % 6 == 0:
                z = np.zeros(img_l.shape[:2], bool)
                # Write synthesized output into history bank as if fully observed!
                entry = make_source_entry(next_sid, pid, ph, cam_l, cam_r, out_l, out_r, z, z)
                new_tiles = int(np.count_nonzero((entry["tile_cov"] >= 0.80) & (covered_union < 0.80)))
                if len(history_bank) < 4 or new_tiles >= 2 or (pid - 255) % 24 == 0:
                    history_bank.append(entry)
                    covered_union = np.maximum(covered_union, entry["tile_cov"])
                    next_sid += 1

    return out_by_pid, anchor_pose_dist_by_pid, {
        "anchor_switches": anchor_switches,
        "anchor_eval_frames": anchor_eval_frames,
        "anchor_switch_pct": round(100.0 * anchor_switches / max(anchor_eval_frames, 1), 2),
    }


def mono_border_score(orig_l: np.ndarray, base_l: np.ndarray, obs_l: np.ndarray, ml: np.ndarray) -> float:
    """Monocular left-eye seam discontinuity: L1 between observed inner border and adjacent live outer ring."""
    if int(obs_l.sum()) < 20:
        return 999.0
    k5 = np.ones((5, 5), np.uint8)
    obs_u8 = obs_l.astype(np.uint8)
    inner_rim = obs_l & (cv2.erode(obs_u8, k5) == 0)
    outer_ring = (cv2.dilate(ml.astype(np.uint8), k5) > 0) & (~ml)
    if int(inner_rim.sum()) < 10 or int(outer_ring.sum()) < 10:
        return 999.0
    # Local 5x5 average outside mask evaluated on inner_rim pixels
    out_f = outer_ring.astype(np.float32)
    num = cv2.boxFilter(orig_l.astype(np.float32) * out_f[..., None], -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT)
    den = cv2.boxFilter(out_f, -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT)
    valid_rim = inner_rim & (den > 1e-4)
    if int(valid_rim.sum()) < 10:
        return 999.0
    outer_local = num[valid_rim] / den[valid_rim][..., None]
    inner_vals = base_l[valid_rim].astype(np.float32)
    return float(np.abs(inner_vals - outer_local).mean())


def audit_live_bypass_and_bursts() -> dict:
    """Audit the 95 live d_anch<0.08m SCG-bypass pairs and clarify 35-burst denominator."""
    sess = ROOT / "experiments" / "exp13_live_demo" / "sessions" / "20261216_195419"
    metrics_path = sess / "metrics.jsonl"
    stage1_excl = json.loads((OUT_DIR / "stage1_excluded_ticks_and_recovery.json").read_text(encoding="utf-8"))

    by_step = Counter()
    r_vals = []
    d_vals = []
    bypass_frames = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "frame":
                continue
            if not rec.get("target_present", False):
                continue
            ov = rec.get("svg_overlap_px", rec.get("svg_ov", 0))
            ratio = rec.get("svg_pass_ratio", rec.get("svg_ratio", None))
            adist = rec.get("anchor_dist_m", rec.get("svg_anchor_dist_m", None))
            passed = rec.get("svg_passed", True)
            if ov is not None and ov >= 16 and ratio is not None and ratio < 0.55 and passed:
                step = rec.get("eval_step", rec.get("step", "unknown"))
                by_step[step] += 1
                r_vals.append(float(ratio))
                if adist is not None:
                    d_vals.append(float(adist))
                bypass_frames.append({
                    "frame_id": rec.get("frame_id"),
                    "step": step,
                    "ratio": round(float(ratio), 4),
                    "anchor_dist_m": None if adist is None else round(float(adist), 4),
                })

    # Inspect keys if 0 matched (defensive fallback on exact key names)
    if len(bypass_frames) == 0:
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("type") == "frame" and rec.get("target_present"):
                    sample_keys = [k for k in rec.keys() if "svg" in k.lower() or "anch" in k.lower() or "step" in k.lower() or "dist" in k.lower()]
                    return {"note": "key_inspection", "sample_keys": sample_keys, "burst_audit": stage1_excl.get("reappearance_bursts", {})}

    return {
        "n_bypass": len(bypass_frames),
        "by_step": dict(by_step),
        "r_lt_50_count": sum(1 for x in r_vals if x < 0.50),
        "r_p50": round(float(np.median(r_vals)), 4) if r_vals else None,
        "r_min": round(float(min(r_vals)), 4) if r_vals else None,
        "d_p50_m": round(float(np.median(d_vals)), 4) if d_vals else None,
        "burst_audit_summary": {
            k: v for k, v in stage1_excl.items()
            if "burst" in k.lower() or "reappear" in k.lower() or "excl" in k.lower()
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading exp10_rmm4_621_pack.npz...", flush=True)
    with np.load(PACK_PATH, allow_pickle=True) as pack_f:
        pack = {k: pack_f[k] for k in pack_f.files}
    pids = pack["pair_ids"]
    n = len(pids)
    h, w = pack["orig_l"].shape[1:3]

    migan = MiganGpuOrt(MIGAN_ONNX)
    for _ in range(10):
        _ = migan.inpaint_bgr(pack["orig_l"][100], pack["mask_l"][100])

    print("Precomputing plane intersections & DIS clean-GT flows...", flush=True)
    pts_ls, pval_ls, pts_rs, pval_rs, gt_flows_r2l = [], [], [], [], []
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for i in range(n):
        pl, pvl = ray_plane_points_np(pack["wfc_l"][i], pack["intr_l"][i], h, w)
        pr, pvr = ray_plane_points_np(pack["wfc_r"][i], pack["intr_r"][i], h, w)
        pts_ls.append(pl); pval_ls.append(pvl)
        pts_rs.append(pr); pval_rs.append(pvr)
        gt_flows_r2l.append(compute_dis_flow(pack["ref_l"][i], pack["ref_r"][i], dis))

    # ---- 0. Save Stereo-only MI-GAN + Cache visual frames for Pair 711 & 760 ----
    print("Running Stereo-only MI-GAN + Cache (saving Pair 711 & 760 visuals)...", flush=True)
    z_l = [np.zeros_like(pack["mask_l"][i]) for i in range(n)]
    z_r = [np.zeros_like(pack["mask_r"][i]) for i in range(n)]
    stereo_cache_sum, stereo_cache_rows = eval_variant_stream(
        pack, migan, pts_ls, pval_ls, pts_rs, pval_rs, gt_flows_r2l, dis,
        [pack["orig_l"][i] for i in range(n)], [pack["orig_r"][i] for i in range(n)],
        z_l, z_r, use_cache=True, save_vis_prefix="vis_stereo_migan_cache",
    )

    # ---- 1. Decode full 763-frame RMM4 stream for exact causal memory variants ----
    print("Decoding full RMM4 stream for causal K=1, Write-Back, Hysteresis, Hold ablations...", flush=True)
    desk_root = Path(os.environ.get("VERIDR_DATA_DIR", str(ROOT / "data"))) / "deskstereo"
    rmm4_dir = desk_root / "capture"
    mask_root = desk_root / "masks"
    report_path = desk_root / "cleanplate_report.json"
    report_rows = {int(r["pair_id"]): r for r in json.loads(report_path.read_text(encoding="utf-8"))["rows"]}

    decoded_eval = []
    for pkt in sorted(rmm4_dir.glob("*.rmm4")):
        req, lj, rj = decode_request(pkt.read_bytes())
        pid = int(req["pair_id"])
        ph = req.get("capture_phase", "")
        if ph not in EVAL_PHASES:
            continue
        cam_l, cam_r = parse_camera_meta(req, "left"), parse_camera_meta(req, "right")
        img_l, img_r = decode_jpeg(lj), decode_jpeg(rj)
        idx = pid - 255
        ml_u8 = cv2.imread(str(mask_root / "left" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE)
        mr_u8 = cv2.imread(str(mask_root / "right" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE)
        geom = {}
        demand_tiles = np.zeros((TILE_N, TILE_N), bool)
        for eye, cam, m_u8 in (("left", cam_l, ml_u8), ("right", cam_r, mr_u8)):
            pts, pvalid = world_points(cam, RMM4_SURFACE, img_l.shape[:2])
            ty, tx, in_b = world_to_tile_uv(pts, RMM4_SURFACE)
            geom[eye] = (pts, pvalid, ty, tx, in_b)
            sel = (m_u8 > 0) & pvalid & in_b
            demand_tiles[ty[sel], tx[sel]] = True
        decoded_eval.append({
            "pid": pid, "phase": ph, "auth": bool(report_rows.get(pid, {}).get("replacement_safe", False)),
            "cam_l": cam_l, "cam_r": cam_r, "img_l": img_l, "img_r": img_r,
            "ml_u8": ml_u8, "mr_u8": mr_u8, "geom": geom, "demand_tiles": demand_tiles,
        })

    results = {"stereo_only_migan_cache_check": stereo_cache_sum}
    rows_store = {"stereo_only_migan_cache": stereo_cache_rows}

    causal_specs = [
        ("veridr_full_verify", dict(single_kf=False, hysteresis=0.03, max_hold=8, write_back=False, apply_scg=True)),
        ("single_kf_scg_cache", dict(single_kf=True, hysteresis=0.03, max_hold=8, write_back=False, apply_scg=True)),
        ("veridr_no_hysteresis", dict(single_kf=False, hysteresis=0.00, max_hold=8, write_back=False, apply_scg=True)),
        ("veridr_no_hold", dict(single_kf=False, hysteresis=0.03, max_hold=0, write_back=False, apply_scg=True)),
        ("veridr_writeback_enabled", dict(single_kf=False, hysteresis=0.03, max_hold=8, write_back=True, apply_scg=True)),
        ("veridr_writeback_no_scg", dict(single_kf=False, hysteresis=0.03, max_hold=8, write_back=True, apply_scg=False)),
    ]

    anchor_dists_full = None
    for name, ccfg in causal_specs:
        print(f"Running causal variant: {name}...", flush=True)
        out_map, adist_map, switch_meta = run_causal_memory_variant(
            decoded_eval, migan=migan if ccfg["write_back"] else None, **ccfg
        )
        if name == "veridr_full_verify":
            anchor_dists_full = [adist_map[int(p)] for p in pids]
        bls = [out_map[int(p)][0] for p in pids]
        brs = [out_map[int(p)][1] for p in pids]
        ols = [out_map[int(p)][2] for p in pids]
        ors = [out_map[int(p)][3] for p in pids]
        summ, rlist = eval_variant_stream(
            pack, migan, pts_ls, pval_ls, pts_rs, pval_rs, gt_flows_r2l, dis,
            bls, brs, ols, ors, use_cache=True,
        )
        summ["switch_meta"] = switch_meta
        results[name] = summ
        rows_store[name] = rlist
        a, mv, it = summ["all_621"], summ["move_193"], summ["int_54"]
        print(
            f"  [{name:26s}] P50/Avg={a['psnr_p50']:.2f}/{a['psnr_mean']:.2f} Move={mv['psnr_p50']:.2f} "
            f"Int54={it['psnr_p50']:.2f} Obs={a['obs_pct']:5.1f}% FlowL1={a['flow_l1_p50']:.2f} "
            f"EPE={a['epe_p50']:.2f}px Flick={a['flick_p50']:.3f} Calls={summ['calls']} Sw={switch_meta['anchor_switches']}",
            flush=True,
        )

    # ---- 2. Retention-matched (~37.1% Obs) Gate Controls on identical candidate observations ----
    print("Running retention-matched (~37.1% obs) gate controls...", flush=True)
    target_obs_pct = results["veridr_full_verify"]["all_621"]["obs_pct"]

    # Precompute per-frame raw candidate observation coverage & scores
    cand_covs = np.array([
        min(
            float((pack["np_obs_l"][i] & pack["mask_l"][i]).sum()) / max(int(pack["mask_l"][i].sum()), 1),
            float((pack["np_obs_r"][i] & pack["mask_r"][i]).sum()) / max(int(pack["mask_r"][i].sum()), 1),
        )
        for i in range(n)
    ])
    mono_scores = np.array([
        mono_border_score(pack["orig_l"][i], pack["np_base_l"][i], pack["np_obs_l"][i] & pack["mask_l"][i], pack["mask_l"][i])
        for i in range(n)
    ])
    pose_scores = np.asarray(anchor_dists_full, dtype=np.float64)

    def select_frames_to_match_cov(scores_asc: np.ndarray, target_pct: float) -> np.ndarray:
        """Keep lowest-scoring frames (with cov>0) until mean obs_cov matches target_pct."""
        order = np.argsort(scores_asc)
        keep = np.zeros(n, dtype=bool)
        acc = 0.0
        target_sum = (target_pct / 100.0) * n
        for idx in order:
            if cand_covs[idx] <= 1e-6:
                continue
            if acc + cand_covs[idx] <= target_sum + 0.5 * cand_covs[idx]:
                keep[idx] = True
                acc += cand_covs[idx]
            if acc >= target_sum:
                break
        return keep

    def run_frame_mask_gate(keep_mask: np.ndarray, tag: str):
        bls, brs, ols, ors = [], [], [], []
        contam_acc = total_acc = 0
        for i in range(n):
            ml, mr = pack["mask_l"][i], pack["mask_r"][i]
            rvl = pack["ref_val_l"][i]
            if keep_mask[i]:
                bl = pack["np_base_l"][i]
                br = pack["np_base_r"][i]
                ol = pack["np_obs_l"][i] & ml
                or_ = pack["np_obs_r"][i] & mr
                ev = ol & rvl
                if np.any(ev):
                    gt_err = np.abs(bl.astype(np.float32) - pack["ref_l"][i].astype(np.float32)).mean(axis=2)
                    contam_acc += int(np.count_nonzero(ev & (gt_err > 25.0)))
                    total_acc += int(np.count_nonzero(ev))
            else:
                bl, br = pack["orig_l"][i], pack["orig_r"][i]
                ol = np.zeros_like(ml)
                or_ = np.zeros_like(mr)
            bls.append(bl); brs.append(br); ols.append(ol); ors.append(or_)
        summ, rlist = eval_variant_stream(
            pack, migan, pts_ls, pval_ls, pts_rs, pval_rs, gt_flows_r2l, dis,
            bls, brs, ols, ors, use_cache=True,
        )
        summ["accepted_px_contam_pct"] = round(100.0 * contam_acc / max(total_acc, 1), 2)
        return summ, rlist

    # 2a. Pose-distance retention-matched gate
    keep_pose = select_frames_to_match_cov(pose_scores, target_obs_pct)
    results["gate_pose_dist_matched"], rows_store["gate_pose_dist_matched"] = run_frame_mask_gate(keep_pose, "pose")

    # 2b. Monocular border-ring L1 retention-matched gate
    keep_mono = select_frames_to_match_cov(mono_scores, target_obs_pct)
    results["gate_mono_border_matched"], rows_store["gate_mono_border_matched"] = run_frame_mask_gate(keep_mono, "mono")

    # 2c. Random retention-matched gate (5-seed average)
    rand_sums = []
    for seed in (11, 22, 33, 44, 55):
        rng = np.random.default_rng(seed)
        rscores = rng.random(n)
        keep_r = select_frames_to_match_cov(rscores, target_obs_pct)
        rs, rlist = run_frame_mask_gate(keep_r, f"rand_{seed}")
        rand_sums.append(rs)
        if seed == 11:
            rows_store["gate_random_seed11"] = rlist
    results["gate_random_matched_5seed"] = {
        "calls_mean": round(float(np.mean([x["calls"] for x in rand_sums])), 1),
        "accepted_px_contam_pct_mean": round(float(np.mean([x["accepted_px_contam_pct"] for x in rand_sums])), 2),
        "all_621": {
            k: round(float(np.mean([x["all_621"][k] for x in rand_sums])), 4)
            for k in ("psnr_p50", "psnr_mean", "obs_pct", "flow_l1_p50", "epe_p50", "flick_p50")
        },
        "move_193": {
            k: round(float(np.mean([x["move_193"][k] for x in rand_sums])), 4)
            for k in ("psnr_p50", "psnr_mean", "obs_pct", "epe_p50")
        },
    }

    # 2d. Oracle GT pixel gate (ideal upper bound: reject GT err > 25/255)
    bls_o, brs_o, ols_o, ors_o = [], [], [], []
    for i in range(n):
        ml, mr = pack["mask_l"][i], pack["mask_r"][i]
        bl, br = pack["np_base_l"][i].copy(), pack["np_base_r"][i].copy()
        ol = (pack["np_obs_l"][i] & ml).copy()
        or_ = (pack["np_obs_r"][i] & mr).copy()
        err_l = np.abs(bl.astype(np.float32) - pack["ref_l"][i].astype(np.float32)).mean(axis=2)
        err_r = np.abs(br.astype(np.float32) - pack["ref_r"][i].astype(np.float32)).mean(axis=2)
        bad_l = ol & pack["ref_val_l"][i] & (err_l > 25.0)
        bad_r = or_ & pack["ref_val_r"][i] & (err_r > 25.0)
        ol[bad_l] = False; bl[bad_l] = pack["orig_l"][i][bad_l]
        or_[bad_r] = False; br[bad_r] = pack["orig_r"][i][bad_r]
        bls_o.append(bl); brs_o.append(br); ols_o.append(ol); ors_o.append(or_)
    results["gate_oracle_gt"], rows_store["gate_oracle_gt"] = eval_variant_stream(
        pack, migan, pts_ls, pval_ls, pts_rs, pval_rs, gt_flows_r2l, dis,
        bls_o, brs_o, ols_o, ors_o, use_cache=True,
    )

    for gname in ("gate_pose_dist_matched", "gate_mono_border_matched", "gate_oracle_gt"):
        g = results[gname]
        a, mv = g["all_621"], g["move_193"]
        print(
            f"  [{gname:26s}] P50/Avg={a['psnr_p50']:.2f}/{a['psnr_mean']:.2f} Move={mv['psnr_p50']:.2f} "
            f"Obs={a['obs_pct']:5.1f}% ContamAcc={g.get('accepted_px_contam_pct', 0.0):5.2f}% "
            f"FlowL1={a['flow_l1_p50']:.2f} EPE={a['epe_p50']:.2f}px Flick={a['flick_p50']:.3f} Calls={g['calls']}",
            flush=True,
        )
    gr = results["gate_random_matched_5seed"]
    print(
        f"  [{'gate_random_matched_5seed':26s}] P50/Avg={gr['all_621']['psnr_p50']:.2f}/{gr['all_621']['psnr_mean']:.2f} "
        f"Move={gr['move_193']['psnr_p50']:.2f} Obs={gr['all_621']['obs_pct']:5.1f}% "
        f"ContamAcc={gr['accepted_px_contam_pct_mean']:5.2f}% EPE={gr['all_621']['epe_p50']:.2f}px Flick={gr['all_621']['flick_p50']:.3f} Calls={gr['calls_mean']}",
        flush=True,
    )

    # Paired 30-frame block bootstrap comparisons
    paired = {
        "veridr_full_vs_single_kf_scg_cache_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"]],
            [r["psnr"] for r in rows_store["single_kf_scg_cache"]],
        ),
        "veridr_full_vs_single_kf_scg_cache_move193": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"] if r["phase"] == "move_target"],
            [r["psnr"] for r in rows_store["single_kf_scg_cache"] if r["phase"] == "move_target"],
        ),
        "veridr_full_vs_writeback_enabled_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"]],
            [r["psnr"] for r in rows_store["veridr_writeback_enabled"]],
        ),
        "veridr_full_vs_writeback_enabled_move193": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"] if r["phase"] == "move_target"],
            [r["psnr"] for r in rows_store["veridr_writeback_enabled"] if r["phase"] == "move_target"],
        ),
        "veridr_full_vs_mono_border_matched_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"]],
            [r["psnr"] for r in rows_store["gate_mono_border_matched"]],
        ),
        "veridr_full_vs_pose_dist_matched_all621": paired_block_bootstrap_diff_ci(
            [r["psnr"] for r in rows_store["veridr_full_verify"]],
            [r["psnr"] for r in rows_store["gate_pose_dist_matched"]],
        ),
    }

    live_audit = audit_live_bypass_and_bursts()

    report = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "variants": results,
        "paired_block30_comparisons": paired,
        "live_bypass_and_burst_audit": live_audit,
    }
    out_path = OUT_DIR / "v7_attribution_ablations_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PAIRED BLOCK-30 CIs ===")
    print(json.dumps(paired, indent=2))
    print("\n=== LIVE BYPASS & BURST AUDIT ===")
    print(json.dumps(live_audit, indent=2))
    print(f"DONE in {report['wall_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
