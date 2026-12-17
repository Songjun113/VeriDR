"""Exp09: General Non-Planar 3D Indoor Binocular DR on 4 DynamicReplica Stereo Sequences (no_prescan, MI-GAN ONNX)."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
DR_ROOT = Path(os.environ.get("DYNAMIC_REPLICA_ROOT", str(REPO_ROOT / "data" / "dynamic_replica")))
MODEL_PATH = Path(os.environ.get("VERIDR_MIGAN_ONNX", str(REPO_ROOT / "weights" / "migan_core.onnx")))
OUT_DIR = REPO_ROOT / "outputs" / "dynamic_replica"
from viewhandoff_rgbd.adapters import DynamicReplica  # install dataset adapter or set PYTHONPATH
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQS = ["06dcf6-3_obj", "0cde48-3_obj", "151c87-3_obj", "216ba3-3_obj"]
WIDTH = 512  # 512x288 native 16:9
STRIDE = 5   # 60 stereo pairs per sequence = 240 total
HISTORY_BUDGET = 4
HYST_DELTA = 0.03


def migan_input(rgb: np.ndarray, known: np.ndarray) -> np.ndarray:
    valid = (known == 255).astype(np.float32)
    clean = rgb.astype(np.float32) * valid[..., None]
    resized = cv2.resize(clean, (512, 512), interpolation=cv2.INTER_LINEAR)
    support = cv2.resize(valid, (512, 512), interpolation=cv2.INTER_LINEAR) >= 1.0 - 1e-6
    normalized = (resized * 2.0 / 255.0 - 1.0) * support[..., None]
    return np.ascontiguousarray(
        np.concatenate((support[None].astype(np.float32) - 0.5, normalized.transpose(2, 0, 1)), axis=0)[None]
    )


class MiganRunner:
    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def inpaint_rgb(self, rgb: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, float]:
        if not np.any(hole):
            return rgb.copy(), 0.0
        t0 = time.perf_counter()
        known = (~hole).astype(np.uint8) * 255
        ys, xs = np.nonzero(hole)
        h, w = hole.shape
        margin, min_s = 64, 128

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(xs.min(), xs.max(), w)
        y0, y1 = bnd(ys.min(), ys.max(), h)
        crop_rgb = rgb[y0:y1, x0:x1]
        crop_known = known[y0:y1, x0:x1]
        val = self.sess.run(None, {self.in_name: migan_input(crop_rgb, crop_known)})[0][0].transpose(1, 2, 0)
        val = np.clip((val * 0.5 + 0.5) * 255.0, 0, 255)
        prop_rgb = cv2.resize(val, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        out_rgb = rgb.copy()
        crop_hole = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][crop_hole] = prop_rgb[crop_hole]
        return out_rgb, (time.perf_counter() - t0) * 1000.0


def pose_score(a: np.ndarray, b: np.ndarray) -> float:
    t = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rel = a[:3, :3].T @ b[:3, :3]
    r = math.degrees(math.acos(float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
    return t + 0.01 * r


def estimate_bg_depth(depth: np.ndarray, valid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Strictly causal background depth behind target mask via boundary depth inpainting (no GT behind object)."""
    hole = mask | (~valid)
    d = np.where(hole, 0.0, depth).astype(np.float32)
    if not np.any(hole):
        return d
    valid_vals = d[~hole]
    if valid_vals.size == 0:
        return np.ones_like(d) * 2.0
    dmin, dmax = float(np.percentile(valid_vals, 2)), float(np.percentile(valid_vals, 98))
    span = max(dmax - dmin, 1e-3)
    norm = np.clip((d - dmin) / span, 0.0, 1.0)
    norm_u8 = (norm * 255.0).astype(np.uint8)
    inp_u8 = cv2.inpaint(norm_u8, (hole.astype(np.uint8) * 255), 7, cv2.INPAINT_TELEA)
    out = inp_u8.astype(np.float32) / 255.0 * span + dmin
    out[~hole] = d[~hole]
    return out


def unproject_points(depth: np.ndarray, k: np.ndarray, wfc: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    pts_c = np.stack([x, y, depth], axis=-1)
    R = wfc[:3, :3].astype(np.float32)
    t = wfc[:3, 3].astype(np.float32)
    return np.einsum("ij,hwj->hwi", R, pts_c) + t[None, None, :]


def splat_source_to_target(src_rgb: np.ndarray, src_pts_w: np.ndarray, src_bg_valid: np.ndarray,
                           tgt_cfw: np.ndarray, tgt_k: np.ndarray, tgt_mask: np.ndarray):
    """Project historical 3D background points into target eye with 2x2 Z-buffered splatting."""
    h, w = tgt_mask.shape
    ys, xs = np.nonzero(src_bg_valid)
    if ys.size == 0:
        return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
    pts = src_pts_w[ys, xs]  # (N, 3)
    cols = src_rgb[ys, xs]   # (N, 3)
    R = tgt_cfw[:3, :3].astype(np.float32)
    t = tgt_cfw[:3, 3].astype(np.float32)
    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    ok = z > 0.05
    if not np.any(ok):
        return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
    pc = pc[ok]; cols = cols[ok]; z = z[ok]
    fx, fy, cx, cy = float(tgt_k[0, 0]), float(tgt_k[1, 1]), float(tgt_k[0, 2]), float(tgt_k[1, 2])
    u = np.rint(fx * pc[:, 0] / z + cx).astype(np.int32)
    v = np.rint(fy * pc[:, 1] / z + cy).astype(np.int32)
    in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u = u[in_b]; v = v[in_b]; z = z[in_b]; cols = cols[in_b]
    # Keep only points landing in dilated target bbox for speed
    if u.size == 0:
        return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
    # Sort far-to-near so nearer background overwrites farther background cleanly
    order = np.argsort(-z)
    u = u[order]; v = v[order]; cols = cols[order]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    valid_map = np.zeros((h, w), dtype=bool)
    # 2x2 splat to prevent single-pixel gaps under viewpoint change
    for dv in (0, 1):
        for du in (0, 1):
            uu = np.clip(u + du, 0, w - 1)
            vv = np.clip(v + dv, 0, h - 1)
            canvas[vv, uu] = cols
            valid_map[vv, uu] = True
    return canvas, valid_map


def warp_l2r_depth(left_rgb: np.ndarray, left_cfw: np.ndarray, left_k: np.ndarray,
                   pts_r_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = left_rgb.shape[:2]
    R = left_cfw[:3, :3].astype(np.float32)
    t = left_cfw[:3, 3].astype(np.float32)
    pl = np.einsum("ij,hwj->hwi", R, pts_r_w) + t[None, None, :]
    z = pl[..., 2]
    fx, fy, cx, cy = float(left_k[0, 0]), float(left_k[1, 1]), float(left_k[0, 2]), float(left_k[1, 2])
    u = (fx * pl[..., 0] / np.maximum(z, 1e-6) + cx).astype(np.float32)
    v = (fy * pl[..., 1] / np.maximum(z, 1e-6) + cy).astype(np.float32)
    val = (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    warped = cv2.remap(left_rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, val


def bino_l1(out_l, out_r, mask_r, cfw_l, k_l, pts_r_w) -> float:
    wl, val = warp_l2r_depth(out_l, cfw_l, k_l, pts_r_w)
    m = mask_r & val
    if int(m.sum()) < 20:
        return float("nan")
    return float(np.abs(wl[m].astype(np.float32) - out_r[m].astype(np.float32)).mean())


def flicker_l1(prev_rgb, prev_cfw, prev_k, curr_rgb, curr_mask, pts_curr_w) -> float:
    if prev_rgb is None:
        return float("nan")
    wp, val = warp_l2r_depth(prev_rgb, prev_cfw, prev_k, pts_curr_w)
    m = curr_mask & val
    if int(m.sum()) < 20:
        return float("nan")
    return float(np.abs(wp[m].astype(np.float32) - curr_rgb[m].astype(np.float32)).mean())


def telea_rgb(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
    if not np.any(hole):
        return rgb.copy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, (hole.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def draw_panel_rgb(seq: str, fid: int, rgb_l, mask_l, rg_l, per_l, hbm_l, hbm_r, prov_l):
    h, w = rgb_l.shape[:2]
    inp = rgb_l.copy()
    cnts, _ = cv2.findContours((mask_l.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(inp, cnts, -1, (255, 220, 0), 2)
    prov_vis = rgb_l.copy()
    prov_vis[prov_l == 1] = (46, 204, 113)   # green anchor
    prov_vis[prov_l == 2] = (52, 152, 219)   # blue handoff
    prov_vis[prov_l == 3] = (255, 140, 34)   # orange fallback
    prov_vis = cv2.addWeighted(rgb_l, 0.35, prov_vis, 0.65, 0)
    tiles = [
        (inp, f"{seq[:6]} f{fid} Input+Mask"),
        (rg_l, "Resident-Global (1 src)"),
        (per_l, "Persistence Handoff (3D)"),
        (hbm_l, "Hybrid Bino-MI-GAN (L)"),
        (hbm_r, "Hybrid Bino-MI-GAN (R)"),
        (prov_vis, "Provenance (G=Anc B=Hand O=FB)"),
    ]
    out_tiles = []
    for im, label in tiles:
        bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (w, 22), (20, 20, 20), -1)
        cv2.putText(bgr, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        out_tiles.append(bgr)
    return np.concatenate(out_tiles, axis=1)


def run_seq(ds: DynamicReplica, seq: str, migan: MiganRunner):
    fids = ds.sequences[seq][::STRIDE]
    bank = []
    methods = [
        "resident_global", "persistence_handoff", "telea_pure", "migan_pure",
        "hybrid_indep_migan", "hybrid_bino_migan",
    ]
    rec = {m: {"obs": [], "reapp": [], "reapp_gt20": 0, "bino_l1": [], "flick": [], "ms": []} for m in methods}
    prev = {m: (None, None, None) for m in methods}
    prev_anchor_id = None
    best_qual = (-1.0, None)
    n_eval = 0

    for idx, fid in enumerate(fids):
        fl = ds.load(seq, fid, "left")
        fr = ds.load(seq, fid, "right")
        ml = ds.labels(fl).dynamic_mask
        mr = ds.labels(fr).dynamic_mask
        cfw_l = np.linalg.inv(fl.world_from_camera)
        cfw_r = np.linalg.inv(fr.world_from_camera)

        # Causal background depth surface behind target mask
        bg_dl = estimate_bg_depth(fl.depth_m, fl.depth_valid, ml)
        bg_dr = estimate_bg_depth(fr.depth_m, fr.depth_valid, mr)
        pts_l_w = unproject_points(bg_dl, fl.k, fl.world_from_camera)
        pts_r_w = unproject_points(bg_dr, fr.k, fr.world_from_camera)

        if int(ml.sum()) >= 150 and int(mr.sum()) >= 150 and len(bank) >= 1:
            n_eval += 1
            cands = []
            for src in bank:
                cl, vl = splat_source_to_target(src["rgb_l"], src["pts_l"], src["bg_l"], cfw_l, fl.k, ml)
                cr, vr = splat_source_to_target(src["rgb_r"], src["pts_r"], src["bg_r"], cfw_r, fr.k, mr)
                cov_l = float((vl & ml).sum()) / max(int(ml.sum()), 1)
                cov_r = float((vr & mr).sum()) / max(int(mr.sum()), 1)
                cov = min(cov_l, cov_r)
                ps = max(pose_score(fl.world_from_camera, src["wfc_l"]),
                         pose_score(fr.world_from_camera, src["wfc_r"]))
                score = 2.0 * (1.0 - cov) + min(ps, 0.5)
                cands.append((score, cov, ps, src["fid"], cl, vl, cr, vr))

            # Greedy K=4 pool
            pool, used_ids = [], set()
            rem_l, rem_r = ml.copy(), mr.copy()
            for _ in range(min(HISTORY_BUDGET, len(cands))):
                best_c = max(
                    (c for c in cands if c[3] not in used_ids),
                    key=lambda c: (int((c[5] & rem_l).sum()) + int((c[7] & rem_r).sum()), -c[0]),
                    default=None,
                )
                if best_c is None:
                    break
                pool.append(best_c)
                used_ids.add(best_c[3])
                rem_l = rem_l & (~best_c[5])
                rem_r = rem_r & (~best_c[7])

            rg = min(pool, key=lambda c: c[0])
            rg_l = fl.rgb.copy(); rg_l[ml & rg[5]] = rg[4][ml & rg[5]]
            rg_r = fr.rgb.copy(); rg_r[mr & rg[7]] = rg[6][mr & rg[7]]
            rg_obs = min(float((ml & rg[5]).sum()) / ml.sum(), float((mr & rg[7]).sum()) / mr.sum())

            anchor = rg
            if prev_anchor_id is not None:
                for c in pool:
                    if c[3] == prev_anchor_id and c[0] <= rg[0] + HYST_DELTA:
                        anchor = c
                        break
            prev_anchor_id = anchor[3]
            per_l = fl.rgb.copy(); per_r = fr.rgb.copy()
            obs_l = np.zeros_like(ml); obs_r = np.zeros_like(mr)
            prov_l = np.zeros(ml.shape, dtype=np.uint8)
            a_ml = ml & anchor[5]; a_mr = mr & anchor[7]
            per_l[a_ml] = anchor[4][a_ml]; obs_l[a_ml] = True; prov_l[a_ml] = 1
            per_r[a_mr] = anchor[6][a_mr]; obs_r[a_mr] = True
            if anchor[1] < 0.99:
                for c in sorted([c for c in pool if c[3] != anchor[3]], key=lambda c: c[2]):
                    gl = ml & (~obs_l) & c[5]
                    gr = mr & (~obs_r) & c[7]
                    per_l[gl] = c[4][gl]; obs_l[gl] = True; prov_l[gl] = 2
                    per_r[gr] = c[6][gr]; obs_r[gr] = True
            per_obs = min(float(obs_l.sum()) / ml.sum(), float(obs_r.sum()) / mr.sum())
            gap_l = ml & (~obs_l)
            gap_r = mr & (~obs_r)
            prov_l[gap_l] = 3

            tp_l = telea_rgb(fl.rgb, ml); tp_r = telea_rgb(fr.rgb, mr)
            mp_l, ms_mpl = migan.inpaint_rgb(fl.rgb, ml)
            mp_r, ms_mpr = migan.inpaint_rgb(fr.rgb, mr)
            him_l, ms_iml = migan.inpaint_rgb(per_l, gap_l)
            him_r, ms_imr = migan.inpaint_rgb(per_r, gap_r)

            hbm_l = him_l
            hbm_r = per_r.copy()
            ms_hbm = ms_iml
            if np.any(gap_r):
                wl_m, wv_m = warp_l2r_depth(hbm_l, cfw_l, fl.k, pts_r_w)
                wfill = gap_r & wv_m
                hbm_r[wfill] = wl_m[wfill]
                sliver = gap_r & (~wv_m)
                if np.any(sliver):
                    hbm_r, ms_sl = migan.inpaint_rgb(hbm_r, sliver)
                    ms_hbm += ms_sl

            outs = {
                "resident_global": (rg_l, rg_r, rg_obs, 1.0 - rg_obs, 0.0),
                "persistence_handoff": (per_l, per_r, per_obs, 1.0 - per_obs, 0.0),
                "telea_pure": (tp_l, tp_r, 0.0, 0.0, 0.0),
                "migan_pure": (mp_l, mp_r, 0.0, 0.0, ms_mpl + ms_mpr),
                "hybrid_indep_migan": (him_l, him_r, per_obs, 0.0, ms_iml + ms_imr),
                "hybrid_bino_migan": (hbm_l, hbm_r, per_obs, 0.0, ms_hbm),
            }
            for m, (ol, or_, obs_c, reapp_c, ms_c) in outs.items():
                bl = bino_l1(ol, or_, mr, cfw_l, fl.k, pts_r_w)
                flk = flicker_l1(prev[m][0], prev[m][1], prev[m][2], ol, ml, pts_l_w)
                rec[m]["obs"].append(obs_c)
                rec[m]["reapp"].append(reapp_c)
                if reapp_c > 0.20:
                    rec[m]["reapp_gt20"] += 1
                if not math.isnan(bl):
                    rec[m]["bino_l1"].append(bl)
                if not math.isnan(flk):
                    rec[m]["flick"].append(flk)
                rec[m]["ms"].append(ms_c)
                prev[m] = (ol, cfw_l, fl.k)

            # Pick a visually informative frame with both real handoff and stereo-consistent fallback
            score_q = (per_obs - rg_obs) + 0.3 * per_obs
            if score_q > best_qual[0] and idx >= 10:
                best_qual = (score_q, (fid, fl.rgb, ml, rg_l, per_l, hbm_l, hbm_r, prov_l,
                                       float(rg_obs), float(per_obs),
                                       bino_l1(rg_l, rg_r, mr, cfw_l, fl.k, pts_r_w),
                                       bino_l1(hbm_l, hbm_r, mr, cfw_l, fl.k, pts_r_w)))

        # Strictly causal admission every 2nd strided frame (max 15 keyframes in memory for fast splatting)
        if idx % 2 == 0:
            k9 = np.ones((9, 9), np.uint8)
            bg_l = fl.depth_valid & (cv2.dilate((ml.astype(np.uint8) * 255), k9) == 0)
            bg_r = fr.depth_valid & (cv2.dilate((mr.astype(np.uint8) * 255), k9) == 0)
            pts_src_l = unproject_points(fl.depth_m, fl.k, fl.world_from_camera)
            pts_src_r = unproject_points(fr.depth_m, fr.k, fr.world_from_camera)
            bank.append({
                "fid": fid, "rgb_l": fl.rgb, "rgb_r": fr.rgb,
                "pts_l": pts_src_l, "pts_r": pts_src_r, "bg_l": bg_l, "bg_r": bg_r,
                "wfc_l": fl.world_from_camera, "wfc_r": fr.world_from_camera,
            })
            if len(bank) > 12:
                # Keep evenly spaced + most recent keyframes
                bank = bank[::2] + [bank[-1]]

    summary = {"sequence": seq, "n_pairs": n_eval, "methods": {}}
    for m in methods:
        r = rec[m]
        summary["methods"][m] = {
            "obs_mean": float(np.mean(r["obs"])) if r["obs"] else 0.0,
            "reapp_mean": float(np.mean(r["reapp"])) if r["reapp"] else 0.0,
            "reapp_gt20": int(r["reapp_gt20"]),
            "bino_l1_p50": float(np.median(r["bino_l1"])) if r["bino_l1"] else float("nan"),
            "bino_l1_mean": float(np.mean(r["bino_l1"])) if r["bino_l1"] else float("nan"),
            "flick_p50": float(np.median(r["flick"])) if r["flick"] else float("nan"),
            "ms_mean": float(np.mean(r["ms"])) if r["ms"] else 0.0,
        }
    if best_qual[1] is not None:
        fid, rl, ml, rgl, perl, hbml, hbmr, provl, rgo, pero, bl_rg, bl_hb = best_qual[1]
        panel = draw_panel_rgb(seq, fid, rl, ml, rgl, perl, hbml, hbmr, provl)
        cv2.imwrite(str(OUT_DIR / f"qual_{seq[:6]}.png"), panel)
        summary["best_qual"] = {
            "fid": int(fid), "rg_obs": rgo, "per_obs": pero, "handoff_gain": pero - rgo,
            "rg_bino_l1": bl_rg, "hbm_bino_l1": bl_hb,
        }
    print(f"[{seq}] n={n_eval} | RG obs={summary['methods']['resident_global']['obs_mean']*100:.1f}% -> Per={summary['methods']['persistence_handoff']['obs_mean']*100:.1f}% | BinoL1: RG={summary['methods']['resident_global']['bino_l1_p50']:.2f}, IndepMG={summary['methods']['hybrid_indep_migan']['bino_l1_p50']:.2f}, BinoMG={summary['methods']['hybrid_bino_migan']['bino_l1_p50']:.2f}", flush=True)
    return summary


def main():
    t0 = time.time()
    ds = DynamicReplica(DR_ROOT, width=WIDTH, split="valid")
    migan = MiganRunner(MODEL_PATH)
    seq_outs = [run_seq(ds, s, migan) for s in SEQS]
    methods = list(seq_outs[0]["methods"].keys())
    agg = {"n_sequences": len(seq_outs), "total_pairs": sum(s["n_pairs"] for s in seq_outs), "methods": {}}
    for m in methods:
        agg["methods"][m] = {
            "obs_mean": float(np.mean([s["methods"][m]["obs_mean"] for s in seq_outs])),
            "reapp_gt20_total": int(sum(s["methods"][m]["reapp_gt20"] for s in seq_outs)),
            "bino_l1_mean_of_p50": float(np.nanmean([s["methods"][m]["bino_l1_p50"] for s in seq_outs])),
            "flick_mean_of_p50": float(np.nanmean([s["methods"][m]["flick_p50"] for s in seq_outs])),
            "ms_mean": float(np.mean([s["methods"][m]["ms_mean"] for s in seq_outs])),
        }
    res = {"wall_seconds": round(time.time() - t0, 1), "sequences": seq_outs, "aggregate": agg}
    (OUT_DIR / "dynamic_replica_summary.json").write_text(json.dumps(res, indent=2))
    print("DONE Exp09 in", res["wall_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
