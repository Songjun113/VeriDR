"""Exp10: Full 621-pair RMM4 SOTA benchmark (Big-LaMa / MI-GAN Pure + ViewHandoff++ v3 with Temporal Fallback Carry-Over)."""
from __future__ import annotations

import argparse
import os
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
try:
    from skimage.metrics import structural_similarity as _sk_ssim
except ImportError:
    _sk_ssim = None

RMM4_ORIGIN = np.array([0.03748543267522918, 0.7321074922416081, 0.4135924800430041], np.float64)
RMM4_NORMAL = np.array([0.0, 1.0, 0.0], np.float64)
REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = Path(os.environ.get("VERIDR_WEIGHTS_DIR", str(REPO_ROOT / "weights")))
LAMA_PATH = Path(os.environ.get("VERIDR_LAMA_PT", str(WEIGHTS_DIR / "big-lama.pt")))
MIGAN_PATH = Path(os.environ.get("VERIDR_MIGAN_ONNX", str(WEIGHTS_DIR / "migan_core.onnx")))
OUT_DIR = REPO_ROOT / "outputs" / "deskstereo_sota"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def psnr(ref: np.ndarray, est: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    err = ref[valid].astype(np.float64) - est[valid].astype(np.float64)
    mse = float(np.mean(err * err))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def masked_ssim(ref: np.ndarray, est: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.count_nonzero(mask)) < 64:
        return None
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, int(ys.min()) - 8), min(ref.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(ref.shape[1], int(xs.max()) + 9)
    if (y1 - y0) < 7 or (x1 - x0) < 7:
        return None
    if _sk_ssim is not None:
        _, smap = _sk_ssim(ref[y0:y1, x0:x1], est[y0:y1, x0:x1], channel_axis=2, data_range=255, full=True)
        if smap.ndim == 3:
            smap = smap.mean(axis=2)
    else:
        a = ref[y0:y1, x0:x1].astype(np.float64)
        b = est[y0:y1, x0:x1].astype(np.float64)
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
        mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
        sig_a = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a * mu_a
        sig_b = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b * mu_b
        sig_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b
        smap = (((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sig_a + sig_b + c2))).mean(axis=2)
    return float(np.mean(smap[mask[y0:y1, x0:x1]]))


def ray_plane_points(wfc: np.ndarray, intr: np.ndarray, h: int, w: int):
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


def warp_between_views(src_img: np.ndarray, src_cfw: np.ndarray, src_intr: np.ndarray,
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


def warp_mask_between_views(src_mask: np.ndarray, src_cfw: np.ndarray, src_intr: np.ndarray,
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


class LamaRunner:
    def __init__(self, path: Path):
        import torch
        torch.set_num_threads(12)
        self.torch = torch
        self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def inpaint_bgr(self, bgr: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, float]:
        if not np.any(hole):
            return bgr.copy(), 0.0
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ys, xs = np.nonzero(hole)
        h, w = hole.shape
        margin, min_s = 64, 160

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            sz = ((sz + 7) // 8) * 8
            sz = min(lim, sz)
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(xs.min(), xs.max(), w)
        y0, y1 = bnd(ys.min(), ys.max(), h)
        crop = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
        cm = hole[y0:y1, x0:x1].astype(np.float32)
        ch, cw = cm.shape
        ph, pw = (-ch) % 8, (-cw) % 8
        img_t = self.torch.from_numpy(crop.transpose(2, 0, 1)[None].copy())
        msk_t = self.torch.from_numpy(cm[None, None].copy())
        if ph or pw:
            img_t = self.torch.nn.functional.pad(img_t, (0, pw, 0, ph), mode="reflect")
            msk_t = self.torch.nn.functional.pad(msk_t, (0, pw, 0, ph), mode="reflect")
        with self.torch.inference_mode():
            out_t = self.model(img_t, msk_t)[0, :, :ch, :cw].permute(1, 2, 0).numpy()
        out_crop = np.clip(out_t * 255.0, 0, 255).astype(np.uint8)
        out_rgb = rgb.copy()
        crop_hole = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][crop_hole] = out_crop[crop_hole]
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), (time.perf_counter() - t0) * 1000.0


class MiganRunner:
    def __init__(self, path: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 12
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def inpaint_bgr(self, bgr: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, float]:
        if not np.any(hole):
            return bgr.copy(), 0.0
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
        valid = (crop_known == 255).astype(np.float32)
        clean = crop_rgb.astype(np.float32) * valid[..., None]
        resized = cv2.resize(clean, (512, 512), interpolation=cv2.INTER_LINEAR)
        support = cv2.resize(valid, (512, 512), interpolation=cv2.INTER_LINEAR) >= 1.0 - 1e-6
        normalized = (resized * 2.0 / 255.0 - 1.0) * support[..., None]
        inp = np.ascontiguousarray(
            np.concatenate((support[None].astype(np.float32) - 0.5, normalized.transpose(2, 0, 1)), axis=0)[None]
        )
        val = self.sess.run(None, {self.in_name: inp})[0][0].transpose(1, 2, 0)
        val = np.clip((val * 0.5 + 0.5) * 255.0, 0, 255)
        prop_rgb = cv2.resize(val, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        out_rgb = rgb.copy()
        crop_hole = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][crop_hole] = prop_rgb[crop_hole]
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), (time.perf_counter() - t0) * 1000.0


def summarize(rows: list[dict], subset_fn=None) -> dict:
    sub = [r for r in rows if subset_fn(r)] if subset_fn else rows
    ps = [r["psnr"] for r in sub if r["psnr"] is not None]
    ss = [r["ssim"] for r in sub if r["ssim"] is not None]
    bl = [r["bino_l1"] for r in sub if r["bino_l1"] is not None]
    fl = [r["flick"] for r in sub if r["flick"] is not None]
    ms = [r["ms"] for r in sub]
    return {
        "n_pairs": len(sub),
        "psnr_p50": float(np.median(ps)) if ps else None,
        "psnr_mean": float(np.mean(ps)) if ps else None,
        "ssim_p50": float(np.median(ss)) if ss else None,
        "bino_l1_p50": float(np.median(bl)) if bl else None,
        "bino_l1_mean": float(np.mean(bl)) if bl else None,
        "flick_p50": float(np.median(fl)) if fl else None,
        "ms_mean": float(np.mean(ms)) if ms else 0.0,
        "neural_calls": int(sum(1 for r in sub if r["ms"] > 0.1)),
    }


def eval_pair_metrics(out_l, out_r, ref_l, ref_r, rv_l, rv_r, ml, mr, cfw_l, intr_l, pts_r, pval_r,
                      prev_l, prev_cfw_l, prev_intr_l, pts_l, pval_l):
    vl = ml & rv_l
    vr = mr & rv_r
    pl, pr = psnr(ref_l, out_l, vl), psnr(ref_r, out_r, vr)
    sl, sr = masked_ssim(ref_l, out_l, vl), masked_ssim(ref_r, out_r, vr)
    w_psnr = min(pl, pr) if (pl is not None and pr is not None) else None
    w_ssim = min(sl, sr) if (sl is not None and sr is not None) else None
    wl, wval = warp_between_views(out_l, cfw_l, intr_l, pts_r, pval_r)
    bm = mr & wval
    bl1 = float(np.abs(wl[bm].astype(np.float32) - out_r[bm].astype(np.float32)).mean()) if int(bm.sum()) >= 20 else None
    fl1 = None
    if prev_l is not None:
        wp, wpv = warp_between_views(prev_l, prev_cfw_l, prev_intr_l, pts_l, pval_l)
        fm = ml & wpv
        if int(fm.sum()) >= 20:
            fl1 = float(np.abs(wp[fm].astype(np.float32) - out_l[fm].astype(np.float32)).mean())
    return w_psnr, w_ssim, bl1, fl1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["lama", "migan"], required=True)
    args = ap.parse_args()
    t0 = time.time()

    pack = np.load(OUT_DIR / "exp10_rmm4_621_pack.npz", allow_pickle=True)
    pids = pack["pair_ids"]
    phases = pack["phases"]
    auths = pack["authorized"]
    n = len(pids)
    h, w = pack["orig_l"].shape[1:3]

    runner = LamaRunner(LAMA_PATH) if args.backend == "lama" else MiganRunner(MIGAN_PATH)

    # Precompute plane intersections once
    pts_ls, pval_ls, pts_rs, pval_rs = [], [], [], []
    for i in range(n):
        pl, pvl = ray_plane_points(pack["wfc_l"][i], pack["intr_l"][i], h, w)
        pr, pvr = ray_plane_points(pack["wfc_r"][i], pack["intr_r"][i], h, w)
        pts_ls.append(pl); pval_ls.append(pvl)
        pts_rs.append(pr); pval_rs.append(pvr)

    def run_variant(name: str, proto: str, mode: str, save_pids: set[int]):
        rows = []
        prev_l = prev_cfw = prev_intr = None
        # Volatile temporal fallback carry-over cache (strictly segregated from real observation memory)
        fb_cache = None  # (img_l, cfw_l, intr_l, wfc_l, valid_mask_l, age)
        for i in range(n):
            pid = int(pids[i])
            orig_l, orig_r = pack["orig_l"][i], pack["orig_r"][i]
            ml, mr = pack["mask_l"][i], pack["mask_r"][i]
            cfw_l, intr_l, wfc_l = pack["cfw_l"][i], pack["intr_l"][i], pack["wfc_l"][i]
            ms_total = 0.0

            if mode == "pure":
                out_l, ms_l = runner.inpaint_bgr(orig_l, ml)
                out_r, ms_r = runner.inpaint_bgr(orig_r, mr)
                ms_total = ms_l + ms_r
            else:
                base_l = pack[f"{proto}_base_l"][i]
                base_r = pack[f"{proto}_base_r"][i]
                obs_l = pack[f"{proto}_obs_l"][i]
                obs_r = pack[f"{proto}_obs_r"][i]
                gap_l = ml & (~obs_l)
                gap_r = mr & (~obs_r)

                if not np.any(gap_l) and not np.any(gap_r):
                    out_l, out_r = base_l, base_r
                    fb_cache = None
                elif mode == "v3_bino_carry":
                    out_l = base_l.copy()
                    if np.any(gap_l):
                        reused = False
                        if fb_cache is not None and fb_cache[5] < 8:
                            pose_shift = float(np.linalg.norm(wfc_l[:3, 3] - fb_cache[3][:3, 3]))
                            if pose_shift < 0.04:
                                w_fb, w_val = warp_between_views(fb_cache[0], fb_cache[1], fb_cache[2], pts_ls[i], pval_ls[i])
                                w_msk = warp_mask_between_views(fb_cache[4], fb_cache[1], fb_cache[2], pts_ls[i], pval_ls[i])
                                usable = gap_l & w_val & w_msk
                                if float(usable.sum()) / max(int(gap_l.sum()), 1) >= 0.88:
                                    out_l[usable] = w_fb[usable]
                                    rem_g = gap_l & (~usable)
                                    if np.any(rem_g):
                                        out_l = cv2.inpaint(out_l, (rem_g.astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)
                                    fb_cache = (fb_cache[0], fb_cache[1], fb_cache[2], fb_cache[3], fb_cache[4], fb_cache[5] + 1)
                                    reused = True
                        if not reused:
                            out_l, ms_l = runner.inpaint_bgr(base_l, gap_l)
                            ms_total += ms_l
                            # Dilate valid mask slightly so small edge motion stays covered
                            fb_valid = cv2.dilate((gap_l.astype(np.uint8) * 255), np.ones((5, 5), np.uint8)) > 127
                            fb_cache = (out_l.copy(), cfw_l.copy(), intr_l.copy(), wfc_l.copy(), fb_valid, 0)
                    else:
                        fb_cache = None

                    out_r = base_r.copy()
                    if np.any(gap_r):
                        wl, wv = warp_between_views(out_l, cfw_l, intr_l, pts_rs[i], pval_rs[i])
                        wfill = gap_r & wv
                        out_r[wfill] = wl[wfill]
                        sliver = gap_r & (~wv)
                        if np.any(sliver):
                            out_r = cv2.inpaint(out_r, (sliver.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)

            wp, ws, bl1, fl1 = eval_pair_metrics(
                out_l, out_r, pack["ref_l"][i], pack["ref_r"][i], pack["ref_val_l"][i], pack["ref_val_r"][i],
                ml, mr, cfw_l, intr_l, pts_rs[i], pval_rs[i], prev_l, prev_cfw, prev_intr, pts_ls[i], pval_ls[i],
            )
            prev_l, prev_cfw, prev_intr = out_l, cfw_l, intr_l
            rows.append({
                "pair_id": pid, "phase": str(phases[i]), "authorized": bool(auths[i]),
                "psnr": wp, "ssim": ws, "bino_l1": bl1, "flick": fl1, "ms": ms_total,
            })
            if pid in save_pids:
                cv2.imwrite(str(OUT_DIR / f"vis_{name}_{pid}_L.png"), out_l)
                cv2.imwrite(str(OUT_DIR / f"vis_{name}_{pid}_R.png"), out_r)

        res = {
            "all_621": summarize(rows),
            "authorized_567": summarize(rows, lambda r: r["authorized"]),
            "interrupted_54": summarize(rows, lambda r: not r["authorized"]),
            "move_target_193": summarize(rows, lambda r: r["phase"] == "move_target"),
        }
        a = res["all_621"]
        mt = res["move_target_193"]
        print(f"[{name:24s}] all621: PSNR={a['psnr_p50']:.2f}/{a['psnr_mean']:.2f} SSIM={a['ssim_p50']:.4f} BinoL1={a['bino_l1_p50']:.2f} Flick={a['flick_p50']:.3f} calls={a['neural_calls']} ms={a['ms_mean']:.1f} | move: {mt['psnr_p50']:.2f} dB", flush=True)
        return res

    save_pids = {489, 711, 760}
    out = {"backend": args.backend, "wall_seconds": 0.0}
    out["pure_per_eye"] = run_variant(f"{args.backend}_pure", "np", "pure", save_pids)
    out["full_prescan_v3"] = run_variant(f"fp_v3_{args.backend}", "fp", "v3_bino_carry", set())
    out["no_prescan_v3"] = run_variant(f"np_v3_{args.backend}", "np", "v3_bino_carry", save_pids)
    out["wall_seconds"] = round(time.time() - t0, 1)
    (OUT_DIR / f"exp10_{args.backend}_summary.json").write_text(json.dumps(out, indent=2))
    print(f"DONE Exp10 ({args.backend}) in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
