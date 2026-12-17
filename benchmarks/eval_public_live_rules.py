"""Stage 1 P0-2 (Public Benchmarks): Offline Causal Replay of Deployed Live Rules on HOT3D (9 tracks, 513 pairs)
and DynamicReplica (4 sequences, 233 pairs) on Server A800.

Compares on identical data & masks:
  1. veridr_offline_bino_migan: Offline core (min-eye cov, Eq.(4) L->R MI-GAN) -- reproduces Table 2
  2. stereo_only_migan:         NO real obs memory; 1x left MI-GAN + Eq.(4) L->R warp
  3. veridr_live_harmonic:      Deployed live rules (mean cov, live SVG 24/0.55/0.08m, dual-eye harmonic fill)
  4. veridr_live_harmonic_lama: Deployed live rules + async Big-LaMa StereoMixer (hole>=8%, shared warp)
"""
from __future__ import annotations

import json
import os
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = Path(os.environ.get("VERIDR_WEIGHTS_DIR", str(REPO_ROOT / "weights")))
HOT3D_ROOT = Path(os.environ.get("HOT3D_ROOT", str(REPO_ROOT / "data" / "hot3d_quest3")))
DR_ROOT = Path(os.environ.get("DYNAMIC_REPLICA_ROOT", str(REPO_ROOT / "data" / "dynamic_replica")))
MIGAN_PATH = Path(os.environ.get("VERIDR_MIGAN_ONNX", str(WEIGHTS_DIR / "migan_core.onnx")))
LAMA_PATH = Path(os.environ.get("VERIDR_LAMA_PT", str(WEIGHTS_DIR / "big-lama.pt")))
OUT_DIR = REPO_ROOT / "outputs" / "public_live_rules"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HOT3D_ROOT / "python_deps"))
sys.path.insert(0, str(HOT3D_ROOT))

from projectaria_tools.core import calibration
from projectaria_tools.core.sophus import SE3
from evaluate_hot3d_stereo_rectification import se3_matrix, target_modal_mask, make_camera
from viewhandoff_rgbd.adapters import DynamicReplica


class MiganCpuRunner:
    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def inpaint_rgb(self, rgb: np.ndarray, hole: np.ndarray) -> Tuple[np.ndarray, float]:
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
        valid = (known[y0:y1, x0:x1] == 255).astype(np.float32)
        clean = crop_rgb.astype(np.float32) * valid[..., None]
        resized = cv2.resize(clean, (512, 512), interpolation=cv2.INTER_LINEAR)
        support = cv2.resize(valid, (512, 512), interpolation=cv2.INTER_LINEAR) >= 1.0 - 1e-6
        norm = (resized * 2.0 / 255.0 - 1.0) * support[..., None]
        inp = np.ascontiguousarray(np.concatenate((support[None].astype(np.float32) - 0.5, norm.transpose(2, 0, 1)), axis=0)[None])
        val = self.sess.run(None, {self.in_name: inp})[0][0].transpose(1, 2, 0)
        val = np.clip((val * 0.5 + 0.5) * 255.0, 0, 255)
        prop_rgb = cv2.resize(val, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        out_rgb = rgb.copy()
        ch = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][ch] = prop_rgb[ch]
        return out_rgb, (time.perf_counter() - t0) * 1000.0


class LiveHarmonicFillerGpu:
    def __init__(self, device: torch.device):
        self.device = device
        k1 = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], device=device, dtype=torch.float32)
        self._k1 = k1.view(1, 1, 3, 3)
        self._k3 = k1.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    @torch.inference_mode()
    def fill_rgb(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not np.any(hole):
            return rgb.copy()
        h, w = hole.shape
        ys, xs = np.nonzero(hole)
        x0, y0 = max(0, int(xs.min()) - 24), max(0, int(ys.min()) - 24)
        x1, y1 = min(w, int(xs.max()) + 25), min(h, int(ys.max()) + 25)
        crop, hm = rgb[y0:y1, x0:x1], hole[y0:y1, x0:x1]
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
        out = rgb.copy()
        out[y0:y1, x0:x1][hm] = filled_up[hm]
        return out


class LamaGpuRunner:
    def __init__(self, pt_path: Path, device: torch.device):
        self.device = device
        self.model = torch.jit.load(str(pt_path), map_location=device).eval()

    @torch.inference_mode()
    def inpaint_rgb(self, rgb: np.ndarray, hole: np.ndarray) -> Tuple[np.ndarray, float]:
        if not np.any(hole):
            return rgb.copy(), 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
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
        return out_rgb, dt_ms


def pose_score(a: np.ndarray, b: np.ndarray) -> float:
    t = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rel = a[:3, :3].T @ b[:3, :3]
    r = math.degrees(math.acos(float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
    return t + 0.01 * r


def warp_pts_rgb(src_rgb: np.ndarray, src_cfw: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                 dst_pts: np.ndarray, dst_pval: np.ndarray):
    h, w = src_rgb.shape[:2]
    R = src_cfw[:3, :3].astype(np.float32)
    t = src_cfw[:3, 3].astype(np.float32)
    ps = np.einsum("ij,hwj->hwi", R, dst_pts.astype(np.float32)) + t[None, None, :]
    z = ps[..., 2]
    u = (fx * ps[..., 0] / np.maximum(z, 1e-6) + cx).astype(np.float32)
    v = (fy * ps[..., 1] / np.maximum(z, 1e-6) + cy).astype(np.float32)
    val = dst_pval & (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    warped = cv2.remap(src_rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, val, u, v


def warp_pts_mask(src_mask: np.ndarray, src_cfw: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  dst_pts: np.ndarray, dst_pval: np.ndarray):
    h, w = src_mask.shape[:2]
    R = src_cfw[:3, :3].astype(np.float32)
    t = src_cfw[:3, 3].astype(np.float32)
    ps = np.einsum("ij,hwj->hwi", R, dst_pts.astype(np.float32)) + t[None, None, :]
    z = ps[..., 2]
    u = (fx * ps[..., 0] / np.maximum(z, 1e-6) + cx).astype(np.float32)
    v = (fy * ps[..., 1] / np.maximum(z, 1e-6) + cy).astype(np.float32)
    val = dst_pval & (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    wm = cv2.remap((src_mask.astype(np.uint8) * 255), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 127
    return val & wm


def apply_live_svg(orig_l, orig_r, base_l, base_r, obs_l, obs_r, ml, mr,
                   cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pval_r, anch_dist: float):
    obs_l = (obs_l & ml).copy()
    obs_r = (obs_r & mr).copy()
    bl, br = base_l.copy(), base_r.copy()
    info = {"eval": False, "pass": True, "skip_dist": False, "ratio": 1.0}
    if np.any(obs_l) and np.any(obs_r):
        l2r, wv, u_svg, v_svg = warp_pts_rgb(bl, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pval_r)
        obs_lr = warp_pts_mask(obs_l, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pval_r) & wv
        ov = mr & obs_r & obs_lr
        nov = int(ov.sum())
        if nov >= 16:
            info["eval"] = True
            bias = (br[ov].astype(np.float32) - l2r[ov].astype(np.float32)).mean(axis=0)
            diff = np.abs(br.astype(np.float32) - l2r.astype(np.float32) - bias[None, None, :]).mean(axis=2)
            ovf = ov.astype(np.float32)
            num_s = cv2.boxFilter(diff * ovf, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
            den_s = cv2.boxFilter(ovf, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
            sdiff = num_s / np.maximum(den_s, 1e-6)
            ratio = float((ov & (sdiff <= 24.0)).sum()) / float(nov)
            info["ratio"] = ratio
            if ratio < 0.55 and anch_dist < 0.08:
                info["skip_dist"] = True
            if anch_dist >= 0.08 and ratio < 0.55:
                info["pass"] = False
                if ratio < 0.50:
                    obs_l[:] = False; obs_r[:] = False
                    bl = orig_l.copy(); br = orig_r.copy()
                else:
                    bad_r_raw = ov & (sdiff > 24.0)
                    k7 = np.ones((7, 7), np.uint8)
                    bad_r = (cv2.dilate(bad_r_raw.astype(np.uint8), k7) > 0) & mr
                    h, w = ml.shape
                    ys_b, xs_b = np.nonzero(bad_r_raw)
                    bad_l_raw = np.zeros((h, w), dtype=np.uint8)
                    if ys_b.size > 0:
                        ul_b = np.clip(np.rint(u_svg[ys_b, xs_b]).astype(np.int32), 0, w - 1)
                        vl_b = np.clip(np.rint(v_svg[ys_b, xs_b]).astype(np.int32), 0, h - 1)
                        bad_l_raw[vl_b, ul_b] = 1
                    bad_l = (cv2.dilate(bad_l_raw, k7) > 0) & ml
                    obs_l[bad_l] = False; obs_r[bad_r] = False
                    bl[bad_l] = orig_l[bad_l]; br[bad_r] = orig_r[bad_r]
    return bl, br, obs_l, obs_r, info


def run_hot3d(migan: MiganCpuRunner, harmonic: LiveHarmonicFillerGpu, lama: LamaGpuRunner):
    W, H = 384, 288
    TRACKS = [
        ("clip-000000_obj4", "clip-000000", ["4"]),
        ("clip-000001_obj15", "clip-000001", ["15"]),
        ("clip-000001_obj33", "clip-000001", ["33"]),
        ("clip-000002_obj4", "clip-000002", ["4"]),
        ("clip-000002_obj33", "clip-000002", ["33"]),
        ("clip-000838_obj9", "clip-000838", ["9"]),
        ("clip-001035_obj23", "clip-001035", ["23"]),
        ("clip-000001_multi_15_33", "clip-000001", ["15", "33"]),
        ("clip-000002_multi_4_33", "clip-000002", ["4", "33"]),
    ]

    def fit_table_plane(clip_dir: Path):
        zs, xs, ys = [], [], []
        for fid in range(0, 150, 5):
            objs = json.loads((clip_dir / f"{fid:06d}.objects.json").read_text())
            for _, arr in objs.items():
                if isinstance(arr, list) and arr and "T_world_from_object" in arr[0]:
                    t = arr[0]["T_world_from_object"]["translation_xyz"]
                    xs.append(t[0]); ys.append(t[1]); zs.append(t[2])
        z_plane = float(np.percentile(zs, 20)) - 0.04
        return {"origin": np.array([float(np.median(xs)), float(np.median(ys)), z_plane], np.float64),
                "normal": np.array([0.0, 0.0, 1.0], np.float64)}

    def ray_plane_pts(cam, plane):
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        dirs_c = np.stack([(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], np.ones_like(u)], axis=-1)
        R, o = cam["wfc"][:3, :3], cam["wfc"][:3, 3]
        dirs_w = np.einsum("ij,hwj->hwi", R, dirs_c)
        denom = np.einsum("hwi,i->hw", dirs_w, plane["normal"])
        num = float(np.dot(plane["origin"] - o, plane["normal"]))
        t = np.where(np.abs(denom) > 1e-6, num / np.where(np.abs(denom) > 1e-6, denom, 1.0), -1.0)
        valid = (t > 0.05) & (t < 4.0)
        return o[None, None, :] + dirs_w * np.where(valid, t, 0.0)[..., None], valid

    methods = ["veridr_offline_bino_migan", "stereo_only_migan", "veridr_live_harmonic", "veridr_live_harmonic_lama"]
    track_summaries = []

    for tname, cname, oids in TRACKS:
        clip_dir = HOT3D_ROOT / cname
        plane = fit_table_plane(clip_dir)
        bank = []
        rec = {m: {"obs": [], "bino_l1": [], "flick": [], "bg_ref_l1": [], "calls": 0} for m in methods}
        prev = {m: (None, None) for m in methods}
        prev_anc_off = prev_anc_live = None
        detail_patch = None
        svg_stats = {"eval": 0, "pass": 0, "skip_dist": 0}
        n_eval = 0

        for idx_f, fid in enumerate(range(0, 150, 2)):
            cams_j = json.loads((clip_dir / f"{fid:06d}.cameras.json").read_text())
            objs_j = json.loads((clip_dir / f"{fid:06d}.objects.json").read_text())
            imgs, masks, cams = {}, {}, {}
            for ek, en in (("1201-1", "left"), ("1201-2", "right")):
                raw = cv2.imread(str(clip_dir / f"{fid:06d}.image_{ek}.jpg"))
                if raw.ndim == 2:
                    raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                mraw = np.zeros(raw.shape[:2], dtype=np.uint8)
                for oid in oids:
                    mraw = np.maximum(mraw, target_modal_mask(objs_j, oid, ek, raw.shape[:2]))
                sc = make_camera(cams_j[ek]["calibration"], calibration, SE3)
                dc = calibration.get_linear_camera_calibration(W, H, 180.0, en, sc.get_transform_device_camera())
                imgs[en] = calibration.distort_by_calibration(raw, dc, sc)
                masks[en] = calibration.distort_by_calibration(mraw, dc, sc) > 127
                wfc = se3_matrix(cams_j[ek]["T_world_from_camera"])
                cams[en] = {"wfc": wfc, "cfw": np.linalg.inv(wfc), "fx": 180.0, "fy": 180.0, "cx": W / 2.0, "cy": H / 2.0}
            ml, mr = masks["left"], masks["right"]
            pts_l, pv_l = ray_plane_pts(cams["left"], plane)
            pts_r, pv_r = ray_plane_pts(cams["right"], plane)

            if int(ml.sum()) >= 150 and int(mr.sum()) >= 150 and len(bank) >= 1:
                n_eval += 1
                # Unmasked background stereo L1 reference (measures natural plane/sensor stereo L1 on real scene!)
                wl_bg, wv_bg, _, _ = warp_pts_rgb(imgs["left"], cams["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                bg_ring = (~mr) & wv_bg
                bg_ref = float(np.abs(wl_bg[bg_ring].astype(np.float32) - imgs["right"][bg_ring].astype(np.float32)).mean()) if int(bg_ring.sum()) > 50 else float("nan")

                # Project all bank candidates
                cands = []
                for src in bank:
                    cl, vlp, _, _ = warp_pts_rgb(src["imgs"]["left"], src["cams"]["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_l, pv_l)
                    vl = warp_pts_mask(src["valids"]["left"], src["cams"]["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_l, pv_l) & vlp
                    cr, vrp, _, _ = warp_pts_rgb(src["imgs"]["right"], src["cams"]["right"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                    vr = warp_pts_mask(src["valids"]["right"], src["cams"]["right"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r) & vrp
                    cov_l = float((vl & ml).sum()) / ml.sum()
                    cov_r = float((vr & mr).sum()) / mr.sum()
                    cov_min = min(cov_l, cov_r)
                    cov_mean = 0.5 * (cov_l + cov_r)
                    ps = max(pose_score(cams["left"]["wfc"], src["cams"]["left"]["wfc"]),
                             pose_score(cams["right"]["wfc"], src["cams"]["right"]["wfc"]))
                    dist_m = float(np.linalg.norm(cams["left"]["wfc"][:3, 3] - src["cams"]["left"]["wfc"][:3, 3]))
                    cands.append({
                        "fid": src["fid"], "cl": cl, "vl": vl, "cr": cr, "vr": vr,
                        "cov_min": cov_min, "cov_mean": cov_mean, "ps": ps, "dist_m": dist_m,
                        "score_off": 2.0 * (1.0 - cov_min) + min(ps, 0.5),
                        "score_live": 2.0 * (1.0 - cov_mean) + min(dist_m, 0.5),
                    })

                # Pool K=4
                pool, used = [], set()
                rem_l, rem_r = ml.copy(), mr.copy()
                for _ in range(min(4, len(cands))):
                    bc = max((c for c in cands if c["fid"] not in used),
                             key=lambda c: (int((c["vl"] & rem_l).sum()) + int((c["vr"] & rem_r).sum()), -c["score_off"]), default=None)
                    if bc is None:
                        break
                    pool.append(bc); used.add(bc["fid"])
                    rem_l &= ~bc["vl"]; rem_r &= ~bc["vr"]

                # --- 1. Offline VeriDR (min cov + Eq.4 MI-GAN) ---
                rg_o = min(pool, key=lambda c: c["score_off"])
                anc_o = rg_o
                if prev_anc_off is not None:
                    for c in pool:
                        if c["fid"] == prev_anc_off and c["score_off"] <= rg_o["score_off"] + 0.03:
                            anc_o = c; break
                prev_anc_off = anc_o["fid"]
                ol_o, or_o = imgs["left"].copy(), imgs["right"].copy()
                obsl_o, obsr_o = ml & anc_o["vl"], mr & anc_o["vr"]
                ol_o[obsl_o] = anc_o["cl"][obsl_o]; or_o[obsr_o] = anc_o["cr"][obsr_o]
                for c in sorted([x for x in pool if x["fid"] != anc_o["fid"]], key=lambda x: x["ps"]):
                    gl, gr = ml & (~obsl_o) & c["vl"], mr & (~obsr_o) & c["vr"]
                    ol_o[gl] = c["cl"][gl]; obsl_o |= gl
                    or_o[gr] = c["cr"][gr]; obsr_o |= gr
                obs_o = min(float(obsl_o.sum()) / ml.sum(), float(obsr_o.sum()) / mr.sum())
                gl_o, gr_o = ml & (~obsl_o), mr & (~obsr_o)
                if np.any(gl_o):
                    ol_o, _ = migan.inpaint_rgb(ol_o, gl_o)
                    rec["veridr_offline_bino_migan"]["calls"] += 1
                if np.any(gr_o):
                    wl_m, wv_m, _, _ = warp_pts_rgb(ol_o, cams["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                    wf = gr_o & wv_m; or_o[wf] = wl_m[wf]
                    slv = gr_o & (~wv_m)
                    if np.any(slv):
                        or_o, _ = migan.inpaint_rgb(or_o, slv)

                # --- 2. Stereo-only MI-GAN (NO obs memory, Eq.4 L->R warp) ---
                sl_m, _ = migan.inpaint_rgb(imgs["left"], ml)
                rec["stereo_only_migan"]["calls"] += 1
                sr_m = imgs["right"].copy()
                wl_s, wv_s, _, _ = warp_pts_rgb(sl_m, cams["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                wfs = mr & wv_s; sr_m[wfs] = wl_s[wfs]
                slvs = mr & (~wv_s)
                if np.any(slvs):
                    sr_m, _ = migan.inpaint_rgb(sr_m, slvs)

                # --- 3 & 4. Deployed Live Rules (mean cov + live SVG + dual-eye harmonic [+ async Big-LaMa]) ---
                rg_l = min(pool, key=lambda c: c["score_live"])
                anc_l = rg_l
                if prev_anc_live is not None:
                    for c in pool:
                        if c["fid"] == prev_anc_live and c["score_live"] <= rg_l["score_live"] + 0.03:
                            anc_l = c; break
                prev_anc_live = anc_l["fid"]
                bl_lv, br_lv = imgs["left"].copy(), imgs["right"].copy()
                obsl_lv, obsr_lv = ml & anc_l["vl"], mr & anc_l["vr"]
                bl_lv[obsl_lv] = anc_l["cl"][obsl_lv]; br_lv[obsr_lv] = anc_l["cr"][obsr_lv]
                for c in sorted([x for x in pool if x["fid"] != anc_l["fid"]], key=lambda x: x["score_live"]):
                    gl, gr = ml & (~obsl_lv) & c["vl"], mr & (~obsr_lv) & c["vr"]
                    bl_lv[gl] = c["cl"][gl]; obsl_lv |= gl
                    br_lv[gr] = c["cr"][gr]; obsr_lv |= gr

                bl_lv, br_lv, obsl_lv, obsr_lv, sinfo = apply_live_svg(
                    imgs["left"], imgs["right"], bl_lv, br_lv, obsl_lv, obsr_lv, ml, mr,
                    cams["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r, anc_l["dist_m"]
                )
                if sinfo["eval"]:
                    svg_stats["eval"] += 1
                    if sinfo["pass"]: svg_stats["pass"] += 1
                    if sinfo["skip_dist"]: svg_stats["skip_dist"] += 1
                obs_lv = min(float(obsl_lv.sum()) / ml.sum(), float(obsr_lv.sum()) / mr.sum())
                hl_lv, hr_lv = ml & (~obsl_lv), mr & (~obsr_lv)
                fl_lv, fr_lv = float(hl_lv.sum()) / ml.sum(), float(hr_lv.sum()) / mr.sum()

                # Live Harmonic only
                lh_l = harmonic.fill_rgb(bl_lv, hl_lv)
                lh_r = harmonic.fill_rgb(br_lv, hr_lv)

                # Live Harmonic + Async Big-LaMa StereoMixer
                ll_l, ll_r = lh_l.copy(), lh_r.copy()
                if (not sinfo["pass"]) or max(fl_lv, fr_lv) < 0.08:
                    detail_patch = None
                else:
                    need_new = detail_patch is None
                    if detail_patch is not None:
                        if (idx_f - detail_patch[4]) > 25 or float(np.linalg.norm(cams["left"]["wfc"][:3, 3] - detail_patch[3][:3, 3])) > 0.10:
                            need_new = True
                    if need_new:
                        if fr_lv > fl_lv:
                            pimg, _ = lama.inpaint_rgb(br_lv, hr_lv)
                            pmsk = cv2.dilate((hr_lv.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                            detail_patch = (pimg, cams["right"]["cfw"].copy(), pmsk, cams["right"]["wfc"].copy(), idx_f)
                        else:
                            pimg, _ = lama.inpaint_rgb(bl_lv, hl_lv)
                            pmsk = cv2.dilate((hl_lv.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                            detail_patch = (pimg, cams["left"]["cfw"].copy(), pmsk, cams["left"]["wfc"].copy(), idx_f)
                        rec["veridr_live_harmonic_lama"]["calls"] += 1
                    pimg, pcfw, pmsk, _, _ = detail_patch
                    wl_d, wvl_d, _, _ = warp_pts_rgb(pimg, pcfw, 180.0, 180.0, W / 2.0, H / 2.0, pts_l, pv_l)
                    wml_d = warp_pts_mask(pmsk, pcfw, 180.0, 180.0, W / 2.0, H / 2.0, pts_l, pv_l) & wvl_d
                    act_l = hl_lv & wml_d
                    if int(act_l.sum()) >= max(40, int(0.18 * int(hl_lv.sum()))):
                        ll_l[act_l] = wl_d[act_l]
                    wr_d, wvr_d, _, _ = warp_pts_rgb(pimg, pcfw, 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                    wmr_d = warp_pts_mask(pmsk, pcfw, 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r) & wvr_d
                    act_r = hr_lv & wmr_d
                    if int(act_r.sum()) >= max(40, int(0.18 * int(hr_lv.sum()))):
                        ll_r[act_r] = wr_d[act_r]

                bundle = {
                    "veridr_offline_bino_migan": (ol_o, or_o, obs_o),
                    "stereo_only_migan": (sl_m, sr_m, 0.0),
                    "veridr_live_harmonic": (lh_l, lh_r, obs_lv),
                    "veridr_live_harmonic_lama": (ll_l, ll_r, obs_lv),
                }
                for m, (ol, or_, oc) in bundle.items():
                    wl_e, wv_e, _, _ = warp_pts_rgb(ol, cams["left"]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_r, pv_r)
                    bm = mr & wv_e
                    bl = float(np.abs(wl_e[bm].astype(np.float32) - or_[bm].astype(np.float32)).mean()) if int(bm.sum()) >= 20 else float("nan")
                    fl = float("nan")
                    if prev[m][0] is not None:
                        wp, wpv, _, _ = warp_pts_rgb(prev[m][0], prev[m][1]["cfw"], 180.0, 180.0, W / 2.0, H / 2.0, pts_l, pv_l)
                        fm = ml & wpv
                        if int(fm.sum()) >= 20:
                            fl = float(np.abs(wp[fm].astype(np.float32) - ol[fm].astype(np.float32)).mean())
                    rec[m]["obs"].append(oc)
                    if not math.isnan(bl): rec[m]["bino_l1"].append(bl)
                    if not math.isnan(fl): rec[m]["flick"].append(fl)
                    if not math.isnan(bg_ref): rec[m]["bg_ref_l1"].append(bg_ref)
                    prev[m] = (ol, cams["left"])

            if fid % 4 == 0:
                k9 = np.ones((9, 9), np.uint8)
                vl = cv2.dilate((ml.astype(np.uint8) * 255), k9) == 0
                vr = cv2.dilate((mr.astype(np.uint8) * 255), k9) == 0
                bank.append({"fid": fid, "imgs": imgs, "valids": {"left": vl, "right": vr}, "cams": cams})

        tsum = {"track": tname, "n_pairs": n_eval, "svg": svg_stats, "methods": {}}
        for m in methods:
            r = rec[m]
            tsum["methods"][m] = {
                "obs_mean": round(float(np.mean(r["obs"])), 4),
                "bino_l1_p50": round(float(np.median(r["bino_l1"])), 3) if r["bino_l1"] else None,
                "flick_p50": round(float(np.median(r["flick"])), 3) if r["flick"] else None,
                "unmasked_bg_stereo_l1_p50": round(float(np.median(r["bg_ref_l1"])), 3) if r["bg_ref_l1"] else None,
                "calls": r["calls"],
            }
        track_summaries.append(tsum)
        print(f"[HOT3D {tname:24s}] n={n_eval:2d} | OffBino={tsum['methods']['veridr_offline_bino_migan']['bino_l1_p50']:.2f} "
              f"LiveHarm={tsum['methods']['veridr_live_harmonic']['bino_l1_p50']:.2f} "
              f"LiveLaMa={tsum['methods']['veridr_live_harmonic_lama']['bino_l1_p50']:.2f} "
              f"ObsOff={tsum['methods']['veridr_offline_bino_migan']['obs_mean']*100:.1f}% "
              f"ObsLive={tsum['methods']['veridr_live_harmonic_lama']['obs_mean']*100:.1f}% SVG={svg_stats}", flush=True)

    agg = {"n_tracks": len(track_summaries), "total_pairs": sum(t["n_pairs"] for t in track_summaries), "methods": {}}
    for m in methods:
        agg["methods"][m] = {
            "obs_mean": round(float(np.mean([t["methods"][m]["obs_mean"] for t in track_summaries])), 4),
            "bino_l1_mean_of_p50": round(float(np.mean([t["methods"][m]["bino_l1_p50"] for t in track_summaries])), 3),
            "flick_mean_of_p50": round(float(np.mean([t["methods"][m]["flick_p50"] for t in track_summaries])), 3),
            "unmasked_bg_stereo_l1": round(float(np.mean([t["methods"][m]["unmasked_bg_stereo_l1_p50"] for t in track_summaries])), 3),
            "total_calls": sum(t["methods"][m]["calls"] for t in track_summaries),
        }
    return {"tracks": track_summaries, "aggregate": agg}


def run_dynamic_replica(migan: MiganCpuRunner, harmonic: LiveHarmonicFillerGpu, lama: LamaGpuRunner):
    SEQS = ["06dcf6-3_obj", "0cde48-3_obj", "151c87-3_obj", "216ba3-3_obj"]
    ds = DynamicReplica(DR_ROOT, width=512, split="valid")

    def estimate_bg_depth(depth, valid, mask):
        hole = mask | (~valid)
        d = np.where(hole, 0.0, depth).astype(np.float32)
        if not np.any(hole): return d
        vv = d[~hole]
        if vv.size == 0: return np.ones_like(d) * 2.0
        dmin, dmax = float(np.percentile(vv, 2)), float(np.percentile(vv, 98))
        span = max(dmax - dmin, 1e-3)
        u8 = (np.clip((d - dmin) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
        inp = cv2.inpaint(u8, (hole.astype(np.uint8) * 255), 7, cv2.INPAINT_TELEA)
        out = inp.astype(np.float32) / 255.0 * span + dmin
        out[~hole] = d[~hole]
        return out

    def unproj(depth, k, wfc):
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        x = (u - float(k[0, 2])) * depth / float(k[0, 0])
        y = (v - float(k[1, 2])) * depth / float(k[1, 1])
        pts_c = np.stack([x, y, depth], axis=-1)
        return np.einsum("ij,hwj->hwi", wfc[:3, :3].astype(np.float32), pts_c) + wfc[:3, 3].astype(np.float32)[None, None, :]

    def splat(src_rgb, src_pts_w, src_bg_valid, tgt_cfw, tgt_k, tgt_mask):
        h, w = tgt_mask.shape
        ys, xs = np.nonzero(src_bg_valid)
        if ys.size == 0: return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
        pts, cols = src_pts_w[ys, xs], src_rgb[ys, xs]
        pc = pts @ tgt_cfw[:3, :3].astype(np.float32).T + tgt_cfw[:3, 3].astype(np.float32)[None, :]
        z = pc[:, 2]; ok = z > 0.05
        if not np.any(ok): return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
        pc, cols, z = pc[ok], cols[ok], z[ok]
        u = np.rint(float(tgt_k[0, 0]) * pc[:, 0] / z + float(tgt_k[0, 2])).astype(np.int32)
        v = np.rint(float(tgt_k[1, 1]) * pc[:, 1] / z + float(tgt_k[1, 2])).astype(np.int32)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, cols = u[inb], v[inb], z[inb], cols[inb]
        if u.size == 0: return np.zeros_like(src_rgb), np.zeros((h, w), dtype=bool)
        order = np.argsort(-z)
        u, v, cols = u[order], v[order], cols[order]
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        vmap = np.zeros((h, w), dtype=bool)
        for dv in (0, 1):
            for du in (0, 1):
                canvas[np.clip(v + dv, 0, h - 1), np.clip(u + du, 0, w - 1)] = cols
                vmap[np.clip(v + dv, 0, h - 1), np.clip(u + du, 0, w - 1)] = True
        return canvas, vmap

    methods = ["veridr_offline_bino_migan", "stereo_only_migan", "veridr_live_harmonic", "veridr_live_harmonic_lama"]
    seq_summaries = []

    for seq in SEQS:
        fids = ds.sequences[seq][::5]
        bank = []
        rec = {m: {"obs": [], "bino_l1": [], "flick": [], "bg_ref_l1": [], "calls": 0} for m in methods}
        prev = {m: (None, None, None) for m in methods}
        prev_anc_off = prev_anc_live = None
        detail_patch = None
        svg_stats = {"eval": 0, "pass": 0, "skip_dist": 0}
        n_eval = 0

        for idx, fid in enumerate(fids):
            fl = ds.load(seq, fid, "left"); fr = ds.load(seq, fid, "right")
            ml = ds.labels(fl).dynamic_mask; mr = ds.labels(fr).dynamic_mask
            cfw_l, cfw_r = np.linalg.inv(fl.world_from_camera), np.linalg.inv(fr.world_from_camera)
            bg_dl = estimate_bg_depth(fl.depth_m, fl.depth_valid, ml)
            bg_dr = estimate_bg_depth(fr.depth_m, fr.depth_valid, mr)
            pts_l = unproj(bg_dl, fl.k, fl.world_from_camera)
            pts_r = unproj(bg_dr, fr.k, fr.world_from_camera)
            pv_l = np.ones(ml.shape, dtype=bool); pv_r = np.ones(mr.shape, dtype=bool)
            fx_l, fy_l, cx_l, cy_l = float(fl.k[0, 0]), float(fl.k[1, 1]), float(fl.k[0, 2]), float(fl.k[1, 2])
            fx_r, fy_r, cx_r, cy_r = float(fr.k[0, 0]), float(fr.k[1, 1]), float(fr.k[0, 2]), float(fr.k[1, 2])

            if int(ml.sum()) >= 150 and int(mr.sum()) >= 150 and len(bank) >= 1:
                n_eval += 1
                wl_bg, wv_bg, _, _ = warp_pts_rgb(fl.rgb, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pv_r)
                bg_ring = (~mr) & wv_bg & fr.depth_valid
                bg_ref = float(np.abs(wl_bg[bg_ring].astype(np.float32) - fr.rgb[bg_ring].astype(np.float32)).mean()) if int(bg_ring.sum()) > 50 else float("nan")

                cands = []
                for src in bank:
                    cl, vl = splat(src["rgb_l"], src["pts_l"], src["bg_l"], cfw_l, fl.k, ml)
                    cr, vr = splat(src["rgb_r"], src["pts_r"], src["bg_r"], cfw_r, fr.k, mr)
                    cov_l = float((vl & ml).sum()) / ml.sum()
                    cov_r = float((vr & mr).sum()) / mr.sum()
                    ps = max(pose_score(fl.world_from_camera, src["wfc_l"]), pose_score(fr.world_from_camera, src["wfc_r"]))
                    dm = float(np.linalg.norm(fl.world_from_camera[:3, 3] - src["wfc_l"][:3, 3]))
                    cands.append({
                        "fid": src["fid"], "cl": cl, "vl": vl, "cr": cr, "vr": vr,
                        "cov_min": min(cov_l, cov_r), "cov_mean": 0.5 * (cov_l + cov_r), "ps": ps, "dist_m": dm,
                        "score_off": 2.0 * (1.0 - min(cov_l, cov_r)) + min(ps, 0.5),
                        "score_live": 2.0 * (1.0 - 0.5 * (cov_l + cov_r)) + min(dm, 0.5),
                    })
                pool, used = [], set()
                rem_l, rem_r = ml.copy(), mr.copy()
                for _ in range(min(4, len(cands))):
                    bc = max((c for c in cands if c["fid"] not in used),
                             key=lambda c: (int((c["vl"] & rem_l).sum()) + int((c["vr"] & rem_r).sum()), -c["score_off"]), default=None)
                    if bc is None: break
                    pool.append(bc); used.add(bc["fid"])
                    rem_l &= ~bc["vl"]; rem_r &= ~bc["vr"]

                # 1. Offline VeriDR
                rg_o = min(pool, key=lambda c: c["score_off"])
                anc_o = rg_o
                if prev_anc_off is not None:
                    for c in pool:
                        if c["fid"] == prev_anc_off and c["score_off"] <= rg_o["score_off"] + 0.03:
                            anc_o = c; break
                prev_anc_off = anc_o["fid"]
                ol_o, or_o = fl.rgb.copy(), fr.rgb.copy()
                obsl_o, obsr_o = ml & anc_o["vl"], mr & anc_o["vr"]
                ol_o[obsl_o] = anc_o["cl"][obsl_o]; or_o[obsr_o] = anc_o["cr"][obsr_o]
                for c in sorted([x for x in pool if x["fid"] != anc_o["fid"]], key=lambda x: x["ps"]):
                    gl, gr = ml & (~obsl_o) & c["vl"], mr & (~obsr_o) & c["vr"]
                    ol_o[gl] = c["cl"][gl]; obsl_o |= gl
                    or_o[gr] = c["cr"][gr]; obsr_o |= gr
                obs_o = min(float(obsl_o.sum()) / ml.sum(), float(obsr_o.sum()) / mr.sum())
                gl_o, gr_o = ml & (~obsl_o), mr & (~obsr_o)
                if np.any(gl_o):
                    ol_o, _ = migan.inpaint_rgb(ol_o, gl_o)
                    rec["veridr_offline_bino_migan"]["calls"] += 1
                if np.any(gr_o):
                    wl_m, wv_m, _, _ = warp_pts_rgb(ol_o, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pv_r)
                    wf = gr_o & wv_m; or_o[wf] = wl_m[wf]
                    slv = gr_o & (~wv_m)
                    if np.any(slv):
                        or_o, _ = migan.inpaint_rgb(or_o, slv)

                # 2. Stereo-only MI-GAN
                sl_m, _ = migan.inpaint_rgb(fl.rgb, ml)
                rec["stereo_only_migan"]["calls"] += 1
                sr_m = fr.rgb.copy()
                wl_s, wv_s, _, _ = warp_pts_rgb(sl_m, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pv_r)
                wfs = mr & wv_s; sr_m[wfs] = wl_s[wfs]
                slvs = mr & (~wv_s)
                if np.any(slvs):
                    sr_m, _ = migan.inpaint_rgb(sr_m, slvs)

                # 3 & 4. Deployed Live Rules
                rg_l = min(pool, key=lambda c: c["score_live"])
                anc_l = rg_l
                if prev_anc_live is not None:
                    for c in pool:
                        if c["fid"] == prev_anc_live and c["score_live"] <= rg_l["score_live"] + 0.03:
                            anc_l = c; break
                prev_anc_live = anc_l["fid"]
                bl_lv, br_lv = fl.rgb.copy(), fr.rgb.copy()
                obsl_lv, obsr_lv = ml & anc_l["vl"], mr & anc_l["vr"]
                bl_lv[obsl_lv] = anc_l["cl"][obsl_lv]; br_lv[obsr_lv] = anc_l["cr"][obsr_lv]
                for c in sorted([x for x in pool if x["fid"] != anc_l["fid"]], key=lambda x: x["score_live"]):
                    gl, gr = ml & (~obsl_lv) & c["vl"], mr & (~obsr_lv) & c["vr"]
                    bl_lv[gl] = c["cl"][gl]; obsl_lv |= gl
                    br_lv[gr] = c["cr"][gr]; obsr_lv |= gr

                bl_lv, br_lv, obsl_lv, obsr_lv, sinfo = apply_live_svg(
                    fl.rgb, fr.rgb, bl_lv, br_lv, obsl_lv, obsr_lv, ml, mr,
                    cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pv_r, anc_l["dist_m"]
                )
                if sinfo["eval"]:
                    svg_stats["eval"] += 1
                    if sinfo["pass"]: svg_stats["pass"] += 1
                    if sinfo["skip_dist"]: svg_stats["skip_dist"] += 1
                obs_lv = min(float(obsl_lv.sum()) / ml.sum(), float(obsr_lv.sum()) / mr.sum())
                hl_lv, hr_lv = ml & (~obsl_lv), mr & (~obsr_lv)
                fl_lv, fr_lv = float(hl_lv.sum()) / ml.sum(), float(hr_lv.sum()) / mr.sum()

                lh_l = harmonic.fill_rgb(bl_lv, hl_lv)
                lh_r = harmonic.fill_rgb(br_lv, hr_lv)

                ll_l, ll_r = lh_l.copy(), lh_r.copy()
                if (not sinfo["pass"]) or max(fl_lv, fr_lv) < 0.08:
                    detail_patch = None
                else:
                    need_new = detail_patch is None
                    if detail_patch is not None:
                        if (idx - detail_patch[7]) > 15 or float(np.linalg.norm(fl.world_from_camera[:3, 3] - detail_patch[6][:3, 3])) > 0.10:
                            need_new = True
                    if need_new:
                        if fr_lv > fl_lv:
                            pimg, _ = lama.inpaint_rgb(br_lv, hr_lv)
                            pmsk = cv2.dilate((hr_lv.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                            detail_patch = (pimg, cfw_r.copy(), fx_r, fy_r, cx_r, cy_r, fr.world_from_camera.copy(), idx, pmsk)
                        else:
                            pimg, _ = lama.inpaint_rgb(bl_lv, hl_lv)
                            pmsk = cv2.dilate((hl_lv.astype(np.uint8) * 255), np.ones((7, 7), np.uint8)) > 127
                            detail_patch = (pimg, cfw_l.copy(), fx_l, fy_l, cx_l, cy_l, fl.world_from_camera.copy(), idx, pmsk)
                        rec["veridr_live_harmonic_lama"]["calls"] += 1
                    pimg, pcfw, pfx, pfy, pcx, pcy, _, _, pmsk = detail_patch
                    wl_d, wvl_d, _, _ = warp_pts_rgb(pimg, pcfw, pfx, pfy, pcx, pcy, pts_l, pv_l)
                    wml_d = warp_pts_mask(pmsk, pcfw, pfx, pfy, pcx, pcy, pts_l, pv_l) & wvl_d
                    act_l = hl_lv & wml_d
                    if int(act_l.sum()) >= max(40, int(0.18 * int(hl_lv.sum()))):
                        ll_l[act_l] = wl_d[act_l]
                    wr_d, wvr_d, _, _ = warp_pts_rgb(pimg, pcfw, pfx, pfy, pcx, pcy, pts_r, pv_r)
                    wmr_d = warp_pts_mask(pmsk, pcfw, pfx, pfy, pcx, pcy, pts_r, pv_r) & wvr_d
                    act_r = hr_lv & wmr_d
                    if int(act_r.sum()) >= max(40, int(0.18 * int(hr_lv.sum()))):
                        ll_r[act_r] = wr_d[act_r]

                bundle = {
                    "veridr_offline_bino_migan": (ol_o, or_o, obs_o),
                    "stereo_only_migan": (sl_m, sr_m, 0.0),
                    "veridr_live_harmonic": (lh_l, lh_r, obs_lv),
                    "veridr_live_harmonic_lama": (ll_l, ll_r, obs_lv),
                }
                for m, (ol, or_, oc) in bundle.items():
                    wl_e, wv_e, _, _ = warp_pts_rgb(ol, cfw_l, fx_l, fy_l, cx_l, cy_l, pts_r, pv_r)
                    bm = mr & wv_e
                    bl = float(np.abs(wl_e[bm].astype(np.float32) - or_[bm].astype(np.float32)).mean()) if int(bm.sum()) >= 20 else float("nan")
                    flk = float("nan")
                    if prev[m][0] is not None:
                        p_rgb, p_cfw, p_k = prev[m]
                        wp, wpv, _, _ = warp_pts_rgb(p_rgb, p_cfw, float(p_k[0, 0]), float(p_k[1, 1]), float(p_k[0, 2]), float(p_k[1, 2]), pts_l, pv_l)
                        fm = ml & wpv
                        if int(fm.sum()) >= 20:
                            flk = float(np.abs(wp[fm].astype(np.float32) - ol[fm].astype(np.float32)).mean())
                    rec[m]["obs"].append(oc)
                    if not math.isnan(bl): rec[m]["bino_l1"].append(bl)
                    if not math.isnan(flk): rec[m]["flick"].append(flk)
                    if not math.isnan(bg_ref): rec[m]["bg_ref_l1"].append(bg_ref)
                    prev[m] = (ol, cfw_l, fl.k)

            if idx % 2 == 0:
                k9 = np.ones((9, 9), np.uint8)
                bg_l = fl.depth_valid & (cv2.dilate((ml.astype(np.uint8) * 255), k9) == 0)
                bg_r = fr.depth_valid & (cv2.dilate((mr.astype(np.uint8) * 255), k9) == 0)
                bank.append({
                    "fid": fid, "rgb_l": fl.rgb, "rgb_r": fr.rgb,
                    "pts_l": unproj(fl.depth_m, fl.k, fl.world_from_camera),
                    "pts_r": unproj(fr.depth_m, fr.k, fr.world_from_camera),
                    "bg_l": bg_l, "bg_r": bg_r,
                    "wfc_l": fl.world_from_camera, "wfc_r": fr.world_from_camera,
                })
                if len(bank) > 12:
                    bank = bank[::2] + [bank[-1]]

        ssum = {"sequence": seq, "n_pairs": n_eval, "svg": svg_stats, "methods": {}}
        for m in methods:
            r = rec[m]
            ssum["methods"][m] = {
                "obs_mean": round(float(np.mean(r["obs"])), 4),
                "bino_l1_p50": round(float(np.median(r["bino_l1"])), 3) if r["bino_l1"] else None,
                "flick_p50": round(float(np.median(r["flick"])), 3) if r["flick"] else None,
                "unmasked_bg_stereo_l1_p50": round(float(np.median(r["bg_ref_l1"])), 3) if r["bg_ref_l1"] else None,
                "calls": r["calls"],
            }
        seq_summaries.append(ssum)
        print(f"[DynRep {seq:14s}] n={n_eval:2d} | OffBino={ssum['methods']['veridr_offline_bino_migan']['bino_l1_p50']:.2f} "
              f"LiveHarm={ssum['methods']['veridr_live_harmonic']['bino_l1_p50']:.2f} "
              f"LiveLaMa={ssum['methods']['veridr_live_harmonic_lama']['bino_l1_p50']:.2f} "
              f"ObsOff={ssum['methods']['veridr_offline_bino_migan']['obs_mean']*100:.1f}% "
              f"ObsLive={ssum['methods']['veridr_live_harmonic_lama']['obs_mean']*100:.1f}% SVG={svg_stats}", flush=True)

    agg = {"n_sequences": len(seq_summaries), "total_pairs": sum(s["n_pairs"] for s in seq_summaries), "methods": {}}
    for m in methods:
        agg["methods"][m] = {
            "obs_mean": round(float(np.mean([s["methods"][m]["obs_mean"] for s in seq_summaries])), 4),
            "bino_l1_mean_of_p50": round(float(np.mean([s["methods"][m]["bino_l1_p50"] for s in seq_summaries])), 3),
            "flick_mean_of_p50": round(float(np.mean([s["methods"][m]["flick_p50"] for s in seq_summaries])), 3),
            "unmasked_bg_stereo_l1": round(float(np.mean([s["methods"][m]["unmasked_bg_stereo_l1_p50"] for s in seq_summaries])), 3),
            "total_calls": sum(s["methods"][m]["calls"] for s in seq_summaries),
        }
    return {"sequences": seq_summaries, "aggregate": agg}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    migan = MiganCpuRunner(MIGAN_PATH)
    harmonic = LiveHarmonicFillerGpu(device)
    lama = LamaGpuRunner(LAMA_PATH, device)

    hot3d = run_hot3d(migan, harmonic, lama)
    dynrep = run_dynamic_replica(migan, harmonic, lama)

    out = {"wall_seconds": round(time.perf_counter() - t0, 1), "hot3d": hot3d, "dynamic_replica": dynrep}
    out_p = OUT_DIR / "public_benchmarks_live_rules_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== HOT3D AGGREGATE ===")
    print(json.dumps(hot3d["aggregate"], indent=2))
    print("\n=== DYNAMICREPLICA AGGREGATE ===")
    print(json.dumps(dynrep["aggregate"], indent=2))
    print(f"DONE in {out['wall_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
