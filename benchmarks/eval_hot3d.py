"""Exp08: Comprehensive HOT3D Quest 3 evaluation (7 single-object + 2 multi-object tracks, MI-GAN + Telea stereo fallback)."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
HOT3D_ROOT = Path(os.environ.get("HOT3D_ROOT", str(REPO_ROOT / "data" / "hot3d_quest3")))
MODEL_PATH = Path(os.environ.get("VERIDR_MIGAN_ONNX", str(REPO_ROOT / "weights" / "migan_core.onnx")))
OUT_DIR = REPO_ROOT / "outputs" / "hot3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HOT3D_ROOT / "python_deps"))
sys.path.insert(0, str(HOT3D_ROOT))

from projectaria_tools.core import calibration
from projectaria_tools.core.sophus import SE3
from evaluate_hot3d_stereo_rectification import se3_matrix, target_modal_mask, make_camera

TRACKS = [
    ("clip-000000_obj4", "clip-000000", ["4"], "single"),
    ("clip-000001_obj15", "clip-000001", ["15"], "single"),
    ("clip-000001_obj33", "clip-000001", ["33"], "single"),
    ("clip-000002_obj4", "clip-000002", ["4"], "single"),
    ("clip-000002_obj33", "clip-000002", ["33"], "single"),
    ("clip-000838_obj9", "clip-000838", ["9"], "single"),
    ("clip-001035_obj23", "clip-001035", ["23"], "single"),
    ("clip-000001_multi_15_33", "clip-000001", ["15", "33"], "multi"),
    ("clip-000002_multi_4_33", "clip-000002", ["4", "33"], "multi"),
]
W, H = 384, 288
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
        val = self.sess.run(None, {self.in_name: migan_input(crop_rgb, crop_known)})[0][0].transpose(1, 2, 0)
        val = np.clip((val * 0.5 + 0.5) * 255.0, 0, 255)
        prop_rgb = cv2.resize(val, (crop_rgb.shape[1], crop_rgb.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
        out_rgb = rgb.copy()
        crop_hole = hole[y0:y1, x0:x1]
        out_rgb[y0:y1, x0:x1][crop_hole] = prop_rgb[crop_hole]
        ms = (time.perf_counter() - t0) * 1000.0
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), ms


def rectify_pair(clip_dir: Path, fid: int, obj_ids: list[str]):
    cams = json.loads((clip_dir / f"{fid:06d}.cameras.json").read_text())
    objs = json.loads((clip_dir / f"{fid:06d}.objects.json").read_text())
    out_imgs, out_masks, out_cams = {}, {}, {}
    for eye_key, eye_name in (("1201-1", "left"), ("1201-2", "right")):
        raw = cv2.imread(str(clip_dir / f"{fid:06d}.image_{eye_key}.jpg"))
        if raw.ndim == 2:
            raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mask_raw = np.zeros(raw.shape[:2], dtype=np.uint8)
        for oid in obj_ids:
            m_o = target_modal_mask(objs, oid, eye_key, raw.shape[:2])
            mask_raw = np.maximum(mask_raw, m_o)
        src_cam = make_camera(cams[eye_key]["calibration"], calibration, SE3)
        focal = 180.0
        dst_cam = calibration.get_linear_camera_calibration(W, H, focal, eye_name, src_cam.get_transform_device_camera())
        img_lin = calibration.distort_by_calibration(raw, dst_cam, src_cam)
        msk_lin = calibration.distort_by_calibration(mask_raw, dst_cam, src_cam)
        msk_bin = ((msk_lin > 127).astype(np.uint8) * 255)
        wfc = se3_matrix(cams[eye_key]["T_world_from_camera"])
        cfw = np.linalg.inv(wfc)
        out_imgs[eye_name] = img_lin
        out_masks[eye_name] = msk_bin
        out_cams[eye_name] = {"wfc": wfc, "cfw": cfw, "fx": focal, "fy": focal, "cx": W / 2.0, "cy": H / 2.0}
    return out_imgs, out_masks, out_cams


def fit_table_plane(clip_dir: Path) -> dict:
    zs, xs, ys = [], [], []
    for fid in range(0, 150, 5):
        objs = json.loads((clip_dir / f"{fid:06d}.objects.json").read_text())
        for oid, arr in objs.items():
            if isinstance(arr, list) and arr and "T_world_from_object" in arr[0]:
                t = arr[0]["T_world_from_object"]["translation_xyz"]
                xs.append(t[0]); ys.append(t[1]); zs.append(t[2])
    z_plane = float(np.percentile(zs, 20)) - 0.04
    return {"origin": np.array([float(np.median(xs)), float(np.median(ys)), z_plane], np.float64),
            "normal": np.array([0.0, 0.0, 1.0], np.float64)}


def ray_plane_points(cam: dict, plane: dict):
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    dirs_c = np.stack([(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], np.ones_like(u)], axis=-1)
    R, o = cam["wfc"][:3, :3], cam["wfc"][:3, 3]
    dirs_w = np.einsum("ij,hwj->hwi", R, dirs_c)
    denom = np.einsum("hwi,i->hw", dirs_w, plane["normal"])
    num = float(np.dot(plane["origin"] - o, plane["normal"]))
    t = np.where(np.abs(denom) > 1e-6, num / np.where(np.abs(denom) > 1e-6, denom, 1.0), -1.0)
    valid = (t > 0.05) & (t < 4.0)
    pts = o[None, None, :] + dirs_w * np.where(valid, t, 0.0)[..., None]
    return pts, valid


def sample_from_source(src: dict, eye: str, pts: np.ndarray):
    cam = src["cams"][eye]
    flat = pts.reshape(-1, 3)
    ph = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    pc = (cam["cfw"] @ ph.T).T
    z = pc[:, 2].reshape(H, W)
    u = (cam["fx"] * pc[:, 0] / np.maximum(pc[:, 2], 1e-6) + cam["cx"]).reshape(H, W).astype(np.float32)
    v = (cam["fy"] * pc[:, 1] / np.maximum(pc[:, 2], 1e-6) + cam["cy"]).reshape(H, W).astype(np.float32)
    in_f = (z > 0.05) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    col = cv2.remap(src["imgs"][eye], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    val = cv2.remap(src["valids"][eye], u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 127
    return col, in_f & val


def pose_score(a: np.ndarray, b: np.ndarray) -> float:
    t = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rel = a[:3, :3].T @ b[:3, :3]
    r = math.degrees(math.acos(float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))))
    return t + 0.01 * r


def warp_l2r(left_img: np.ndarray, cams: dict, pts_r: np.ndarray, pval_r: np.ndarray):
    cam_l = cams["left"]
    flat = pts_r.reshape(-1, 3)
    ph = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    pl = (cam_l["cfw"] @ ph.T).T
    z = pl[:, 2].reshape(H, W)
    u = (cam_l["fx"] * pl[:, 0] / np.maximum(pl[:, 2], 1e-6) + cam_l["cx"]).reshape(H, W).astype(np.float32)
    v = (cam_l["fy"] * pl[:, 1] / np.maximum(pl[:, 2], 1e-6) + cam_l["cy"]).reshape(H, W).astype(np.float32)
    valid = pval_r & (z > 0.05) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    warped = cv2.remap(left_img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, valid


def bino_l1(out_l, out_r, mask_r, cams, pts_r, pval_r) -> float:
    w_l, val = warp_l2r(out_l, cams, pts_r, pval_r)
    m = mask_r & val
    if int(m.sum()) < 20:
        return float("nan")
    return float(np.abs(w_l[m].astype(np.float32) - out_r[m].astype(np.float32)).mean())


def flicker_l1(prev_img, prev_cam, curr_img, curr_mask, pts_curr, pval_curr) -> float:
    if prev_img is None:
        return float("nan")
    flat = pts_curr.reshape(-1, 3)
    ph = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    pp = (prev_cam["cfw"] @ ph.T).T
    z = pp[:, 2].reshape(H, W)
    u = (prev_cam["fx"] * pp[:, 0] / np.maximum(pp[:, 2], 1e-6) + prev_cam["cx"]).reshape(H, W).astype(np.float32)
    v = (prev_cam["fy"] * pp[:, 1] / np.maximum(pp[:, 2], 1e-6) + prev_cam["cy"]).reshape(H, W).astype(np.float32)
    val = pval_curr & (z > 0.05) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    warped = cv2.remap(prev_img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = curr_mask & val
    if int(m.sum()) < 20:
        return float("nan")
    return float(np.abs(warped[m].astype(np.float32) - curr_img[m].astype(np.float32)).mean())


def telea(bgr: np.ndarray, hole: np.ndarray) -> np.ndarray:
    if not np.any(hole):
        return bgr.copy()
    return cv2.inpaint(bgr, (hole.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)


def draw_panel(tag: str, fid: int, img_l, mask_l, res_l, per_l, bino_l, bino_r, prov_l):
    inp = img_l.copy()
    cnts, _ = cv2.findContours((mask_l.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(inp, cnts, -1, (0, 230, 255), 2)
    prov_vis = img_l.copy()
    prov_vis[prov_l == 1] = (46, 204, 113)   # green anchor
    prov_vis[prov_l == 2] = (230, 126, 34)   # blue (BGR) handoff -> wait BGR blue is (230,126,34)
    prov_vis[prov_l == 3] = (34, 126, 255)   # orange fallback
    prov_vis = cv2.addWeighted(img_l, 0.35, prov_vis, 0.65, 0)
    tiles = [
        (inp, f"{tag} f{fid} Input+Mask"),
        (res_l, "Resident-Global (1 src)"),
        (per_l, "Persistence Handoff"),
        (bino_l, "Hybrid Bino-MI-GAN (L)"),
        (bino_r, "Hybrid Bino-MI-GAN (R)"),
        (prov_vis, "Provenance (G=Anc B=Hand O=FB)"),
    ]
    out_tiles = []
    for im, label in tiles:
        c = im.copy()
        cv2.rectangle(c, (0, 0), (W, 20), (20, 20, 20), -1)
        cv2.putText(c, label, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
        out_tiles.append(c)
    return np.concatenate(out_tiles, axis=1)


def run_track(track_name: str, clip_name: str, obj_ids: list[str], kind: str, migan: MiganRunner):
    clip_dir = HOT3D_ROOT / clip_name
    plane = fit_table_plane(clip_dir)
    bank = []
    methods = [
        "resident_global", "persistence_handoff", "telea_pure", "migan_pure",
        "hybrid_indep_telea", "hybrid_bino_telea", "hybrid_indep_migan", "hybrid_bino_migan",
    ]
    rec = {m: {"obs": [], "reapp": [], "reapp_gt20": 0, "bino_l1": [], "flick": [], "ms": []} for m in methods}
    prev = {m: (None, None) for m in methods}
    prev_anchor_id = None
    best_qual = (-1.0, None)
    n_eval = 0

    for fid in range(0, 150, 2):
        imgs, masks, cams = rectify_pair(clip_dir, fid, obj_ids)
        ml = masks["left"] > 127
        mr = masks["right"] > 127
        pts_l, pv_l = ray_plane_points(cams["left"], plane)
        pts_r, pv_r = ray_plane_points(cams["right"], plane)

        if int(ml.sum()) >= 150 and int(mr.sum()) >= 150 and len(bank) >= 1:
            n_eval += 1
            # Evaluate all bank sources
            cands = []
            for src in bank:
                cl, vl = sample_from_source(src, "left", pts_l)
                cr, vr = sample_from_source(src, "right", pts_r)
                cov_l = float((vl & ml).sum()) / max(int(ml.sum()), 1)
                cov_r = float((vr & mr).sum()) / max(int(mr.sum()), 1)
                cov = min(cov_l, cov_r)
                ps = max(pose_score(cams["left"]["wfc"], src["cams"]["left"]["wfc"]),
                         pose_score(cams["right"]["wfc"], src["cams"]["right"]["wfc"]))
                score = 2.0 * (1.0 - cov) + min(ps, 0.5)
                cands.append((score, cov, ps, src["fid"], cl, vl, cr, vr))
            # Resident pool K=4: greedy coverage
            pool = []
            rem_l, rem_r = ml.copy(), mr.copy()
            used_ids = set()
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

            # 1. Resident-Global (best single in pool)
            rg = min(pool, key=lambda c: c[0])
            rg_l = imgs["left"].copy(); rg_l[ml & rg[5]] = rg[4][ml & rg[5]]
            rg_r = imgs["right"].copy(); rg_r[mr & rg[7]] = rg[6][mr & rg[7]]
            rg_obs = min(float((ml & rg[5]).sum()) / ml.sum(), float((mr & rg[7]).sum()) / mr.sum())

            # 2. Persistence-First Handoff
            anchor = rg
            if prev_anchor_id is not None:
                for c in pool:
                    if c[3] == prev_anchor_id and c[0] <= rg[0] + HYST_DELTA:
                        anchor = c
                        break
            prev_anchor_id = anchor[3]
            per_l = imgs["left"].copy(); per_r = imgs["right"].copy()
            obs_l = np.zeros_like(ml); obs_r = np.zeros_like(mr)
            prov_l = np.zeros((H, W), dtype=np.uint8)
            a_ml = ml & anchor[5]; a_mr = mr & anchor[7]
            per_l[a_ml] = anchor[4][a_ml]; obs_l[a_ml] = True; prov_l[a_ml] = 1
            per_r[a_mr] = anchor[6][a_mr]; obs_r[a_mr] = True
            if anchor[1] < 0.99:
                others = sorted([c for c in pool if c[3] != anchor[3]], key=lambda c: c[2])
                for c in others:
                    gl = ml & (~obs_l) & c[5]
                    gr = mr & (~obs_r) & c[7]
                    per_l[gl] = c[4][gl]; obs_l[gl] = True; prov_l[gl] = 2
                    per_r[gr] = c[6][gr]; obs_r[gr] = True
            per_obs = min(float(obs_l.sum()) / ml.sum(), float(obs_r.sum()) / mr.sum())
            gap_l = ml & (~obs_l)
            gap_r = mr & (~obs_r)
            prov_l[gap_l] = 3

            # 3. Telea pure & MI-GAN pure
            tp_l = telea(imgs["left"], ml); tp_r = telea(imgs["right"], mr)
            mp_l, ms_mpl = migan.inpaint_bgr(imgs["left"], ml)
            mp_r, ms_mpr = migan.inpaint_bgr(imgs["right"], mr)

            # 4. Hybrid Indep-Telea & Bino-Telea
            hit_l = telea(per_l, gap_l); hit_r = telea(per_r, gap_r)
            hbt_l = hit_l
            hbt_r = per_r.copy()
            if np.any(gap_r):
                wl_t, wv_t = warp_l2r(hbt_l, cams, pts_r, pv_r)
                wfill = gap_r & wv_t
                hbt_r[wfill] = wl_t[wfill]
                sliver = gap_r & (~wv_t)
                if np.any(sliver):
                    hbt_r = telea(hbt_r, sliver)

            # 5. Hybrid Indep-MI-GAN & Bino-MI-GAN
            him_l, ms_iml = migan.inpaint_bgr(per_l, gap_l)
            him_r, ms_imr = migan.inpaint_bgr(per_r, gap_r)
            hbm_l = him_l
            hbm_r = per_r.copy()
            ms_hbm = ms_iml
            if np.any(gap_r):
                wl_m, wv_m = warp_l2r(hbm_l, cams, pts_r, pv_r)
                wfill = gap_r & wv_m
                hbm_r[wfill] = wl_m[wfill]
                sliver = gap_r & (~wv_m)
                if np.any(sliver):
                    hbm_r, ms_sl = migan.inpaint_bgr(hbm_r, sliver)
                    ms_hbm += ms_sl

            outs = {
                "resident_global": (rg_l, rg_r, rg_obs, 1.0 - rg_obs, 0.0),
                "persistence_handoff": (per_l, per_r, per_obs, 1.0 - per_obs, 0.0),
                "telea_pure": (tp_l, tp_r, 0.0, 0.0, 0.0),
                "migan_pure": (mp_l, mp_r, 0.0, 0.0, ms_mpl + ms_mpr),
                "hybrid_indep_telea": (hit_l, hit_r, per_obs, 0.0, 0.0),
                "hybrid_bino_telea": (hbt_l, hbt_r, per_obs, 0.0, 0.0),
                "hybrid_indep_migan": (him_l, him_r, per_obs, 0.0, ms_iml + ms_imr),
                "hybrid_bino_migan": (hbm_l, hbm_r, per_obs, 0.0, ms_hbm),
            }
            for m, (ol, or_, obs_c, reapp_c, ms_c) in outs.items():
                bl = bino_l1(ol, or_, mr, cams, pts_r, pv_r)
                fl = flicker_l1(prev[m][0], prev[m][1], ol, ml, pts_l, pv_l)
                rec[m]["obs"].append(obs_c)
                rec[m]["reapp"].append(reapp_c)
                if reapp_c > 0.20:
                    rec[m]["reapp_gt20"] += 1
                if not math.isnan(bl):
                    rec[m]["bino_l1"].append(bl)
                if not math.isnan(fl):
                    rec[m]["flick"].append(fl)
                rec[m]["ms"].append(ms_c)
                prev[m] = (ol, cams["left"])

            gain = per_obs - rg_obs
            if gain > best_qual[0] and per_obs > 0.45 and int(ml.sum()) > 1200:
                best_qual = (gain, (fid, imgs["left"], ml, rg_l, per_l, hbm_l, hbm_r, prov_l,
                                    float(rg_obs), float(per_obs),
                                    bino_l1(rg_l, rg_r, mr, cams, pts_r, pv_r),
                                    bino_l1(hbm_l, hbm_r, mr, cams, pts_r, pv_r)))

        # Strictly causal admission of raw frame with dilated target exclusion
        if fid % 4 == 0:
            k9 = np.ones((9, 9), np.uint8)
            vl = ((cv2.dilate(masks["left"], k9) == 0).astype(np.uint8) * 255)
            vr = ((cv2.dilate(masks["right"], k9) == 0).astype(np.uint8) * 255)
            bank.append({"fid": fid, "imgs": imgs, "valids": {"left": vl, "right": vr}, "cams": cams})

    summary = {"track": track_name, "clip": clip_name, "obj_ids": obj_ids, "kind": kind, "n_pairs": n_eval, "methods": {}}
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
        fid, il, ml, rgl, perl, hbml, hbmr, provl, rgo, pero, bl_rg, bl_hb = best_qual[1]
        panel = draw_panel(track_name, fid, il, ml, rgl, perl, hbml, hbmr, provl)
        cv2.imwrite(str(OUT_DIR / f"qual_{track_name}.png"), panel)
        summary["best_qual"] = {
            "fid": int(fid), "rg_obs": rgo, "per_obs": pero, "handoff_gain": pero - rgo,
            "rg_bino_l1": bl_rg, "hbm_bino_l1": bl_hb,
        }
    print(f"[{track_name}] n={n_eval} | RG obs={summary['methods']['resident_global']['obs_mean']*100:.1f}% -> Per={summary['methods']['persistence_handoff']['obs_mean']*100:.1f}% | BinoL1: RG={summary['methods']['resident_global']['bino_l1_p50']:.2f}, IndepMG={summary['methods']['hybrid_indep_migan']['bino_l1_p50']:.2f}, BinoMG={summary['methods']['hybrid_bino_migan']['bino_l1_p50']:.2f}", flush=True)
    return summary


def main():
    t0 = time.time()
    migan = MiganRunner(MODEL_PATH)
    tracks_out = []
    for tname, cname, oids, kind in TRACKS:
        tracks_out.append(run_track(tname, cname, oids, kind, migan))

    def agg(subset):
        methods = list(subset[0]["methods"].keys())
        out = {"n_tracks": len(subset), "total_pairs": sum(t["n_pairs"] for t in subset), "methods": {}}
        for m in methods:
            out["methods"][m] = {
                "obs_mean": float(np.mean([t["methods"][m]["obs_mean"] for t in subset])),
                "reapp_gt20_total": int(sum(t["methods"][m]["reapp_gt20"] for t in subset)),
                "bino_l1_mean_of_p50": float(np.nanmean([t["methods"][m]["bino_l1_p50"] for t in subset])),
                "flick_mean_of_p50": float(np.nanmean([t["methods"][m]["flick_p50"] for t in subset])),
                "ms_mean": float(np.mean([t["methods"][m]["ms_mean"] for t in subset])),
            }
        return out

    result = {
        "wall_seconds": round(time.time() - t0, 1),
        "tracks": tracks_out,
        "aggregate_all9": agg(tracks_out),
        "aggregate_single7": agg([t for t in tracks_out if t["kind"] == "single"]),
        "aggregate_multi2": agg([t for t in tracks_out if t["kind"] == "multi"]),
    }
    (OUT_DIR / "hot3d_comprehensive_summary.json").write_text(json.dumps(result, indent=2))
    print("DONE Exp08 in", result["wall_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
