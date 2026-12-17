"""WSR 2027 offline binocular dynamic diminished reality evaluation harness (v2).

Upgrades over v1 based on first-principles diagnosis of exp01:
  1. Pixel-Verified Persistence-First Handoff (r003):
     - Locks a shared stereo anchor source with pose+coverage hysteresis (preventing
       stale-anchor drift while avoiding tile fragmentation).
     - Never discards valid anchor pixels due to coarse tile thresholds; fills ONLY
       uncovered gap pixels from complementary resident sources (strictly >= single-source coverage).
  2. Pose-Reprojected Hold + Binocular-Consistent Explicit Fallback (r004):
     - Reprojects the last committed shared observation state across short tracking
       interruptions (up to max_hold_frames) before falling back.
     - For genuinely unobserved pixels, synthesizes on the primary eye and warps onto
       the secondary eye through the calibrated surface so fallback pixels remain
       binocularly consistent (eliminating stereo rivalry), while strictly labeling
       every pixel as Observed vs. Fallback with 0% write-back to history memory.
  3. Also compares against precomputed offline ProPainter (same 763 dynamic frames).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

import os
import struct

_RMM4_REQUEST = struct.Struct("<4sHHIII")
_RMM4_MAGIC = b"RMM4"
_RMM4_VERSION = 4
_RMM4_MAX_BODY = 32_000_000


def decode_request(body: bytes) -> tuple[dict, bytes, bytes]:
    if len(body) < _RMM4_REQUEST.size:
        raise ValueError("truncated stereo frame request")
    magic, version, flags, header_size, left_size, right_size = _RMM4_REQUEST.unpack_from(body)
    if magic != _RMM4_MAGIC or version != _RMM4_VERSION or flags != 0:
        raise ValueError("unsupported stereo frame request header")
    total = _RMM4_REQUEST.size + header_size + left_size + right_size
    if header_size <= 0 or left_size <= 0 or right_size <= 0 or total != len(body):
        raise ValueError("invalid stereo frame request section lengths")
    if total > _RMM4_MAX_BODY:
        raise ValueError("stereo frame request exceeds size limit")
    cursor = _RMM4_REQUEST.size
    header = json.loads(body[cursor : cursor + header_size])
    cursor += header_size
    left = body[cursor : cursor + left_size]
    cursor += left_size
    return header, left, body[cursor : cursor + right_size]


def decode_jpeg(value: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid JPEG payload")
    return image


def sample_source(source: dict, eye: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = source[eye + "_image"]
    validity = source[eye + "_validity"]
    camera_from_world = np.asarray(
        source["record"][eye + "_camera_from_world"], np.float64
    ).reshape(4, 4)
    intrinsics = source["record"][eye + "_intrinsics"]
    flat = points.reshape(-1, 3)
    homogeneous = np.column_stack((flat, np.ones(len(flat), np.float64)))
    camera = (camera_from_world @ homogeneous.T).T[:, :3]
    fx, fy, cx, cy = map(float, intrinsics)
    z = camera[:, 2]
    map_x = (fx * camera[:, 0] / np.maximum(z, 1e-8) + cx).reshape(points.shape[:2]).astype(np.float32)
    map_y = (fy * camera[:, 1] / np.maximum(z, 1e-8) + cy).reshape(points.shape[:2]).astype(np.float32)
    sampled = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    sampled_validity = cv2.remap(validity, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    in_front = (z > 0.05).reshape(points.shape[:2])
    return sampled, in_front & (sampled_validity > 0)


def world_points(camera: dict, surface: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    camera_from_world = np.asarray(camera["camera_from_world"], np.float64).reshape(4, 4)
    world_from_camera = np.linalg.inv(camera_from_world)
    fx, fy, cx, cy = map(float, camera["intrinsics"])
    yy, xx = np.indices((height, width), dtype=np.float64)
    rays_camera = np.stack(((xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)), axis=2).reshape(-1, 3)
    eye = world_from_camera[:3, 3]
    rays_world = (world_from_camera[:3, :3] @ rays_camera.T).T
    origin = np.asarray(surface["origin_world"], np.float64)
    normal = np.asarray(surface["normal_world"], np.float64)
    denominator = rays_world @ normal
    numerator = float((origin - eye) @ normal)
    distance = np.full(len(rays_world), np.nan, np.float64)
    valid = np.abs(denominator) > 1e-8
    distance[valid] = numerator / denominator[valid]
    valid &= distance > 0
    points = eye + rays_world * distance[:, None]
    return points.reshape(height, width, 3), valid.reshape(height, width)


RMM4_SURFACE = {
    "origin_world": [0.03748543267522918, 0.7321074922416081, 0.4135924800430041],
    "axis_u_world": [1.0, 0.0, 0.0],
    "axis_v_world": [0.0, 0.0, -1.0],
    "normal_world": [0.0, 1.0, 0.0],
    "extent_m": 0.6,
    "atlas_size": 512,
    "tile_texels": 16,
    "tile_count": 32,
    "revision": 1,
}

EVAL_PHASES = {"place_target", "hold_target", "move_target", "look_away_return"}
MAX_TRANSLATION_M = 0.08
MAX_ROTATION_DEG = 12.0
MAX_BACKGROUND_MAE = 20.0
MIN_REF_MASK_COV = 0.80
REF_CANDIDATES = 6
TILE_N = 32
HISTORY_BUDGET = 4


def parse_camera_meta(request: dict, eye: str) -> dict:
    item = json.loads(request[f"{eye}_metadata_json"])
    wfc = np.asarray(item["world_from_camera_opencv"], np.float64).reshape(4, 4)
    cfw = np.linalg.inv(wfc)
    return {
        "world_from_camera": wfc,
        "camera_from_world": cfw.reshape(-1).tolist(),
        "cfw_mat": cfw,
        "intrinsics": [float(item["fx"]), float(item["fy"]), float(item["cx"]), float(item["cy"])],
    }


def pose_distance(pose_a: np.ndarray, pose_b: np.ndarray) -> tuple[float, float]:
    trans = float(np.linalg.norm(pose_a[:3, 3] - pose_b[:3, 3]))
    rel = pose_a[:3, :3].T @ pose_b[:3, :3]
    cos_val = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    return trans, math.degrees(math.acos(cos_val))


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
    m = 8
    y0, y1 = max(0, int(ys.min()) - m), min(ref.shape[0], int(ys.max()) + m + 1)
    x0, x1 = max(0, int(xs.min()) - m), min(ref.shape[1], int(xs.max()) + m + 1)
    if (y1 - y0) < 7 or (x1 - x0) < 7:
        return None
    _, smap = structural_similarity(
        ref[y0:y1, x0:x1], est[y0:y1, x0:x1], channel_axis=2, data_range=255, full=True
    )
    if smap.ndim == 3:
        smap = smap.mean(axis=2)
    return float(np.mean(smap[mask[y0:y1, x0:x1]]))


def world_to_tile_uv(points: np.ndarray, surface: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = np.asarray(surface["origin_world"], np.float64)
    axis_u = np.asarray(surface["axis_u_world"], np.float64)
    axis_v = np.asarray(surface["axis_v_world"], np.float64)
    half = float(surface["extent_m"]) * 0.5
    rel = points - origin[None, None, :]
    u = np.sum(rel * axis_u[None, None, :], axis=2)
    v = np.sum(rel * axis_v[None, None, :], axis=2)
    inside = (np.abs(u) <= half) & (np.abs(v) <= half)
    tx = np.clip(((u + half) / (2.0 * half) * TILE_N).astype(np.int32), 0, TILE_N - 1)
    ty = np.clip(((v + half) / (2.0 * half) * TILE_N).astype(np.int32), 0, TILE_N - 1)
    return ty, tx, inside


def make_source_entry(
    source_id: int,
    pair_id: int,
    phase: str,
    cam_left: dict,
    cam_right: dict,
    img_left: np.ndarray,
    img_right: np.ndarray,
    excl_left: np.ndarray,
    excl_right: np.ndarray,
) -> dict:
    kernel = np.ones((9, 9), np.uint8)
    val_l = np.where(cv2.dilate(excl_left.astype(np.uint8), kernel) > 0, 0, 255).astype(np.uint8)
    val_r = np.where(cv2.dilate(excl_right.astype(np.uint8), kernel) > 0, 0, 255).astype(np.uint8)
    cov_eyes = []
    for cam, val in ((cam_left, val_l), (cam_right, val_r)):
        pts, pvalid = world_points(cam, RMM4_SURFACE, val.shape)
        ty, tx, in_b = world_to_tile_uv(pts, RMM4_SURFACE)
        good = pvalid & in_b & (val > 0)
        total = pvalid & in_b
        g_cnt = np.bincount((ty[good] * TILE_N + tx[good]).ravel(), minlength=TILE_N * TILE_N)
        t_cnt = np.bincount((ty[total] * TILE_N + tx[total]).ravel(), minlength=TILE_N * TILE_N)
        cov_eyes.append(np.where(t_cnt > 0, g_cnt / np.maximum(t_cnt, 1), 0.0).reshape(TILE_N, TILE_N))
    return {
        "source_id": source_id,
        "pair_id": pair_id,
        "phase": phase,
        "is_fallback": False,
        "pose_left": cam_left["world_from_camera"],
        "pose_right": cam_right["world_from_camera"],
        "record": {
            "left_camera_from_world": cam_left["camera_from_world"],
            "left_intrinsics": cam_left["intrinsics"],
            "right_camera_from_world": cam_right["camera_from_world"],
            "right_intrinsics": cam_right["intrinsics"],
        },
        "left_image": img_left,
        "right_image": img_right,
        "left_validity": val_l,
        "right_validity": val_r,
        "tile_cov": np.minimum(cov_eyes[0], cov_eyes[1]).astype(np.float32),
    }


def select_reference(
    originals: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    geom: dict,
    cur_pose: np.ndarray,
    references: list[dict],
) -> dict | None:
    ranked = []
    for ref in references:
        t_m, r_d = pose_distance(cur_pose, ref["pose_left"])
        if t_m <= MAX_TRANSLATION_M and r_d <= MAX_ROTATION_DEG:
            ranked.append((t_m + 0.01 * r_d, t_m, r_d, ref))
    ranked.sort(key=lambda x: x[0])
    best = None
    for _, t_m, r_d, ref in ranked[:REF_CANDIDATES]:
        errs, covs = [], []
        warped, valids = {}, {}
        for eye in ("left", "right"):
            pts, pvalid, _, _, _ = geom[eye]
            col, valid = sample_source(ref, eye, pts)
            valid &= pvalid
            dil = cv2.dilate((masks[eye] > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            bg = valid & ~dil
            if int(np.count_nonzero(bg)) < 1000:
                break
            diff = np.abs(originals[eye].astype(np.int16) - col.astype(np.int16)).mean(axis=2)
            errs.append(float(np.median(diff[bg])))
            tgt = masks[eye] > 0
            covs.append(float(np.count_nonzero(valid & tgt) / max(int(np.count_nonzero(tgt)), 1)))
            warped[eye], valids[eye] = col, valid
        if len(errs) != 2:
            continue
        score = float(np.median(errs))
        if best is None or score < best["bg_mae"]:
            best = {
                "ref_pair_id": ref["pair_id"],
                "trans_m": t_m,
                "rot_deg": r_d,
                "bg_mae": score,
                "ref_cov": min(covs),
                "warped": warped,
                "valids": valids,
            }
    if best is None or best["bg_mae"] > MAX_BACKGROUND_MAE or best["ref_cov"] < MIN_REF_MASK_COV:
        return None
    return best


def project_pool(
    masks: dict[str, np.ndarray],
    cams: dict[str, dict],
    geom: dict,
    pool: list[dict],
) -> dict[int, dict]:
    projs = {}
    for src in pool:
        sid = src["source_id"]
        item = {"source_id": sid, "phase": src["phase"], "pair_id": src["pair_id"], "eyes": {}}
        for eye in ("left", "right"):
            pts, pvalid, _, _, _ = geom[eye]
            col, ev = sample_source(src, eye, pts)
            valid = ev & pvalid & (masks[eye] > 0)
            tgt_px = max(int(np.count_nonzero(masks[eye] > 0)), 1)
            t_m, r_d = pose_distance(cams[eye]["world_from_camera"], src[f"pose_{eye}"])
            item["eyes"][eye] = {
                "colour": col,
                "valid": valid,
                "coverage": float(np.count_nonzero(valid) / tgt_px),
                "pose_score": t_m + 0.01 * r_d,
            }
        projs[sid] = item
    return projs


def warp_left_to_right_via_plane(
    left_img: np.ndarray,
    cams: dict[str, dict],
    geom_right: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp primary (left) eye image onto secondary (right) eye through the calibrated plane."""
    pts_r, pvalid_r, _, _, _ = geom_right
    h, w = left_img.shape[:2]
    cfw_l = cams["left"]["cfw_mat"]
    fx, fy, cx, cy = cams["left"]["intrinsics"]
    flat = pts_r.reshape(-1, 3)
    pts_h = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    pl = (cfw_l @ pts_h.T).T
    z = pl[:, 2].reshape(h, w)
    u = (fx * pl[:, 0] / np.maximum(pl[:, 2], 1e-6) + cx).reshape(h, w).astype(np.float32)
    v = (fy * pl[:, 1] / np.maximum(pl[:, 2], 1e-6) + cy).reshape(h, w).astype(np.float32)
    valid = pvalid_r & (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    warped = cv2.remap(left_img, u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped, valid


def binocular_consistent_fallback(
    outs: dict[str, np.ndarray],
    obs_filled: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cams: dict[str, dict],
    geom: dict,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fill unobserved gaps with primary-eye inpainting warped onto secondary eye for stereo consistency."""
    res_outs = {e: outs[e].copy() for e in ("left", "right")}
    fb_masks = {}
    gap_l = (masks["left"] > 0) & ~obs_filled["left"]
    gap_r = (masks["right"] > 0) & ~obs_filled["right"]

    if np.any(gap_l):
        inp_l = cv2.inpaint(res_outs["left"], (gap_l.astype(np.uint8) * 255), 5.0, cv2.INPAINT_TELEA)
        res_outs["left"][gap_l] = inp_l[gap_l]

    if np.any(gap_r):
        warped_from_l, w_valid = warp_left_to_right_via_plane(res_outs["left"], cams, geom["right"])
        proj_fill = gap_r & w_valid
        res_outs["right"][proj_fill] = warped_from_l[proj_fill]
        rem_r = gap_r & ~proj_fill
        if np.any(rem_r):
            inp_r = cv2.inpaint(res_outs["right"], (rem_r.astype(np.uint8) * 255), 5.0, cv2.INPAINT_TELEA)
            res_outs["right"][rem_r] = inp_r[rem_r]

    fb_masks["left"] = gap_l
    fb_masks["right"] = gap_r
    return res_outs, fb_masks


def compute_binocular_consistency(
    out_left: np.ndarray,
    out_right: np.ndarray,
    mask_left: np.ndarray,
    cams: dict[str, dict],
    geom_left: tuple,
) -> float | None:
    pts_l, pvalid_l, _, _, _ = geom_left
    h, w = out_left.shape[:2]
    tgt = (mask_left > 0) & pvalid_l
    if int(np.count_nonzero(tgt)) < 32:
        return None
    cfw_r = cams["right"]["cfw_mat"]
    fx, fy, cx, cy = cams["right"]["intrinsics"]
    pts_flat = pts_l[tgt]
    pts_h = np.concatenate([pts_flat, np.ones((len(pts_flat), 1))], axis=1)
    pr = (cfw_r @ pts_h.T).T
    z = pr[:, 2]
    ui = np.rint(fx * pr[:, 0] / np.maximum(z, 1e-6) + cx).astype(np.int32)
    vi = np.rint(fy * pr[:, 1] / np.maximum(z, 1e-6) + cy).astype(np.int32)
    in_r = (z > 0.05) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    if int(np.count_nonzero(in_r)) < 32:
        return None
    return float(np.mean(np.abs(out_left[tgt][in_r].astype(np.float64) - out_right[vi[in_r], ui[in_r]].astype(np.float64))))


def compute_temporal_flicker(
    prev_out: np.ndarray,
    prev_cam: dict,
    cur_out: np.ndarray,
    cur_mask: np.ndarray,
    geom_cur: tuple,
) -> float | None:
    pts, pvalid, _, _, _ = geom_cur
    h, w = cur_out.shape[:2]
    tgt = (cur_mask > 0) & pvalid
    if int(np.count_nonzero(tgt)) < 32:
        return None
    cfw_p = prev_cam["cfw_mat"]
    fx, fy, cx, cy = prev_cam["intrinsics"]
    pts_flat = pts[tgt]
    pts_h = np.concatenate([pts_flat, np.ones((len(pts_flat), 1))], axis=1)
    pp = (cfw_p @ pts_h.T).T
    z = pp[:, 2]
    ui = np.rint(fx * pp[:, 0] / np.maximum(z, 1e-6) + cx).astype(np.int32)
    vi = np.rint(fy * pp[:, 1] / np.maximum(z, 1e-6) + cy).astype(np.int32)
    in_p = (z > 0.05) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    if int(np.count_nonzero(in_p)) < 32:
        return None
    return float(np.mean(np.abs(cur_out[tgt][in_p].astype(np.float64) - prev_out[vi[in_p], ui[in_p]].astype(np.float64))))


def render_persistence_first(
    originals: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    projs: dict[int, dict],
    anchor: int,
    cov_lock_thresh: float = 0.99,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], set[int]]:
    """Render anchor source first (pixel-verified), then fill ONLY uncovered gaps from other resident sources."""
    outs = {}
    filled = {}
    used = {anchor}
    # Rank complementary sources by pose proximity
    others = sorted(
        [s for s in projs if s != anchor],
        key=lambda s: (max(projs[s]["eyes"]["left"]["pose_score"], projs[s]["eyes"]["right"]["pose_score"]), s),
    )
    anchor_cov = min(projs[anchor]["eyes"]["left"]["coverage"], projs[anchor]["eyes"]["right"]["coverage"])
    for eye in ("left", "right"):
        o = originals[eye].copy()
        v = projs[anchor]["eyes"][eye]["valid"].copy()
        o[v] = projs[anchor]["eyes"][eye]["colour"][v]
        if anchor_cov < cov_lock_thresh:
            for sid in others:
                gap = (masks[eye] > 0) & ~v & projs[sid]["eyes"][eye]["valid"]
                if np.any(gap):
                    o[gap] = projs[sid]["eyes"][eye]["colour"][gap]
                    v |= gap
                    used.add(sid)
        outs[eye] = o
        filled[eye] = v
    return outs, filled, used


def render_tile_legacy(
    originals: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    projs: dict[int, dict],
    geom: dict,
    tile_assign: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], set[int]]:
    outs, filled, used = {}, {}, set()
    for eye in ("left", "right"):
        o = originals[eye].copy()
        fl = np.zeros(originals[eye].shape[:2], bool)
        _, pvalid, ty, tx, in_b = geom[eye]
        tgt = (masks[eye] > 0) & pvalid & in_b
        if np.any(tgt):
            pix_sid = tile_assign[ty, tx]
            for sid in np.unique(pix_sid[tgt]):
                sid = int(sid)
                if sid < 0 or sid not in projs:
                    continue
                sel = tgt & (pix_sid == sid) & projs[sid]["eyes"][eye]["valid"]
                if np.any(sel):
                    o[sel] = projs[sid]["eyes"][eye]["colour"][sel]
                    fl |= sel
                    used.add(sid)
        outs[eye], filled[eye] = o, fl
    return outs, filled, used


def run_protocol(
    protocol: str,
    rmm4_dir: Path,
    mask_root: Path,
    propainter_root: Path,
    report_path: Path,
    out_dir: Path,
    max_hold_frames: int = 8,
) -> dict:
    t0 = time.perf_counter()
    report_rows = {int(r["pair_id"]): r for r in json.loads(report_path.read_text(encoding="utf-8"))["rows"]}
    packets = sorted(rmm4_dir.glob("*.rmm4"))

    decoded = []
    references = []
    for pkt in packets:
        req, lj, rj = decode_request(pkt.read_bytes())
        pid = int(req["pair_id"])
        ph = req.get("capture_phase", "")
        cam_l = parse_camera_meta(req, "left")
        cam_r = parse_camera_meta(req, "right")
        img_l = decode_jpeg(lj)
        img_r = decode_jpeg(rj)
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
                "left_image": img_l,
                "right_image": img_r,
                "left_validity": np.full(img_l.shape[:2], 255, np.uint8),
                "right_validity": np.full(img_r.shape[:2], 255, np.uint8),
            })

    mask_cache: dict[int, dict[str, np.ndarray]] = {}
    for idx in range(763):
        pid = 255 + idx
        mask_cache[pid] = {
            "left": cv2.imread(str(mask_root / "left" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE),
            "right": cv2.imread(str(mask_root / "right" / "masks" / f"{idx:06d}.png"), cv2.IMREAD_GRAYSCALE),
        }

    # Check if precomputed ProPainter frames exist
    pp_l_dir = propainter_root / "left" / "frames"
    pp_r_dir = propainter_root / "right" / "frames"
    has_propainter = pp_l_dir.exists() and pp_r_dir.exists()

    history_bank: list[dict] = []
    next_sid = 0
    covered_union = np.zeros((TILE_N, TILE_N), np.float32)

    prev_tile_legacy = np.full((TILE_N, TILE_N), -1, np.int32)
    prev_persist_anchor: int | None = None
    prev_used_sets: dict[str, set[int]] = {}
    prev_outs: dict[str, dict[str, np.ndarray]] = {}
    prev_cams: dict[str, dict] | None = None
    last_valid_hybrid: dict | None = None
    interruption_streak = 0

    methods = [
        "resident_global",
        "per_tile_handoff",
        "persistence_handoff",
        "telea_generative",
        "hybrid_indep_fb",
        "hybrid_bino_fb",
    ]
    if has_propainter:
        methods.append("propainter_offline")

    records: list[dict] = []
    source_set_changes = {m: 0 for m in methods}
    source_set_transitions = {m: 0 for m in methods}
    cache_isolation_violations = 0

    for pid, ph, cam_l, cam_r, img_l, img_r in decoded:
        if ph in ("empty_return", "remove_target"):
            continue
        if ph == "empty_background":
            if protocol == "full_prescan" and (pid - 40) % 20 == 0:
                em = np.zeros(img_l.shape[:2], np.uint8)
                entry = make_source_entry(next_sid, pid, ph, cam_l, cam_r, img_l, img_r, em, em)
                history_bank.append(entry)
                covered_union = np.maximum(covered_union, entry["tile_cov"])
                next_sid += 1
            continue
        if ph not in EVAL_PHASES:
            continue

        originals = {"left": img_l, "right": img_r}
        masks = mask_cache[pid]
        cams = {"left": cam_l, "right": cam_r}
        geom = {}
        demand_tiles = np.zeros((TILE_N, TILE_N), bool)
        for eye in ("left", "right"):
            pts, pvalid = world_points(cams[eye], RMM4_SURFACE, originals[eye].shape[:2])
            ty, tx, in_b = world_to_tile_uv(pts, RMM4_SURFACE)
            geom[eye] = (pts, pvalid, ty, tx, in_b)
            sel = (masks[eye] > 0) & pvalid & in_b
            if np.any(sel):
                demand_tiles[ty[sel], tx[sel]] = True

        rep = report_rows.get(pid, {})
        track_authorized = bool(rep.get("replacement_safe", False))

        # Causal online admission of target-excluded real observations (strictly raw frames)
        if (pid - 255) % 6 == 0:
            entry = make_source_entry(next_sid, pid, ph, cam_l, cam_r, img_l, img_r, masks["left"] > 0, masks["right"] > 0)
            new_tiles = int(np.count_nonzero((entry["tile_cov"] >= 0.80) & (covered_union < 0.80)))
            if len(history_bank) < 4 or new_tiles >= 2 or (pid - 255) % 24 == 0:
                history_bank.append(entry)
                covered_union = np.maximum(covered_union, entry["tile_cov"])
                next_sid += 1

        # Bounded K=4 resident pool selection maximizing joint demand coverage then pose proximity
        pool: list[dict] = []
        if history_bank and np.any(demand_tiles):
            remaining = demand_tiles.copy()
            chosen: set[int] = set()
            for _ in range(min(HISTORY_BUDGET, len(history_bank))):
                best_src, best_key = None, None
                for src in history_bank:
                    if src["source_id"] in chosen:
                        continue
                    gain = int(np.count_nonzero(remaining & (src["tile_cov"] >= 0.80)))
                    tot_cov = float(np.mean(src["tile_cov"][demand_tiles]))
                    t_m, r_d = pose_distance(cams["left"]["world_from_camera"], src["pose_left"])
                    key = (-gain, -tot_cov, t_m + 0.01 * r_d, src["source_id"])
                    if best_key is None or key < best_key:
                        best_key, best_src = key, src
                if best_src is None:
                    break
                pool.append(best_src)
                chosen.add(best_src["source_id"])
                remaining &= ~(best_src["tile_cov"] >= 0.80)
        elif history_bank:
            pool = history_bank[-HISTORY_BUDGET:]

        projs = project_pool(masks, cams, geom, pool)
        ref_sel = select_reference(originals, masks, geom, cams["left"]["world_from_camera"], references)

        # ---- 1. resident_global ----
        if projs and track_authorized:
            gid = min(
                projs,
                key=lambda s: (
                    -min(projs[s]["eyes"]["left"]["coverage"], projs[s]["eyes"]["right"]["coverage"]),
                    max(projs[s]["eyes"]["left"]["pose_score"], projs[s]["eyes"]["right"]["pose_score"]),
                    s,
                ),
            )
            rg_outs, rg_filled = {}, {}
            for eye in ("left", "right"):
                o = originals[eye].copy()
                v = projs[gid]["eyes"][eye]["valid"]
                o[v] = projs[gid]["eyes"][eye]["colour"][v]
                rg_outs[eye], rg_filled[eye] = o, v
            rg_used = {gid}
        else:
            rg_outs = {e: originals[e].copy() for e in ("left", "right")}
            rg_filled = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}
            rg_used = set()

        # ---- 2. per_tile_handoff (legacy) ----
        legacy_assign = np.full((TILE_N, TILE_N), -1, np.int32)
        if projs and track_authorized:
            for ty, tx in np.argwhere(demand_tiles):
                best_sid, best_cost = -1, 1.0
                prev_s = int(prev_tile_legacy[ty, tx])
                for src in pool:
                    sid = src["source_id"]
                    cov = float(src["tile_cov"][ty, tx])
                    if cov < 0.80:
                        continue
                    pose_c = max(projs[sid]["eyes"]["left"]["pose_score"], projs[sid]["eyes"]["right"]["pose_score"])
                    cost = 0.35 * (1.0 - cov) + 0.45 * min(pose_c / 0.35, 1.0)
                    if prev_s >= 0 and prev_s != sid:
                        cost += 0.20
                    if cost < best_cost:
                        best_cost, best_sid = cost, sid
                legacy_assign[ty, tx] = best_sid
            prev_tile_legacy[demand_tiles] = legacy_assign[demand_tiles]
            leg_outs, leg_filled, leg_used = render_tile_legacy(originals, masks, projs, geom, legacy_assign)
        else:
            leg_outs = {e: originals[e].copy() for e in ("left", "right")}
            leg_filled = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}
            leg_used = set()

        # ---- 3. persistence_handoff (v2: pose+coverage hysteresis + pixel-verified gap handoff) ----
        if projs and track_authorized:
            def anchor_cost(sid: int) -> float:
                c = min(projs[sid]["eyes"]["left"]["coverage"], projs[sid]["eyes"]["right"]["coverage"])
                p = max(projs[sid]["eyes"]["left"]["pose_score"], projs[sid]["eyes"]["right"]["pose_score"])
                return 2.0 * (1.0 - c) + min(p, 0.5)

            best_anchor = min(projs, key=lambda s: (anchor_cost(s), s))
            anchor = best_anchor
            if prev_persist_anchor in projs and anchor_cost(prev_persist_anchor) <= anchor_cost(best_anchor) + 0.03:
                anchor = prev_persist_anchor
            prev_persist_anchor = anchor
            per_outs, per_filled, per_used = render_persistence_first(originals, masks, projs, anchor)
        else:
            per_outs = {e: originals[e].copy() for e in ("left", "right")}
            per_filled = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}
            per_used = set()

        # ---- 4. telea_generative ----
        tel_outs = {e: cv2.inpaint(originals[e], masks[e], 5.0, cv2.INPAINT_TELEA) for e in ("left", "right")}
        tel_obs = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}

        # ---- 5 & 6. hybrid_indep_fb & hybrid_bino_fb (pose-reprojected hold + explicit fallback) ----
        if track_authorized and projs:
            interruption_streak = 0
            last_valid_hybrid = {"pool": list(pool), "anchor": anchor}
            base_outs, base_obs, hyb_used = per_outs, per_filled, set(per_used)
        else:
            interruption_streak += 1
            if last_valid_hybrid is not None and interruption_streak <= max_hold_frames:
                h_projs = project_pool(masks, cams, geom, last_valid_hybrid["pool"])
                h_anchor = last_valid_hybrid["anchor"] if last_valid_hybrid["anchor"] in h_projs else next(iter(h_projs))
                base_outs, base_obs, hyb_used = render_persistence_first(originals, masks, h_projs, h_anchor)
            else:
                base_outs = {e: originals[e].copy() for e in ("left", "right")}
                base_obs = {e: np.zeros(originals[e].shape[:2], bool) for e in ("left", "right")}
                hyb_used = set()

        # 5a: Independent-eye Telea fallback on gaps
        hyb_ind_outs, hyb_ind_fb = {}, {}
        for eye in ("left", "right"):
            o = base_outs[eye].copy()
            gap = (masks[eye] > 0) & ~base_obs[eye]
            if np.any(gap):
                inp = cv2.inpaint(o, (gap.astype(np.uint8) * 255), 5.0, cv2.INPAINT_TELEA)
                o[gap] = inp[gap]
            hyb_ind_outs[eye], hyb_ind_fb[eye] = o, gap

        # 5b: Binocular-consistent plane-warped fallback on gaps (our full method)
        hyb_bino_outs, hyb_bino_fb = binocular_consistent_fallback(base_outs, base_obs, masks, cams, geom)

        if any(src.get("is_fallback", False) for src in history_bank):
            cache_isolation_violations += 1

        bundle = {
            "resident_global": (rg_outs, rg_filled, {e: np.zeros_like(rg_filled[e]) for e in ("left", "right")}, rg_used),
            "per_tile_handoff": (leg_outs, leg_filled, {e: np.zeros_like(leg_filled[e]) for e in ("left", "right")}, leg_used),
            "persistence_handoff": (per_outs, per_filled, {e: np.zeros_like(per_filled[e]) for e in ("left", "right")}, per_used),
            "telea_generative": (tel_outs, tel_obs, {e: masks[e] > 0 for e in ("left", "right")}, set()),
            "hybrid_indep_fb": (hyb_ind_outs, base_obs, hyb_ind_fb, hyb_used),
            "hybrid_bino_fb": (hyb_bino_outs, base_obs, hyb_bino_fb, hyb_used),
        }
        if has_propainter:
            idx = pid - 255
            pl = cv2.imread(str(pp_l_dir / f"{idx:04d}.png"))
            pr = cv2.imread(str(pp_r_dir / f"{idx:04d}.png"))
            if pl is not None and pr is not None:
                if pl.shape[:2] != originals["left"].shape[:2]:
                    pl = cv2.resize(pl, (originals["left"].shape[1], originals["left"].shape[0]))
                    pr = cv2.resize(pr, (originals["right"].shape[1], originals["right"].shape[0]))
                bundle["propainter_offline"] = (
                    {"left": pl, "right": pr},
                    tel_obs,
                    {e: masks[e] > 0 for e in ("left", "right")},
                    set(),
                )

        for m in methods:
            if m not in bundle:
                continue
            outs, obs_fl, fb_fl, used_s = bundle[m]
            if prev_used_sets.get(m):
                source_set_transitions[m] += 1
                if used_s != prev_used_sets[m]:
                    source_set_changes[m] += 1
            if used_s:
                prev_used_sets[m] = used_s

            bino_err = compute_binocular_consistency(outs["left"], outs["right"], masks["left"], cams, geom["left"])
            tl = compute_temporal_flicker(prev_outs[m]["left"], prev_cams["left"], outs["left"], masks["left"], geom["left"]) if (prev_cams and m in prev_outs) else None
            tr = compute_temporal_flicker(prev_outs[m]["right"], prev_cams["right"], outs["right"], masks["right"], geom["right"]) if (prev_cams and m in prev_outs) else None
            temp_err = None if (tl is None and tr is None) else float(np.nanmean([x for x in (tl, tr) if x is not None]))

            tgt_l, tgt_r = masks["left"] > 0, masks["right"] > 0
            obs_cov = min(
                float(np.count_nonzero(obs_fl["left"] & tgt_l) / max(int(np.count_nonzero(tgt_l)), 1)),
                float(np.count_nonzero(obs_fl["right"] & tgt_r) / max(int(np.count_nonzero(tgt_r)), 1)),
            )
            fb_cov = max(
                float(np.count_nonzero(fb_fl["left"] & tgt_l) / max(int(np.count_nonzero(tgt_l)), 1)),
                float(np.count_nonzero(fb_fl["right"] & tgt_r) / max(int(np.count_nonzero(tgt_r)), 1)),
            )
            reappear = max(
                float(np.count_nonzero((~(obs_fl["left"] | fb_fl["left"])) & tgt_l) / max(int(np.count_nonzero(tgt_l)), 1)),
                float(np.count_nonzero((~(obs_fl["right"] | fb_fl["right"])) & tgt_r) / max(int(np.count_nonzero(tgt_r)), 1)),
            )

            w_psnr, w_ssim = None, None
            if ref_sel is not None:
                p_vals, s_vals = [], []
                for eye in ("left", "right"):
                    v = (masks[eye] > 0) & ref_sel["valids"][eye]
                    pv = psnr(ref_sel["warped"][eye], outs[eye], v)
                    sv = masked_ssim(ref_sel["warped"][eye], outs[eye], v)
                    if pv is not None:
                        p_vals.append(pv)
                    if sv is not None:
                        s_vals.append(sv)
                if len(p_vals) == 2:
                    w_psnr = min(p_vals)
                if len(s_vals) == 2:
                    w_ssim = min(s_vals)

            records.append({
                "pair_id": pid,
                "phase": ph,
                "method": m,
                "track_authorized": track_authorized,
                "has_ref": ref_sel is not None,
                "worse_eye_psnr": w_psnr,
                "worse_eye_ssim": w_ssim,
                "grounded_coverage": obs_cov,
                "fallback_coverage": fb_cov,
                "reappearance_fraction": reappear,
                "binocular_l1": bino_err,
                "temporal_flicker_l1": temp_err,
                "used_source_count": len(used_s),
            })
            prev_outs[m] = outs
        prev_cams = cams

    def agg(sub: list[dict]) -> dict:
        def stat(k: str, fn):
            vals = [r[k] for r in sub if r.get(k) is not None]
            return None if not vals else round(float(fn(vals)), 4)
        return {
            "n_pairs": len(sub),
            "psnr_p50": stat("worse_eye_psnr", np.median),
            "psnr_mean": stat("worse_eye_psnr", np.mean),
            "ssim_p50": stat("worse_eye_ssim", np.median),
            "grounded_cov_mean": stat("grounded_coverage", np.mean),
            "fallback_cov_mean": stat("fallback_coverage", np.mean),
            "reappearance_mean": stat("reappearance_fraction", np.mean),
            "reappearance_frames_gt20pct": sum(1 for r in sub if r["reappearance_fraction"] > 0.20),
            "binocular_l1_p50": stat("binocular_l1", np.median),
            "binocular_l1_mean": stat("binocular_l1", np.mean),
            "temporal_flicker_p50": stat("temporal_flicker_l1", np.median),
            "multi_source_rate": round(sum(1 for r in sub if r["used_source_count"] > 1) / max(len(sub), 1), 4),
        }

    summary = {
        "protocol": protocol,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "history_bank_size": len(history_bank),
        "cache_isolation_violations": cache_isolation_violations,
        "all_ref_gated": {},
        "authorized_ref_gated": {},
        "move_target_ref_gated": {},
        "interrupted_ref_gated": {},
        "source_set_churn": {m: round(source_set_changes[m] / max(source_set_transitions[m], 1), 4) for m in methods},
    }
    for m in methods:
        mr = [r for r in records if r["method"] == m]
        summary["all_ref_gated"][m] = agg([r for r in mr if r["has_ref"]])
        summary["authorized_ref_gated"][m] = agg([r for r in mr if r["has_ref"] and r["track_authorized"]])
        summary["move_target_ref_gated"][m] = agg([r for r in mr if r["has_ref"] and r["phase"] == "move_target"])
        summary["interrupted_ref_gated"][m] = agg([r for r in mr if r["has_ref"] and not r["track_authorized"]])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_v2_{protocol}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"rows_v2_{protocol}.json").write_text(json.dumps(records) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["full_prescan", "no_prescan", "both"], default="both")
    REPO_ROOT = Path(__file__).resolve().parents[1]
    DATA_ROOT = Path(os.environ.get("VERIDR_DATA_DIR", str(REPO_ROOT / "data")))
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "deskstereo")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "offline_eval")
    args = parser.parse_args()

    rmm4_dir = args.data_dir / "capture"
    mask_root = args.data_dir / "masks"
    propainter_root = args.data_dir / "propainter_out"
    report_path = args.data_dir / "cleanplate_report.json"

    protocols = ["full_prescan", "no_prescan"] if args.protocol == "both" else [args.protocol]
    for proto in protocols:
        res = run_protocol(proto, rmm4_dir, mask_root, propainter_root, report_path, args.out_dir)
        print(f"\n=== V2 PROTOCOL: {proto} (wall={res['wall_seconds']}s, iso_viol={res['cache_isolation_violations']}) ===", flush=True)
        for split in ("all_ref_gated", "authorized_ref_gated", "move_target_ref_gated", "interrupted_ref_gated"):
            print(f"  -- {split} --", flush=True)
            for m, s in res[split].items():
                print(
                    f"    {m:20s}: n={s['n_pairs']:3d} PSNR={s['psnr_p50']} (mean={s['psnr_mean']}) "
                    f"SSIM={s['ssim_p50']} obs={s['grounded_cov_mean']:.3f} fb={s['fallback_cov_mean']:.3f} "
                    f"reapp={s['reappearance_mean']:.3f}(>{s['reappearance_frames_gt20pct']}f) "
                    f"binoL1={s['binocular_l1_p50']} flickL1={s['temporal_flicker_p50']} multi={s['multi_source_rate']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
