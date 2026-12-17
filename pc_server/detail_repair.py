"""Display-only, one-job neural repair. Never writes into a captured frame or a keyframe."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from veridr_live_engine import MiganGpuOrt, PROV_FALLBACK, ROOT

DEFAULT_LAMA_PT = Path(os.environ.get("VERIDR_LAMA_PT", str(ROOT / "weights" / "big-lama.pt")))


class LamaGpuPt:
    """Async GPU TorchScript Big-LaMa inpainter for crisp unseen-hole completion (0 write-back, display-only)."""

    _BUCKETS = (256, 320, 384, 448, 512)

    def __init__(self, pt_path: Path = DEFAULT_LAMA_PT, device: str = "cuda"):
        self.pt_path = Path(pt_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(self.pt_path), map_location=self.device).eval()
        # Pre-warm square buckets (3 calls each triggers & finishes TorchScript specialization once at startup!)
        with torch.inference_mode():
            for b in (256, 320, 384, 512):
                z_i = torch.zeros((1, 3, b, b), dtype=torch.float32, device=self.device)
                z_m = torch.zeros((1, 1, b, b), dtype=torch.float32, device=self.device)
                for _ in range(3):
                    self.model(z_i, z_m)

    @classmethod
    def _pick_bucket(cls, dim: int) -> int:
        for b in cls._BUCKETS:
            if dim <= b:
                return b
        return ((dim + 31) // 32) * 32

    @torch.inference_mode()
    def inpaint_chw(self, frame_1chw_255: torch.Tensor, mask_hw: torch.Tensor) -> torch.Tensor:
        """Inpaint [1, 3, H, W] float32 (0..255) given bool hole mask [H, W]; returns [1, 3, H, W] (0..255)."""
        _, _, h, w = frame_1chw_255.shape
        th = self._pick_bucket(h)
        tw = self._pick_bucket(w)
        # Keep square bucket when <= 512 so cuFFT/TorchScript ALWAYS hits the pre-warmed plan (0 cold JIT stall!)
        side = max(th, tw)
        if side <= 512:
            th = tw = side
        ph = th - h
        pw = tw - w
        img01 = (frame_1chw_255 * (1.0 / 255.0)).clamp(0.0, 1.0)
        msk01 = mask_hw.to(dtype=torch.float32, device=img01.device).unsqueeze(0).unsqueeze(0)
        if ph > 0 or pw > 0:
            # Clamp reflect padding strictly below (h-1, w-1) using replicate fallback if needed
            pad_mode = "reflect" if (pw < w and ph < h) else "replicate"
            img01 = F.pad(img01, (0, pw, 0, ph), mode=pad_mode)
            msk01 = F.pad(msk01, (0, pw, 0, ph), mode="constant", value=0.0)
        img_in = img01 * (1.0 - msk01)
        pred = self.model(img_in, msk01)
        if ph > 0 or pw > 0:
            pred = pred[:, :, :h, :w]
        pred_255 = (pred * 255.0).clamp(0.0, 255.0)
        return torch.where(mask_hw.unsqueeze(0).unsqueeze(0), pred_255, frame_1chw_255)


@dataclass
class Patch:
    version: int
    stamp: float
    pose: np.ndarray
    projection: np.ndarray
    rgba: torch.Tensor
    elapsed_ms: float
    checked_at: float = 0.
    exposed_border_px: int = 0


def plane_projection(wfc, intr, origin, normal, y_up=False):
    """Transform common plane coordinates to pixels. Optical +Z is forward."""
    n = np.asarray(normal, np.float64)
    if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-6:
        return None
    n = n / np.linalg.norm(n)
    a = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = origin - wfc[:3, 3]
    if abs(n @ t) < .035:
        return None
    fx, fy, cx, cy = intr
    K = np.array([[fx, 0, cx], [0, -fy if y_up else fy, cy], [0, 0, 1.]])
    return K @ wfc[:3, :3].T @ np.column_stack((a, b, t))


def local_projection(proj, box):
    x, y = box[:2]
    return np.array([[1., 0, -x], [0, 1., -y], [0, 0, 1.]]) @ proj


def continue_edge(rgb, hole):
    """Extend a strong, straight line that is visible on BOTH sides of an occlusion.
    Only produce display colours inside a missing region. Inconsistent
    colours, slopes and weak edges are left to the normal fallback.
    """
    rows,cols = np.nonzero(hole)
    if not rows.size:
        return None
    h,w = hole.shape
    x0,x1 = cols.min(),cols.max()+1
    y0,y1 = max(0,rows.min()-16), min(h,rows.max()+17)
    if x0<16 or x1>w-16 or x1-x0<25 or y1-y0<30:
        return None
    bands = [rgb[y0:y1,x0-16:x0-2],rgb[y0:y1,x1+2:x1+16]]
    colors = np.stack([np.median(b,axis=1) for b in bands])
    gray = colors.mean(2)
    delta = gray[:,4:]-gray[:,:-4]
    # Keep only edges supported across the two full strips.
    best = None
    for i in np.where(np.abs(delta[0])>30.)[0]:
        for j in np.where(np.abs(delta[1])>30.)[0]:
            if abs(j-i)>min(18, .15*(x1-x0)+2) or delta[0,i]*delta[1,j]<=0:
                continue
            if min(i,j)<6 or max(i,j)+11>=len(gray[0]):
                continue
            l=colors[0,i-4:i+9]
            r=colors[1,j-4:j+9]
            mismatch=np.abs(l-r).mean()
            if mismatch>21.:
                continue
            score=min(abs(delta[0,i]),abs(delta[1,j]))-1.5*mismatch
            if score>26 and (best is None or score>best[0]):
                best=(score,i+2,j+2)
    if best is None:
        return None
    _,i,j = best
    u = (cols-x0+9.)/(x1-x0+18.)
    dy = rows-y0-(i+u*(j-i))
    select = np.abs(dy)<10.
    if select.sum()<40:
        return None
    y,x = rows[select],cols[select]
    v=dy[select]
    f=u[select,None]
    def samples(k,c):
        index = np.clip(c+v,0.,len(gray[0])-1.001)
        a = np.floor(index).astype(int)
        return colors[k,a]+(index-a)[:,None]*(colors[k,a+1]-colors[k,a])
    line = samples(0,i)*(1.-f)+samples(1,j)*f
    alpha=np.clip((10.-np.abs(v))/5.,0.,1.)
    return y,x,line.astype(np.float32),alpha.astype(np.float32)


def stereo_support(hole, peer):
    """Allow the other eye to use a visible strip outside the inpaint.

    The warp maps the opposite ROI's missing pixels into this crop. Reject
    mismatched views, grazing projections, and anything beyond 20 pixels.
    The source mask used for inpainting remains exactly the same.
    """
    if peer is None or not hole.any():
        return hole
    missing, transform = peer
    h, w = hole.shape
    if not np.isfinite(transform).all() or not missing.any():
        return hole
    # The denominator must stay positive and finite over the warped peer ROI.
    x, y = missing.shape[1]-1, missing.shape[0]-1
    z = transform[2] @ np.array([[0,x,0,x], [0,0,y,y], [1,1,1,1]])
    if z.min() <= 1e-5:
        return hole
    area_scale = np.linalg.det(transform) / z**3
    if area_scale.min() < .4 or area_scale.max() > 2.5:
        return hole
    mapped = cv2.warpPerspective(missing.astype(np.uint8), transform, (w,h),
                                 flags=cv2.INTER_NEAREST) > 0
    common = np.count_nonzero(mapped & hole)
    if common < .65 * max(mapped.sum(), hole.sum()):
        return hole
    # Never use a disconnected island of pixels from the other view.
    reach = cv2.dilate(hole.astype(np.uint8), np.ones((41,41), np.uint8)) > 0
    candidate = mapped & reach
    _, labels = cv2.connectedComponents(candidate.astype(np.uint8))
    attached = np.zeros(int(labels.max())+1, dtype=bool)
    attached[labels[hole & candidate]] = True
    return hole | attached[labels]


class StereoMixer:
    """Warp a single premultiplied patch to two current ROIs on the render stream."""
    H, W = 256, 384

    def __init__(self):
        self.canvas = torch.zeros((2, 4, 480, 640), device="cuda")
        self.base = torch.zeros((2, 3, self.H, self.W), device="cuda", dtype=torch.uint8)
        self.flags = torch.zeros((2, self.H, self.W), device="cuda", dtype=torch.uint8)
        self.codes = torch.tensor([PROV_FALLBACK, 1], device="cuda").view(2, 1, 1)
        self.hom = torch.eye(3, device="cuda").repeat(2, 1, 1)
        self.host = torch.empty_like(self.hom, device="cpu", pin_memory=True)
        self.counts = torch.empty((2, 2), dtype=torch.int32, pin_memory=True)
        y, x = torch.meshgrid(torch.arange(self.H, device="cuda"), torch.arange(self.W, device="cuda"), indexing="ij")
        self.xy = torch.stack((x, y, torch.ones_like(x))).float().reshape(1, 3, -1)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._mix()
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out, self.n = self._mix()
        self.loaded = None

    def _mix(self):
        pts = torch.matmul(self.hom, self.xy)
        uv = pts[:, :2] / pts[:, 2:3].clamp_min(1.e-6)
        grid = torch.stack((uv[:, 0] * (2./639.) - 1., uv[:, 1] * (2./479.) - 1.), -1)
        patch = torch.nn.functional.grid_sample(self.canvas,
                                                grid.view(2, self.H, self.W, 2), align_corners=True)
        holes = self.flags == self.codes
        supported = holes & (patch[:, 3] > .05)
        enough = supported.sum((1, 2)) >= (holes.sum((1, 2)) * .18).clamp_min(40.)
        active = supported & enough[:, None, None]
        mixed = patch[:, :3] + (1. - patch[:, 3:4]) * self.base
        out = torch.where(active[:, None], mixed.round().clamp(0, 255).byte(), self.base)
        return out, torch.stack((active.sum((1, 2), dtype=torch.int32),
                                 holes.sum((1, 2), dtype=torch.int32)))

    def blend(self, patch, projections, boxes, flags, rgbs):
        if self.loaded is not patch:
            h, w = patch.rgba.shape[-2:]
            self.canvas.zero_()
            self.canvas[:, :, :h, :w].copy_(patch.rgba)
            self.loaded = patch
        self.flags.zero_()
        matrices = self.host.numpy()
        for i, (proj, box, flag, rgb) in enumerate(zip(projections, boxes, flags, rgbs)):
            matrices[i] = patch.projection @ np.linalg.inv(local_projection(proj, box))
            h, w = rgb.shape[1:]
            self.base[i, :, :h, :w].copy_(rgb)
            if flag is not None:
                self.flags[i, :h, :w].copy_(flag)
        self.hom.copy_(self.host, non_blocking=True)
        self.graph.replay()
        self.counts.copy_(self.n, non_blocking=True)
        for i, rgb in enumerate(rgbs):
            h, w = rgb.shape[1:]
            rgb.copy_(self.out[i, :, :h, :w])
        torch.cuda.current_stream().synchronize()
        return self.counts.tolist()


class DetailRepair:
    def __init__(self, path, backend: str = "auto", lama_pt: Path = DEFAULT_LAMA_PT):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="veridr-detail")
        self.future = None
        self.ignore_pending = False
        self.patch = None
        self.calls = self.hits = self.failures = 0
        self.last_error = ""
        self.last_ms = 0.
        self.next_submit = 0.
        self.backend_name = "migan"
        self.mixer = StereoMixer()
        self.pool.submit(self._init, path, backend, lama_pt).result()

    def _init(self, path, backend: str = "auto", lama_pt: Path = DEFAULT_LAMA_PT):
        self.stream = torch.cuda.Stream(priority=0)
        with torch.cuda.stream(self.stream):
            use_lama = (backend == "lama") or (backend == "auto" and Path(lama_pt).exists() and torch.cuda.is_available())
            if use_lama:
                try:
                    self.model = LamaGpuPt(lama_pt, device="cuda")
                    self.backend_name = "big-lama"
                except Exception as exc:
                    self.last_error = f"lama_init_fallback:{str(exc)[:120]}"
                    self.model = MiganGpuOrt(path, stream=self.stream)
                    self.backend_name = "migan"
            else:
                self.model = MiganGpuOrt(path, stream=self.stream)
                self.backend_name = "migan"
            # Exercise first-use indexing, alpha upload and projection on the
            # worker stream before a live frame arrives. No patch is retained.
            warm = np.full((192,192,3),180,np.uint8)
            warm[:81] = 32
            missing = np.zeros((192,192),bool)
            missing[40:150,55:137] = True
            peer = np.roll(missing, 12, axis=1), np.eye(3)
            self._repair(-1, time.monotonic(), np.eye(4), np.eye(3), warm, missing, peer, 0)

    @torch.inference_mode()
    def _repair(self, version, stamp, pose, proj, rgb, hole, peer=None, source=0):
        # Both arrays are owned CPU snapshots, independent of CUDA graph replay.
        with torch.cuda.stream(self.stream):
            frame = torch.from_numpy(rgb).permute(2, 0, 1)[None].to("cuda", torch.float32)
            mask = torch.from_numpy(hole).to("cuda")
            out = self.model.inpaint_chw(frame, mask)[0]
            profile = continue_edge(rgb,hole)
            if profile is not None:
                y,x,line,weight=profile
                iy,ix=torch.as_tensor(y,device="cuda"),torch.as_tensor(x,device="cuda")
                out[:,iy,ix]=torch.lerp(out[:,iy,ix],torch.as_tensor(line.T,device="cuda"),
                                       torch.as_tensor(weight,device="cuda"))
            region = stereo_support(hole, peer)
            exposed = int(np.count_nonzero(region & ~hole))
            # Both eyes share the same reconstructed colours, but only the
            # receiving eye may use the extra support. This prevents the old
            # exposed border from reappearing in the source after head motion.
            def feather(valid):
                return np.minimum(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3) / 3., 1.)
            layers = [feather(hole)]
            if exposed:
                layers.insert(1-source, feather(region))
            alpha = torch.from_numpy(np.stack(layers)).to("cuda")[:, None]
            rgba = torch.cat([out[None] * alpha, alpha], dim=1)
            self.stream.synchronize()
        return Patch(version, stamp, pose, proj, rgba, (time.monotonic() - stamp) * 1000.,
                     exposed_border_px=exposed)

    def _teardown(self):
        if hasattr(self, "stream") and self.stream is not None:
            try:
                self.stream.synchronize()
            except Exception:
                pass
        self.model = None

    def close(self):
        self.patch = None
        if self.future is not None:
            try:
                self.future.result(timeout=5)
            except Exception:
                pass
            self.future = None
        try:
            self.pool.submit(self._teardown).result(timeout=5)
        except Exception:
            pass
        self.pool.shutdown(wait=True, cancel_futures=True)
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

    def stats(self):
        return dict(detail_backend=self.backend_name, detail_jobs=self.calls, detail_hits=self.hits, detail_errors=self.failures,
                    detail_last_ms=round(self.last_ms, 2), detail_error=self.last_error)

    @torch.inference_mode()
    def apply(self, res, raw, poses, intr, origin, normal, y_up=False):
        now = time.monotonic()
        m = res.metrics
        version = m["control_version"]
        m["detail_px_l"] = m["detail_px_r"] = 0
        m["detail_border_support_px"] = 0
        if self.future is not None and self.future.done():
            try:
                result = self.future.result()
                self.patch = None if self.ignore_pending else result
                self.last_ms = result.elapsed_ms
            except Exception as exc:
                self.failures += 1
                self.last_error = str(exc)[:180]
                self.next_submit = now + 2.
            self.future = None
        if self.patch:
            last_seen = self.patch.checked_at or self.patch.stamp
            if (self.patch.version != version or now-last_seen > .35
                    or now-self.patch.stamp > 5.):
                self.patch = None
        frac = [m["hole_fraction_l"], m["hole_fraction_r"]]
        if (m["fast_head_motion"] or not m["stereo_verified"]
                or not m.get("svg_passed",True) or max(frac) < .08):
            # A patch is never evidence. Once observed, never resurrect a
            # completed estimate when a different region becomes occluded.
            self.patch = None
            self.ignore_pending = self.future is not None
            return
        boxes = (res.roi_box_l, res.roi_box_r)
        rgbs = (res.gpu_roi_rgb_l_chw, res.gpu_roi_rgb_r_chw)
        flags = (res.gpu_prov_l_roi, res.gpu_holes_r_roi)
        if raw.shape[2] > 480 or raw.shape[3] > 640 or any(
                t.shape[1] > self.mixer.H or t.shape[2] > self.mixer.W for t in rgbs):
            return
        projections = [plane_projection(p, k, origin, normal, y_up) for p, k in zip(poses, intr)]
        if any(p is None or not np.isfinite(p).all() or abs(np.linalg.det(p)) < 1e-6 for p in projections):
            return
        source = int(frac[1] > frac[0])
        if flags[source] is None:
            source = 1 - source
        if flags[source] is None:
            return
        patch = self.patch
        want_refresh = False
        if patch is not None:
            # World-locked plane homography stays accurate across head motion up to ~22cm / ~24 deg;
            # pre-refresh seamlessly in the background BEFORE 5s expiry or 10cm drift so the user
            # NEVER sees a grey harmonic_fallback flash between patches!
            pose_dist = float(np.linalg.norm(poses[0][:3, 3] - patch.pose[:3, 3]))
            pose_trace = float(np.trace(poses[0][:3, :3].T @ patch.pose[:3, :3]))
            if pose_dist > 0.22 or pose_trace < 2.82:
                patch = self.patch = None
            elif (now - patch.stamp >= 3.6) or pose_dist > 0.10 or pose_trace < 2.94:
                want_refresh = True
        # Use the first coherent patch only for still-unobserved pixels. Avoid
        # regenerating on every hand movement. Refresh seamlessly in background before expiry.
        submit = self.future is None and now >= self.next_submit and (patch is None or want_refresh)
        if patch is None and not submit:
            return
        if submit:
            missing = flags[source].cpu().numpy() == (PROV_FALLBACK if source == 0 else 1)
        if submit and missing.sum() >= 300:
            x, y, X, Y = boxes[source]
            left, top = max(0, x-56), max(0, y-56)
            right, bottom = min(raw.shape[3], X+56), min(raw.shape[2], Y+56)
            image = raw[source, :, top:bottom, left:right].permute(1, 2, 0).contiguous().cpu().numpy().copy()
            sl = np.s_[y-top:Y-top, x-left:X-left]
            image[sl] = rgbs[source].permute(1, 2, 0).cpu().numpy()
            hole = np.zeros(image.shape[:2], bool)
            hole[sl] = missing
            ref = local_projection(projections[source], (left, top))
            # Copy only the peer validity mask at job submission. The worker
            # handles reprojection. No shared reference to a mutable GPU buffer.
            other = 1-source
            peer = None
            if flags[other] is not None:
                code = PROV_FALLBACK if other == 0 else 1
                unseen = flags[other].cpu().numpy() == code
                other_map = local_projection(projections[other], boxes[other])
                peer = (unseen, ref @ np.linalg.inv(other_map))
            self.ignore_pending = False
            self.future = self.pool.submit(self._repair, version, now, poses[0].copy(), ref, image, hole, peer, source)
            self.calls += 1
            self.next_submit = now + .125
        if patch is None:
            return
        counts, requested = self.mixer.blend(patch, projections, boxes, flags, rgbs)
        m["detail_px_l"], m["detail_px_r"] = counts
        if any(counts):
            m["detail_border_support_px"] = patch.exposed_border_px
            patch.checked_at = now
            self.hits += 1
            m["detail_age_ms"] = round((now - patch.stamp) * 1000., 2)
            m["mode"] = "hybrid_detail"
            m["cache_hit"] = True
        # Recompute if either eye moves substantially outside the patch,
        # keeping the current patch displayed until replacement completes if any eye still matches.
        if self.future is None and (not any(counts) or
                any(requested[i]>=300 and counts[i]<.6*requested[i] for i in range(2))):
            if not any(counts):
                self.patch = None
            self.next_submit = now
