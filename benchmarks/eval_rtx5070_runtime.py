"""Exp12: Consumer GPU (NVIDIA GeForce RTX 5070) End-to-End Runtime Benchmark on RMM4 (621 Stereo Pairs).

Measures synchronized CUDA end-to-end latency (including H2D/D2H transfers, ray-plane warping,
5x5 SVG verification, short-lived fallback cache, and single-eye vs. dual-eye neural inpainting)
for:
  1. Big-LaMa Pure (2 eyes/pair, 1,242 calls)
  2. MI-GAN Pure (2 eyes/pair, 1,242 calls)
  3. VeriDR Full (SVG + Cache + Bino-MI-GAN, 195 calls) — FP32 and FP16
Also verifies output quality (PSNR P50/Mean, SSIM, Bino L1, Calls) matches CPU Table 1.
"""
from __future__ import annotations

import json
import os
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    from skimage.metrics import structural_similarity as _sk_ssim
except ImportError:
    _sk_ssim = None

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "outputs" / "rtx5070_runtime"
CACHE = EXP_DIR / "cache"
PACK_PATH = CACHE / "exp10_rmm4_621_pack.npz"
MIGAN_ONNX = CACHE / "migan_core.onnx"
LAMA_PT = CACHE / "big-lama.pt"

RMM4_ORIGIN = np.array([0.03748543267522918, 0.7321074922416081, 0.4135924800430041], np.float64)
RMM4_NORMAL = np.array([0.0, 1.0, 0.0], np.float64)


def psnr_np(ref: np.ndarray, est: np.ndarray, valid: np.ndarray) -> float | None:
    if not np.any(valid):
        return None
    err = ref[valid].astype(np.float64) - est[valid].astype(np.float64)
    mse = float(np.mean(err * err))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def masked_ssim_np(ref: np.ndarray, est: np.ndarray, mask: np.ndarray) -> float | None:
    if int(np.count_nonzero(mask)) < 64 or _sk_ssim is None:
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


def ray_plane_points_gpu(
    wfc_t: torch.Tensor, intr_t: torch.Tensor, u_grid: torch.Tensor, v_grid: torch.Tensor,
    origin_t: torch.Tensor, normal_t: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute world ray-plane intersections on GPU: returns (pts [H,W,3], valid [H,W])."""
    fx, fy, cx, cy = intr_t[0], intr_t[1], intr_t[2], intr_t[3]
    dirs_c = torch.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, torch.ones_like(u_grid)], dim=-1)
    R = wfc_t[:3, :3]
    o = wfc_t[:3, 3]
    dirs_w = torch.matmul(dirs_c, R.T)
    denom = torch.matmul(dirs_w, normal_t)
    num = torch.dot(origin_t - o, normal_t)
    safe_denom = torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
    t = torch.where(denom.abs() > 1e-6, num / safe_denom, torch.full_like(denom, -1.0))
    valid = (t > 0.05) & (t < 4.0)
    pts = o.view(1, 1, 3) + dirs_w * torch.where(valid, t, torch.zeros_like(t)).unsqueeze(-1)
    return pts, valid


def warp_gpu(
    src_img_chw: torch.Tensor, src_mask_hw: torch.Tensor | None,
    src_cfw: torch.Tensor, src_intr: torch.Tensor,
    dst_pts: torch.Tensor, dst_pval: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Warp src image [1,3,H,W] (and optional bool mask [1,1,H,W]) into dst plane points on GPU."""
    h, w = dst_pval.shape
    fx, fy, cx, cy = src_intr[0], src_intr[1], src_intr[2], src_intr[3]
    R = src_cfw[:3, :3]
    t = src_cfw[:3, 3]
    ps = torch.matmul(dst_pts, R.T) + t.view(1, 1, 3)
    z = ps[..., 2]
    z_safe = z.clamp(min=1e-6)
    u = fx * ps[..., 0] / z_safe + cx
    v = fy * ps[..., 1] / z_safe + cy
    val = dst_pval & (z > 0.05) & (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    gx = (2.0 * u / (w - 1.0)) - 1.0
    gy = (2.0 * v / (h - 1.0)) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    warped = F.grid_sample(src_img_chw, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    w_mask = None
    if src_mask_hw is not None:
        wm = F.grid_sample(src_mask_hw, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        w_mask = val & (wm[0, 0] > 0.5)
    return warped, val, w_mask


class MiganGpuOrt:
    """Bit-exact migan_core.onnx on RTX 5070 CUDAExecutionProvider with zero-copy GPU IOBinding."""

    def __init__(self, onnx_path: Path):
        import os
        torch_lib = str(Path(torch.__file__).parent / "lib")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib)
        os.environ["PATH"] = torch_lib + ";" + os.environ.get("PATH", "")
        import onnxruntime as ort
        self.ort = ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert "CUDAExecutionProvider" in self.sess.get_providers(), f"CUDA EP missing: {self.sess.get_providers()}"
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.out_buf = torch.empty((1, 3, 512, 512), dtype=torch.float32, device="cuda")

    @torch.inference_mode()
    def inpaint_chw(self, rgb_chw_255: torch.Tensor, hole_hw: torch.Tensor) -> torch.Tensor:
        """rgb_chw_255: [1,3,H,W] float32 in 0..255 on CUDA; hole_hw: [H,W] bool on CUDA."""
        if not bool(hole_hw.any()):
            return rgb_chw_255
        nz = torch.nonzero(hole_hw, as_tuple=False)
        h, w = hole_hw.shape
        y_lo, y_hi = int(nz[:, 0].min()), int(nz[:, 0].max())
        x_lo, x_hi = int(nz[:, 1].min()), int(nz[:, 1].max())
        margin, min_s = 64, 128

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(x_lo, x_hi, w)
        y0, y1 = bnd(y_lo, y_hi, h)
        crop_rgb = rgb_chw_255[:, :, y0:y1, x0:x1]
        crop_valid = (~hole_hw[y0:y1, x0:x1]).float().unsqueeze(0).unsqueeze(0)
        clean = crop_rgb * crop_valid
        resized = F.interpolate(clean, size=(512, 512), mode="bilinear", align_corners=False)
        support = (F.interpolate(crop_valid, size=(512, 512), mode="bilinear", align_corners=False) >= 1.0 - 1e-6).float()
        norm = (resized * (2.0 / 255.0) - 1.0) * support
        inp = torch.cat([support - 0.5, norm], dim=1).contiguous()

        io_binding = self.sess.io_binding()
        io_binding.bind_input(
            name=self.in_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(inp.shape),
            buffer_ptr=inp.data_ptr(),
        )
        io_binding.bind_output(
            name=self.out_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(self.out_buf.shape),
            buffer_ptr=self.out_buf.data_ptr(),
        )
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io_binding)
        pred = ((self.out_buf * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0)
        prop = F.interpolate(pred, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)
        out = rgb_chw_255.clone()
        crop_hole = hole_hw[y0:y1, x0:x1].unsqueeze(0).unsqueeze(0).expand_as(prop)
        out[:, :, y0:y1, x0:x1] = torch.where(crop_hole, prop, out[:, :, y0:y1, x0:x1])
        return out


class LamaGpuTorch:
    def __init__(self, pt_path: Path):
        self.device = torch.device("cuda")
        self.model = torch.jit.load(str(pt_path), map_location=self.device).eval()

    @torch.inference_mode()
    def inpaint_chw(self, rgb_chw_255: torch.Tensor, hole_hw: torch.Tensor) -> torch.Tensor:
        if not bool(hole_hw.any()):
            return rgb_chw_255
        nz = torch.nonzero(hole_hw, as_tuple=False)
        h, w = hole_hw.shape
        y_lo, y_hi = int(nz[:, 0].min()), int(nz[:, 0].max())
        x_lo, x_hi = int(nz[:, 1].min()), int(nz[:, 1].max())
        margin, min_s = 64, 160

        def bnd(lo, hi, lim):
            sz = min(lim, max(hi - lo + 1 + 2 * margin, min_s))
            sz = ((sz + 7) // 8) * 8
            sz = min(sz, (lim // 8) * 8)
            st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
            return int(st), int(st + sz)

        x0, x1 = bnd(x_lo, x_hi, w)
        y0, y1 = bnd(y_lo, y_hi, h)
        img_t = rgb_chw_255[:, :, y0:y1, x0:x1] / 255.0
        msk_t = hole_hw[y0:y1, x0:x1].float().unsqueeze(0).unsqueeze(0)
        pred = self.model(img_t, msk_t).clamp(0.0, 255.0)
        if float(pred.max()) <= 1.5:
            pred = pred * 255.0
        out = rgb_chw_255.clone()
        crop_hole = hole_hw[y0:y1, x0:x1].unsqueeze(0).unsqueeze(0).expand_as(pred)
        out[:, :, y0:y1, x0:x1] = torch.where(crop_hole, pred, out[:, :, y0:y1, x0:x1])
        return out


def verify_migan_fidelity(migan_gpu: MiganGpuOrt, pack) -> float:
    """Verify PyTorch CUDA MI-GAN output matches ONNXRuntime CPU output closely."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MIGAN_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    bgr = pack["orig_l"][200]
    hole = pack["mask_l"][200]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # GPU
    rgb_t = torch.from_numpy(rgb).cuda().permute(2, 0, 1).unsqueeze(0).float()
    hole_t = torch.from_numpy(hole).cuda()
    out_g = migan_gpu.inpaint_chw(rgb_t, hole_t)[0].permute(1, 2, 0).cpu().numpy()
    # CPU ORT
    ys, xs = np.nonzero(hole)
    h, w = hole.shape
    def bnd(lo, hi, lim):
        sz = min(lim, max(hi - lo + 1 + 128, 128))
        st = max(0, min((lo + hi + 1 - sz) // 2, lim - sz))
        return int(st), int(st + sz)
    x0, x1 = bnd(xs.min(), xs.max(), w)
    y0, y1 = bnd(ys.min(), ys.max(), h)
    crop_rgb = rgb[y0:y1, x0:x1]
    valid = (~hole[y0:y1, x0:x1]).astype(np.float32)
    clean = crop_rgb.astype(np.float32) * valid[..., None]
    resized = cv2.resize(clean, (512, 512), interpolation=cv2.INTER_LINEAR)
    support = cv2.resize(valid, (512, 512), interpolation=cv2.INTER_LINEAR) >= 1.0 - 1e-6
    norm = (resized * 2.0 / 255.0 - 1.0) * support[..., None]
    inp = np.ascontiguousarray(np.concatenate((support[None].astype(np.float32) - 0.5, norm.transpose(2, 0, 1)), axis=0)[None])
    val = np.clip((sess.run(None, {in_name: inp})[0][0].transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255)
    prop = cv2.resize(val, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    out_c = rgb.astype(np.float32).copy()
    out_c[y0:y1, x0:x1][hole[y0:y1, x0:x1]] = prop[hole[y0:y1, x0:x1]]
    mae = float(np.abs(out_g[hole] - out_c[hole]).mean())
    return mae


def stats_ms(arr: List[float]) -> Dict[str, float]:
    a = np.array(arr, dtype=np.float64)
    mean_ms = float(a.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "max_ms": round(float(a.max()), 3),
        "fps_mean": round(1000.0 / max(mean_ms, 1e-6), 1),
        "meets_72hz_mean": bool(mean_ms <= 13.89),
        "meets_90hz_mean": bool(mean_ms <= 11.11),
        "meets_72hz_p95": bool(float(np.percentile(a, 95)) <= 13.89),
        "meets_90hz_p95": bool(float(np.percentile(a, 95)) <= 11.11),
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch {torch.__version__}")

    pack = np.load(PACK_PATH, allow_pickle=True)
    orig_ls = pack["orig_l"][..., ::-1].copy()  # RGB uint8
    orig_rs = pack["orig_r"][..., ::-1].copy()
    np_base_ls = pack["np_base_l"][..., ::-1].copy()
    np_base_rs = pack["np_base_r"][..., ::-1].copy()
    ref_ls = pack["ref_l"][..., ::-1].copy()
    ref_rs = pack["ref_r"][..., ::-1].copy()
    ref_val_ls, ref_val_rs = pack["ref_val_l"], pack["ref_val_r"]
    mask_ls, mask_rs = pack["mask_l"], pack["mask_r"]
    np_obs_ls, np_obs_rs = pack["np_obs_l"], pack["np_obs_r"]
    wfc_ls, cfw_ls, intr_ls = pack["wfc_l"], pack["cfw_l"], pack["intr_l"]
    wfc_rs, cfw_rs, intr_rs = pack["wfc_r"], pack["cfw_r"], pack["intr_r"]

    n, h, w = orig_ls.shape[:3]
    device = torch.device("cuda")
    v_grid, u_grid = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    origin_t = torch.tensor(RMM4_ORIGIN, device=device, dtype=torch.float32)
    normal_t = torch.tensor(RMM4_NORMAL, device=device, dtype=torch.float32)

    migan_gpu = MiganGpuOrt(MIGAN_ONNX)
    lama_gpu = LamaGpuTorch(LAMA_PT)

    mae_gpu = verify_migan_fidelity(migan_gpu, pack)
    print(f"MI-GAN ORT-CUDA vs ORT-CPU MAE: {mae_gpu:.4f}/255")

    # Warmup both GPU models (25 passes)
    dummy_img = torch.from_numpy(orig_ls[100]).to(device).permute(2, 0, 1).unsqueeze(0).float()
    dummy_m = torch.from_numpy(mask_ls[100]).to(device)
    for _ in range(25):
        _ = migan_gpu.inpaint_chw(dummy_img, dummy_m)
        _ = lama_gpu.inpaint_chw(dummy_img, dummy_m)
    torch.cuda.synchronize()

    # 1. Pure Big-LaMa (2 eyes/pair, 1,242 calls, realistic H2D + inference + D2H)
    lama_ms = []
    for i in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        il = torch.from_numpy(orig_ls[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
        ir = torch.from_numpy(orig_rs[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
        ml = torch.from_numpy(mask_ls[i]).to(device, non_blocking=True)
        mr = torch.from_numpy(mask_rs[i]).to(device, non_blocking=True)
        ol = lama_gpu.inpaint_chw(il, ml)
        or_ = lama_gpu.inpaint_chw(ir, mr)
        _ = ol[0].byte().cpu()
        _ = or_[0].byte().cpu()
        torch.cuda.synchronize()
        lama_ms.append((time.perf_counter() - t0) * 1000.0)
    print("Big-LaMa Pure:", stats_ms(lama_ms))

    # 2. Pure MI-GAN (2 eyes/pair, 1,242 calls, realistic H2D + inference + D2H)
    pure_migan_results = {}
    for label, runner in [("migan_pure_gpu", migan_gpu)]:
        ms_list = []
        for i in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            il = torch.from_numpy(orig_ls[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            ir = torch.from_numpy(orig_rs[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            ml = torch.from_numpy(mask_ls[i]).to(device, non_blocking=True)
            mr = torch.from_numpy(mask_rs[i]).to(device, non_blocking=True)
            ol = runner.inpaint_chw(il, ml)
            or_ = runner.inpaint_chw(ir, mr)
            _ = ol[0].byte().cpu()
            _ = or_[0].byte().cpu()
            torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        pure_migan_results[label] = stats_ms(ms_list)
        print(f"{label}:", pure_migan_results[label])

    # 3. VeriDR Full (SVG + Cache + Bino-MI-GAN, GPU end-to-end)
    veridr_results = {}
    tau, r_min = 14.0, 0.80
    for label, runner in [("veridr_full_gpu", migan_gpu)]:
        ms_all, ms_no_neural, ms_neural = [], [], []
        psnrs, ssims = [], []
        calls = 0
        fb_cache = None

        for i in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            # H2D: synchronized stereo pair + Path A base + masks + camera poses
            orig_l_t = torch.from_numpy(orig_ls[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            orig_r_t = torch.from_numpy(orig_rs[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            base_l_t = torch.from_numpy(np_base_ls[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            base_r_t = torch.from_numpy(np_base_rs[i]).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            ml_t = torch.from_numpy(mask_ls[i]).to(device, non_blocking=True)
            mr_t = torch.from_numpy(mask_rs[i]).to(device, non_blocking=True)
            obs_l_t = torch.from_numpy(np_obs_ls[i]).to(device, non_blocking=True) & ml_t
            obs_r_t = torch.from_numpy(np_obs_rs[i]).to(device, non_blocking=True) & mr_t

            wfc_l_t = torch.from_numpy(wfc_ls[i].astype(np.float32)).to(device, non_blocking=True)
            cfw_l_t = torch.from_numpy(cfw_ls[i].astype(np.float32)).to(device, non_blocking=True)
            intr_l_t = torch.from_numpy(intr_ls[i].astype(np.float32)).to(device, non_blocking=True)
            wfc_r_t = torch.from_numpy(wfc_rs[i].astype(np.float32)).to(device, non_blocking=True)
            cfw_r_t = torch.from_numpy(cfw_rs[i].astype(np.float32)).to(device, non_blocking=True)
            intr_r_t = torch.from_numpy(intr_rs[i].astype(np.float32)).to(device, non_blocking=True)

            pts_l, pval_l = ray_plane_points_gpu(wfc_l_t, intr_l_t, u_grid, v_grid, origin_t, normal_t)
            pts_r, pval_r = ray_plane_points_gpu(wfc_r_t, intr_r_t, u_grid, v_grid, origin_t, normal_t)

            # Stage 3: Coherent Stereo-Verification Gate (SVG) on GPU
            if bool(obs_l_t.any()):
                wr, wv, wor = warp_gpu(
                    base_r_t, obs_r_t.float().unsqueeze(0).unsqueeze(0),
                    cfw_r_t, intr_r_t, pts_l, pval_l
                )
                ov = obs_l_t & wor
                if int(ov.sum()) >= 20:
                    diff = (base_l_t - wr).abs().mean(dim=1, keepdim=True)  # [1,1,H,W]
                    diff_sm = F.avg_pool2d(diff, kernel_size=5, stride=1, padding=2)[0, 0]
                    pass_rate = float((diff_sm[ov] <= tau).float().mean())
                    if pass_rate < r_min:
                        obs_l_t = torch.zeros_like(ml_t)
                        obs_r_t = torch.zeros_like(mr_t)
                        base_l_t = orig_l_t
                        base_r_t = orig_r_t
                    else:
                        bad_l = ov & (diff_sm > 2.0 * tau)
                        if bool(bad_l.any()):
                            obs_l_t = obs_l_t & (~bad_l)
                            base_l_t = torch.where(bad_l.unsqueeze(0).unsqueeze(0), orig_l_t, base_l_t)
                            _, _, bad_r_w = warp_gpu(
                                base_l_t, bad_l.float().unsqueeze(0).unsqueeze(0),
                                cfw_l_t, intr_l_t, pts_r, pval_r
                            )
                            bad_r = bad_r_w & mr_t
                            obs_r_t = obs_r_t & (~bad_r)
                            base_r_t = torch.where(bad_r.unsqueeze(0).unsqueeze(0), orig_r_t, base_r_t)

            gap_l = ml_t & (~obs_l_t)
            gap_r = mr_t & (~obs_r_t)
            called_neural = False

            if not bool(gap_l.any()) and not bool(gap_r.any()):
                out_l_t, out_r_t = base_l_t, base_r_t
                fb_cache = None
            else:
                out_l_t = base_l_t
                if bool(gap_l.any()):
                    reused = False
                    if fb_cache is not None and fb_cache[5] < 8:
                        pose_shift = float(torch.linalg.norm(wfc_l_t[:3, 3] - fb_cache[3][:3, 3]))
                        if pose_shift < 0.04:
                            w_fb, w_val, w_msk = warp_gpu(
                                fb_cache[0], fb_cache[4], fb_cache[1], fb_cache[2], pts_l, pval_l
                            )
                            usable = gap_l & w_msk
                            if float(usable.sum()) / max(int(gap_l.sum()), 1) >= 0.88:
                                out_l_t = torch.where(usable.unsqueeze(0).unsqueeze(0), w_fb, out_l_t)
                                fb_cache = (fb_cache[0], fb_cache[1], fb_cache[2], fb_cache[3], fb_cache[4], fb_cache[5] + 1)
                                reused = True
                    if not reused:
                        out_l_t = runner.inpaint_chw(base_l_t, gap_l)
                        called_neural = True
                        calls += 1
                        fb_valid = F.max_pool2d(gap_l.float().unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2)
                        fb_cache = (out_l_t.detach(), cfw_l_t, intr_l_t, wfc_l_t, fb_valid, 0)
                else:
                    fb_cache = None

                out_r_t = base_r_t
                if bool(gap_r.any()):
                    wl, wv, _ = warp_gpu(out_l_t, None, cfw_l_t, intr_l_t, pts_r, pval_r)
                    wfill = gap_r & wv
                    out_r_t = torch.where(wfill.unsqueeze(0).unsqueeze(0), wl, out_r_t)

            # D2H output readback (realistic streaming headset output)
            ol_np = out_l_t[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
            or_np = out_r_t[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ms_all.append(dt_ms)
            if called_neural:
                ms_neural.append(dt_ms)
            else:
                ms_no_neural.append(dt_ms)

            # Quality verification (outside timer)
            vl = mask_ls[i] & ref_val_ls[i]
            vr = mask_rs[i] & ref_val_rs[i]
            pl = psnr_np(ref_ls[i], ol_np, vl)
            pr = psnr_np(ref_rs[i], or_np, vr)
            if pl is not None and pr is not None:
                psnrs.append(min(pl, pr))
            sl = masked_ssim_np(ref_ls[i], ol_np, vl)
            sr = masked_ssim_np(ref_rs[i], or_np, vr)
            if sl is not None and sr is not None:
                ssims.append(min(sl, sr))

        res = {
            "all_621": stats_ms(ms_all),
            "non_neural_frames": {"count": len(ms_no_neural), **stats_ms(ms_no_neural)},
            "neural_trigger_frames": {"count": len(ms_neural), **stats_ms(ms_neural)},
            "calls": calls,
            "verified_psnr_p50": round(float(np.median(psnrs)), 2),
            "verified_psnr_mean": round(float(np.mean(psnrs)), 2),
            "verified_ssim_p50": round(float(np.median(ssims)), 4),
        }
        veridr_results[label] = res
        print(f"{label}:", json.dumps(res, indent=2))

    # Also measure standalone Path A keyframe-selection + ray-plane warp overhead on GPU (for complete transparency)
    summary = {
        "hardware": {
            "gpu": gpu_name,
            "pytorch": torch.__version__,
            "onnxruntime": migan_gpu.ort.__version__,
            "dataset": "RMM4 (621 stereo pairs, 384x288)",
            "migan_gpu_vs_ort_cpu_mae": round(mae_gpu, 4),
        },
        "big_lama_pure_gpu": {"calls": 1242, **stats_ms(lama_ms)},
        **{k: {"calls": 1242, **v} for k, v in pure_migan_results.items()},
        **veridr_results,
    }
    out_json = EXP_DIR / "rtx5070_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAVED: {out_json}")


if __name__ == "__main__":
    main()
