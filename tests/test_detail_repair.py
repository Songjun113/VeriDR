"""GPU integration check with known missing pixels, no webcam/headset needed."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import sys
_PC_SERVER_DIR = str(Path(__file__).resolve().parents[1] / 'pc_server')
if _PC_SERVER_DIR not in sys.path:
    sys.path.insert(0, _PC_SERVER_DIR)
from detail_repair import DetailRepair
from veridr_live_engine import _get_fast_stereo_graph, DEFAULT_MIGAN_ONNX, PROV_FALLBACK

ROOT = Path(__file__).resolve().parents[1] / "outputs"


def scores(rgb, reference, mask):
    mse = np.square(rgb.astype(float)[mask] - reference[mask]).mean()
    inside = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    def grad(image):
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[inside]
    a, b = grad(rgb), grad(reference)
    return dict(psnr_db=round(float(10*np.log10(255**2/max(mse, 1e-5))), 3),
                gradient_ratio=round(float(a.mean()/b.mean()), 3),
                gradient_correlation=round(float(np.corrcoef(a,b)[0,1]), 3))


@torch.inference_mode()
def run():
    fixture = ROOT / "sessions/20261215_153919/snapshots/f01518_SVG_REJECT.jpg"
    ref = cv2.imread(str(fixture))[:480,:640,::-1].copy()
    graph = _get_fast_stereo_graph(480, 640, torch.device("cuda"))
    assert graph.vp_ready
    detail = DetailRepair(DEFAULT_MIGAN_ONNX)
    left, right = np.eye(4), np.eye(4)
    right[0,3] = .064
    k = np.array([500.,500.,320.,240.])
    plane, normal = np.array([0.,0.,1.]), np.array([0.,0.,-1.])
    params = np.zeros(238, np.float32)
    params[:66] = np.r_[left.ravel(),right.ravel(),left.ravel(),k,k,plane,normal,1.,1.,32.,.75]
    rows = []
    # Known integer disparity 500 * .064 / 1 = 32 px. Left is a monitor
    # screenshot; right is synthetic, not an independent real stereo observation.
    regions = [('display',146,100),('keyboard',92,348),('cable',198,249),
               ('bottle',536,312),('mouse',274,400)]
    try:
        for version,(label,x,y) in enumerate(regions,1):
            mask = np.zeros((480,640), bool)
            mask[y-39:y+40,x-31:x+32] = True
            occluded = ref.copy()
            occluded[mask] = (240, 10, 120)
            raw = torch.from_numpy(np.stack([occluded,np.roll(occluded,-32,axis=1)])).permute(0,3,1,2).contiguous().cuda()
            raw0 = raw.clone()
            ml = torch.from_numpy(mask).cuda()
            mr = ml.roll(-32,1)
            x0,y0 = max(32,x-64),min(336,y-72)
            bl,br = [x0,y0,x0+128,y0+144],[x0-32,y0,x0+96,y0+144]
            res = graph.run_viewport_post_b2(raw,ml,mr,ml,mr,[],params,bl,br,
                    engine_uid=100,cache_gen=0,prev_anchor=None,cam_pos=np.zeros(3),
                    hysteresis_delta=.05,return_gpu_rois=True)
            gl,gr,pl,pr = res[4],res[5],res[8],res[9]
            roi = np.s_[y0:y0+144,x0:x0+128]
            assert np.array_equal((pl==PROV_FALLBACK).cpu().numpy(), mask[roi])
            assert torch.equal(pl==PROV_FALLBACK,pr.bool())
            metrics = dict(control_version=version,fast_head_motion=False,stereo_verified=True,
                           hole_fraction_l=1.,hole_fraction_r=1.)
            r = SimpleNamespace(roi_box_l=bl,roi_box_r=br,gpu_roi_rgb_l_chw=gl,gpu_roi_rgb_r_chw=gr,
                                gpu_prov_l_roi=pl,gpu_holes_r_roi=pr,metrics=metrics)
            base = gl.permute(1,2,0).cpu().numpy().copy()
            detail.next_submit = 0
            args = (r,raw,(left,right),(k,k),plane,normal)
            detail.apply(*args)
            assert metrics["detail_px_l"] == 0, "previous target reused"
            detail.future.result(timeout=5)
            detail.next_submit = time.monotonic()+1
            detail.apply(*args)
            assert metrics["detail_px_l"] > 0 and metrics["detail_px_r"] > 0
            assert torch.equal(raw,raw0)
            result = gl.permute(1,2,0).cpu().numpy()
            assert np.array_equal(base[~mask[roi]],result[~mask[roi]])
            stereo = (gl.float()-gr.float()).abs()[:,pr.bool()].mean().item()
            assert stereo < .1, stereo
            rows.append(dict(label=label, harmonic=scores(base,ref[roi],mask[roi]),
                             detail=scores(result,ref[roi],mask[roi]),stereo_mae=stereo,
                             repair_ms=round(detail.last_ms,2)))
            # A rapid head motion, a stale cache and a new target cannot borrow a prediction.
            # A long-lived patch requires continuous checks, and expires even
            # with uninterrupted matches. Do not weaken the 350 ms gap test.
            patch = detail.patch
            patch.stamp -= 1.
            detail.apply(*args)
            assert metrics["detail_px_l"] > 0 and detail.patch is patch
            patch.checked_at -= 1.
            detail.apply(*args)
            assert metrics["detail_px_l"] == 0 and detail.patch is None
            patch.checked_at = time.monotonic()
            patch.stamp = patch.checked_at - 5.1
            detail.patch = patch
            detail.apply(*args)
            assert metrics["detail_px_l"] == 0 and detail.patch is None
            for key,value in (("fast_head_motion",True),("stereo_verified",False),("svg_passed",False)):
                patch.stamp = patch.checked_at = time.monotonic()
                detail.patch = patch
                metrics[key] = value
                detail.apply(*args)
                assert metrics["detail_px_l"] == 0 and detail.patch is None
                metrics[key] = not value
        # An asymmetric hole receives a stripe actually visible in the other eye.
        # Reverse the source as well. The two boxes differ by exactly 32 px.
        for source in (0, 1):
            detail.next_submit = 0.
            ref_patch = torch.arange(128,device="cuda",dtype=torch.uint8)[None,None,:].expand(3,144,128).clone()
            visible = (ref_patch*2).contiguous()
            left_flag = torch.zeros((144,128),device="cuda",dtype=torch.uint8)
            right_flag = torch.zeros_like(left_flag)
            left_flag[35:110,30:90] = PROV_FALLBACK
            right_flag[35:110,30:90] = 1
            (right_flag if source==0 else left_flag)[35:110,90:104] = 1 if source==0 else PROV_FALLBACK
            eyes = [visible.clone(),visible.clone()]
            flags = (left_flag,right_flag)
            for j in (0,1):
                eyes[j][:,flags[j]!=0] = 0
            before=[p.clone() for p in eyes]
            # Source selection depends on the missing fraction in each ROI.
            m = dict(control_version=version+source+1, fast_head_motion=False,stereo_verified=True,
                     svg_passed=True, hole_fraction_l=.95 if source==0 else .8,
                     hole_fraction_r=.95 if source==1 else .8)
            sample = SimpleNamespace(roi_box_l=bl,roi_box_r=br,gpu_roi_rgb_l_chw=eyes[0],
                        gpu_roi_rgb_r_chw=eyes[1],gpu_prov_l_roi=left_flag,gpu_holes_r_roi=right_flag,metrics=m)
            sample_args=(sample,raw,(left,right),(k,k),plane,normal)
            detail.apply(*sample_args)
            detail.future.result(timeout=5)
            detail.apply(*sample_args)
            assert m["detail_border_support_px"]==14*75, m
            expected=visible[:,40:105,92:100].float()
            error=(eyes[1-source][:,40:105,92:100].float()-expected).abs().max().item()
            assert error < 1., error
            for j in (0,1):
                keep=flags[j]==0
                assert torch.equal(eyes[j][:,keep],before[j][:,keep])
            assert torch.equal(raw,raw0)
            rows.append(dict(label="exposed_stripe",source=source, max_error=error,
                             border_support_px=m["detail_border_support_px"]))
    finally:
        detail.close()
    print(json.dumps(rows,indent=2))
    (ROOT/'goal10').mkdir(exist_ok=True)
    (ROOT/'goal10/repair863.json').write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__ == "__main__":
    run()
