"""Synthetic geometry controls for admission-time stereo plane-sweep height estimation."""
import unittest
import sys
from pathlib import Path
_PC_SERVER_DIR = str(Path(__file__).resolve().parents[1] / 'pc_server')
if _PC_SERVER_DIR not in sys.path:
    sys.path.insert(0, _PC_SERVER_DIR)
import numpy as np
import torch

from veridr_live_engine import compute_stereo_height_maps_gpu


def _render_textured_plane_pair(H, W, intr, cfw_l, cfw_r, orig, norm, obj_box_dh=None, y_up=False):
    """Render deterministic stereo RGB pair of a textured desk plane plus optional raised block."""
    rng = np.random.default_rng(7)
    import cv2
    tex = np.full((256, 256, 3), 120, dtype=np.uint8)
    for _ in range(90):
        x0, y0 = int(rng.integers(0, 230)), int(rng.integers(0, 230))
        x1, y1 = min(255, x0 + int(rng.integers(12, 50))), min(255, y0 + int(rng.integers(12, 50)))
        tex[y0:y1, x0:x1] = rng.integers(25, 235, 3, dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (5, 5), 1.2)

    n = norm / np.linalg.norm(norm)
    a = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    fx, fy, cx, cy = intr
    K = np.array([[fx, 0, cx], [0, -fy if y_up else fy, cy], [0, 0, 1.0]], dtype=np.float64)

    def _render_eye(cfw):
        R, t = cfw[:3, :3], cfw[:3, 3]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        # Base plane dh=0
        P0 = K @ np.column_stack((R @ a, R @ b, R @ orig + t))
        invP0 = np.linalg.inv(P0)
        st = np.einsum("ij,hwj->hwi", invP0, np.stack([xx, yy, np.ones_like(xx)], axis=-1))
        s = st[..., 0] / st[..., 2]
        v = st[..., 1] / st[..., 2]
        ti = (np.floor(s * 300).astype(int) % 256)
        tj = (np.floor(v * 300).astype(int) % 256)
        img = tex[ti, tj].copy()

        if obj_box_dh is not None:
            s0, s1, v0, v1, dh = obj_box_dh
            oh = orig + dh * n
            Ph = K @ np.column_stack((R @ a, R @ b, R @ oh + t))
            invPh = np.linalg.inv(Ph)
            sth = np.einsum("ij,hwj->hwi", invPh, np.stack([xx, yy, np.ones_like(xx)], axis=-1))
            sh = sth[..., 0] / sth[..., 2]
            vh = sth[..., 1] / sth[..., 2]
            inside = (sh >= s0) & (sh <= s1) & (vh >= v0) & (vh <= v1)
            thi = (np.floor((sh + 0.37) * 360).astype(int) % 256)
            thj = (np.floor((vh + 0.19) * 360).astype(int) % 256)
            img[inside] = tex[thi[inside], thj[inside]]
        return img

    return _render_eye(cfw_l), _render_eye(cfw_r)


class StereoHeightTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.H, self.W = 240, 320
        self.intr = np.array([260.0, 260.0, 160.0, 120.0], dtype=np.float32)
        # Camera at (0, 0.45, 0) looking down at desk y=0 (pitch down ~55 deg)
        # Simpler: camera at (0, 0, 0) looking along +Z at plane z=0.60 with normal (0, 0, -1)
        self.wfc_l = np.eye(4, dtype=np.float32)
        self.wfc_r = np.eye(4, dtype=np.float32)
        self.wfc_r[0, 3] = 0.064
        self.cfw_l = np.linalg.inv(self.wfc_l).astype(np.float32)
        self.cfw_r = np.linalg.inv(self.wfc_r).astype(np.float32)
        self.orig = np.array([0.0, 0.0, 0.55], dtype=np.float32)
        self.norm = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.cam_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def _to_t(self, img):
        return torch.from_numpy(img.astype(np.float32)).to(self.device).permute(2, 0, 1).unsqueeze(0)

    def test_flat_plane_stays_zero(self):
        il, ir = _render_textured_plane_pair(self.H, self.W, self.intr, self.cfw_l, self.cfw_r, self.orig, self.norm)
        clean = torch.ones((1, 1, self.H, self.W), dtype=torch.float32, device=self.device)
        hl, hr = compute_stereo_height_maps_gpu(
            self._to_t(il), self._to_t(ir), clean, clean,
            self.cfw_l, self.cfw_r, self.intr, self.intr, self.orig, self.norm, self.cam_pos, y_up=False,
        )
        self.assertLess(float(hl.mean()), 0.002)
        self.assertLess(float(hr.mean()), 0.002)

    def test_raised_3cm_block_recovered_and_masked_zeroed(self):
        il, ir = _render_textured_plane_pair(
            self.H, self.W, self.intr, self.cfw_l, self.cfw_r, self.orig, self.norm,
            obj_box_dh=(-0.09, 0.09, -0.07, 0.07, 0.03),
        )
        clean_l = torch.ones((1, 1, self.H, self.W), dtype=torch.float32, device=self.device)
        clean_r = torch.ones((1, 1, self.H, self.W), dtype=torch.float32, device=self.device)
        # Mask out a corner to confirm excluded target/hand pixels stay strictly 0
        clean_l[:, :, :60, :60] = 0.0
        clean_r[:, :, :60, :60] = 0.0
        hl, hr = compute_stereo_height_maps_gpu(
            self._to_t(il), self._to_t(ir), clean_l, clean_r,
            self.cfw_l, self.cfw_r, self.intr, self.intr, self.orig, self.norm, self.cam_pos, y_up=False,
        )
        center_l = float(hl[0, 0, 105:135, 145:175].mean())
        self.assertGreater(center_l, 0.022)
        self.assertLess(center_l, 0.042)
        self.assertEqual(float(hl[0, 0, :60, :60].max()), 0.0)
        # Flipped normal must yield identical positive height toward camera
        hl_flip, _ = compute_stereo_height_maps_gpu(
            self._to_t(il), self._to_t(ir), clean_l, clean_r,
            self.cfw_l, self.cfw_r, self.intr, self.intr, self.orig, -self.norm, self.cam_pos, y_up=False,
        )
        self.assertAlmostEqual(float(hl_flip[0, 0, 105:135, 145:175].mean()), center_l, places=4)

    def test_monocular_or_invalid_plane_returns_zeros(self):
        il = torch.full((1, 3, self.H, self.W), 120.0, device=self.device)
        clean = torch.ones((1, 1, self.H, self.W), device=self.device)
        hl, hr = compute_stereo_height_maps_gpu(
            il, il, clean, clean,
            self.cfw_l, self.cfw_l, self.intr, self.intr, self.orig, self.norm, self.cam_pos, y_up=False,
        )
        self.assertEqual(float(hl.abs().max()), 0.0)
        self.assertEqual(float(hr.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
