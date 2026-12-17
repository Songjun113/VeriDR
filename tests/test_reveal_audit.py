"""Synthetic controls for the off-path monitor diagnostic and edge continuation."""
import unittest
import sys
from pathlib import Path
_PC_SERVER_DIR = str(Path(__file__).resolve().parents[1] / 'pc_server')
if _PC_SERVER_DIR not in sys.path:
    sys.path.insert(0, _PC_SERVER_DIR)
import numpy as np

from detail_repair import continue_edge, stereo_support
from reveal_audit import RevealAudit


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.audit = RevealAudit()
        self.frame = np.random.default_rng(42).integers(0,256,(120,200,3),dtype=np.uint8)
        self.a = np.zeros((120,200),bool)
        self.a[30:85,20:73] = True
        self.b = np.zeros_like(self.a)
        self.b[30:85,120:173] = True
        self.pose = np.eye(4)
        self.k = np.array([160.,160.,100.,60.])

    def sample(self,index,which,version=1,other=None,delay=.15,wrong=False):
        pair = (self.frame,self.frame)
        result = self.frame.copy()
        if wrong:
            result[which] = 0
        pose = self.pose
        return self.audit.observe(index,index*delay,version,pair,(result,result),
                                  (which,which if other is None else other),
                                  ((pose,pose),(self.k,self.k),np.array([0.,0.,1.]),[0.,0.,1.],False))

    def test_mutual_projection(self):
        peer = np.zeros_like(self.a)
        peer[30:85,12:65] = True
        # 18 px x disparity, so the new region should be x=73..82.
        p = np.eye(3)
        p[0,2] = 18
        before = self.a.copy()
        union = stereo_support(self.a,(peer,p))
        expected = before.copy()
        expected[30:85,73:83] = True
        self.assertTrue(np.array_equal(union,expected))
        self.assertTrue(np.array_equal(self.a,before))

    def test_reject_geometry(self):
        for peer,transform in [(self.b,np.eye(3)), (self.a,-np.eye(3)),
                               (self.a,np.diag([.05,1.,1.])), (self.a,np.eye(3)*np.nan),
                               (np.zeros_like(self.a),np.eye(3))]:
            self.assertTrue(np.array_equal(stereo_support(self.a,(peer,transform)),self.a))
        self.assertTrue(np.array_equal(stereo_support(self.a,None),self.a))

    def test_reach_and_isolated_pixels(self):
        peer = self.a.copy()
        peer[55:60,70:108] = True
        peer[36:40,77:80] = True
        result = stereo_support(self.a,(peer,np.eye(3)))
        self.assertFalse(result[36:40,77:80].any())
        self.assertTrue(result[56,92])
        self.assertFalse(result[:,93:].any())

    def test_exact(self):
        self.assertIsNone(self.sample(0,self.a))
        self.assertIsNone(self.sample(1,self.a))
        score = self.sample(2,self.b)
        for k in ('left','right'):
            self.assertEqual(score[k]['mse'],0.)
            self.assertEqual(score[k]['gradient_mse'],0.)

    def test_bad_fill_counts(self):
        self.sample(0,self.a,wrong=True)
        self.assertGreater(self.sample(1,self.b)['left']['gradient_mse'],100.)

    def test_one_eye_occluded(self):
        self.sample(0,self.a)
        self.assertIsNone(self.sample(1,self.b,other=self.a))

    def test_target_change(self):
        self.sample(0,self.a)
        self.assertIsNone(self.sample(1,self.b,version=2))

    def test_stale(self):
        self.sample(0,self.a)
        self.assertIsNone(self.sample(1,self.b,delay=3.1))

    def test_pose_jump(self):
        self.sample(0,self.a)
        self.pose[0,3]=.06
        self.assertIsNone(self.sample(1,self.b))

    def test_unrelated_view(self):
        self.sample(0,self.a)
        self.frame = 255-self.frame
        self.assertIsNone(self.sample(1,self.b))

    def test_supported_line(self):
        image = np.full_like(self.frame,200)
        image[:50] = 30
        y,x,colors,alpha = continue_edge(image,self.a)
        self.assertTrue(self.a[y,x].all())
        self.assertTrue(np.allclose(image[y,x],colors))
        self.assertGreater(alpha.sum(),100.)

    def test_unilateral_or_conflicting_line(self):
        image = np.full_like(self.frame,200)
        image[:50,:70] = 30
        self.assertIsNone(continue_edge(image,self.a))
        image[50:,80:] = 30
        self.assertIsNone(continue_edge(image,self.a))


if __name__=='__main__':
    unittest.main(verbosity=2)
