"""Delayed, display-independent quality diagnostic. No path back into reconstruction.

The monitor worker holds only a small number of earlier composite crops.
A later pair can score them only if both target masks moved out of the way.
This is a proxy on sampled PC frames; a hand, glare or bad geometry can
invalidate it. No future pixels are supplied to the live algorithm.
"""
from collections import deque

import cv2
import numpy as np

from detail_repair import plane_projection


def gradient_mse(estimate, reference, mask):
    a = cv2.cvtColor(estimate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    diff = a-b
    return float(np.mean([np.mean(cv2.Sobel(diff, cv2.CV_32F, k, 1-k, scale=.125)[mask]**2)
                          for k in (0,1)]))


def candidate(frame, mask, projection):
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    if w<16 or h<16 or w>384 or h>320:
        return None
    a,b = max(x-12,0),max(y-12,0)
    sl = np.s_[b:y+h+12, a:x+w+12]
    m = mask[sl].astype(np.uint8)
    inner = cv2.erode(m,np.ones((7,7),np.uint8))>0
    outer = (cv2.dilate(m,np.ones((21,21),np.uint8)) >
             cv2.dilate(m,np.ones((9,9),np.uint8)))
    if inner.sum()<200 or outer.sum()<150:
        return None
    pix = np.array([[1.,0.,a],[0.,1.,b],[0.,0.,1.]])
    return frame[sl].copy(),inner,outer,np.linalg.solve(projection,pix)


def measure(crop, current, visible, projection):
    earlier,inner,outer,back = crop
    size = earlier.shape[1],earlier.shape[0]
    mapping = projection @ back
    sampling = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    clear = cv2.warpPerspective(visible,mapping,size,flags=sampling)>.999
    use = clear & inner
    fraction = float(use.sum()/inner.sum())
    if fraction<.80:
        return None
    ring = clear & outer
    if ring.sum()<150:
        return None
    real = cv2.warpPerspective(current,mapping,size,flags=sampling)
    diff = earlier.astype(np.float32)-real
    # The external ring checks viewpoint alignment. Never reject a match
    # based on the error inside the evaluation region.
    residual = float(np.median(np.abs(diff[ring])))
    if residual>15.:
        return None
    return dict(pixels=int(use.sum()), coverage=round(fraction,4),
                ring_mae=round(residual,3), mse=round(float((diff[use]**2).mean()),3),
                gradient_mse=round(gradient_mse(earlier,real,use),4))


class RevealAudit:
    def __init__(self):
        self.pending = deque(maxlen=10)
        self.version = None
        self.last_frame = -1
        self.last_sample = -1.

    def clear(self):
        self.pending.clear()
        self.last_sample = -1.
        self.last_frame = -1

    def observe(self, fid, ts, version, raw, composites, masks, geometry):
        poses, intr, origin, normal, yup = geometry
        if self.version != version:
            self.clear()
            self.version = version
        if fid<=self.last_frame:
            return None
        self.last_frame = fid
        while self.pending and ts-self.pending[0][1]>3.:
            self.pending.popleft()
        proj = [plane_projection(p,k,origin,normal,yup) for p,k in zip(poses,intr)]
        if any(p is None or not np.isfinite(p).all() or abs(np.linalg.det(p))<1.e-6 for p in proj):
            self.clear()
            return None
        visible = [1.-cv2.dilate(m.astype(np.float32),np.ones((23,23),np.uint8)) for m in masks]
        event = None
        for index,(old,when,pose,crops) in enumerate(self.pending):
            if ts-when<.1:
                break
            if (np.linalg.norm(pose[:3,3]-poses[0][:3,3])>.045 or
                    np.trace(pose[:3,:3].T@poses[0][:3,:3])<2.98):
                continue
            scores = [measure(*items) for items in zip(crops,raw,visible,proj)]
            if all(scores):
                event = dict(predicted_frame=old, revealed_frame=fid, elapsed_ms=round(1000*(ts-when),1),
                             left=scores[0],right=scores[1],control_version=version)
                del self.pending[index]
                break
        if ts-self.last_sample>=.25:
            crops = [candidate(*items) for items in zip(composites,masks,proj)]
            if all(c is not None for c in crops):
                self.pending.append((fid,ts,poses[0].copy(),crops))
                self.last_sample = ts
        return event
