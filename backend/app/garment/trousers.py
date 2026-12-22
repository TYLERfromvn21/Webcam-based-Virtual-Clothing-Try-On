"""Trouser segmentation seeds and two articulated, tapered leg surfaces."""
import cv2
import numpy as np
from .shirt_extraction import GarmentExtractionError
from .shirt_surface import _bounds, _roi, _sample
from ..algorithms.book_ch06_recognition.clothes_parsing import CLOTHES, BODY_SKIN
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import build_init_mask

SIDES = ("left","right")


def leg_keys(pose):
    # Order ONCE by hip. Knee and ankle stay on the same anatomical chain.
    return sorted(SIDES, key=lambda s:pose.points[s+"_hip"][0])


def trouser_seeds(shape,pose,polygon,skin,labels):
    p = pose.points
    names = leg_keys(pose)
    span = np.linalg.norm(p["left_hip"]-p["right_hip"])
    if span < 22:
        raise GarmentExtractionError("Show both hips and both legs from the front.")
    for joint in ("knee","ankle"):
        if p[names[1]+"_"+joint][0]-p[names[0]+"_"+joint][0] < .12*span:
            raise GarmentExtractionError("Use a front photo with legs apart and uncrossed.")
    init = build_init_mask(shape,polygon,skin,outer_dilate_px=max(8,int(.34*span)))
    init[init==cv2.GC_FGD] = cv2.GC_PR_FGD
    core = np.zeros(shape,np.uint8)
    region = np.zeros_like(core)
    for side in names:
        hip,knee,ankle = [p[side+"_"+k] for k in ("hip","knee","ankle")]
        if not (0<=ankle[0]<shape[1] and hip[1]<knee[1]<ankle[1]<shape[0]):
            raise GarmentExtractionError("Include both ankles, knees and the full waistband.")
        track = np.rint([hip+.27*(knee-hip),knee,ankle+.22*(knee-ankle)]).astype(np.int32)
        cv2.polylines(core,[track],False,1,max(3,round(.19*span)))
        track = np.rint([hip,knee,ankle]).astype(np.int32)
        cv2.polylines(region,[track],False,1,round(1.34*span))
    if labels is not None:
        core[labels!=CLOTHES]=0
        init[(region>0)&(labels==CLOTHES)] = cv2.GC_PR_FGD
        init[labels==BODY_SKIN] = cv2.GC_BGD
    init[core>0]=cv2.GC_FGD
    y = np.arange(shape[0])[:,None]
    hip_y = np.mean([p[s+"_hip"][1] for s in names])
    init[y[:,0]<hip_y-.24*span] = cv2.GC_BGD
    init[(y>hip_y+1.35*span)&(region==0)] = cv2.GC_BGD
    # Trim each cuff independently, excluding footwear.
    a,b = [p[s+"_ankle"] for s in names]
    limit = np.where(np.arange(shape[1])<(a[0]+b[0])*.5,a[1],b[1])
    init[y>limit+.03*span]=cv2.GC_BGD
    return init


def refine_legs(mask,pose,labels):
    if labels is not None:
        cloth = cv2.dilate((labels==CLOTHES).astype(np.uint8),np.ones((7,7),np.uint8))
        mask[cloth==0] = 0
    for side in SIDES:
        knee,ankle = [pose.points[side+"_"+k] for k in ("knee","ankle")]
        samples = np.rint(np.linspace(knee,.3*knee+.7*ankle,20)).astype(int)
        x,y = samples.T
        if np.mean(mask[y.clip(0,len(mask)-1),x.clip(0,mask.shape[1]-1)]>0) < .5:
            raise GarmentExtractionError("Both trouser legs must be visible down to the ankles.")
    return mask


def panels(bgra):
    h,w = bgra.shape[:2]
    mask = bgra[...,3] >= 100
    result = []
    for i in (0,1):
        part = mask.copy()
        if i==0:
            part[:,w//2:] = False
        else:
            part[:,:w//2] = False
        if part.sum() < .012*w*h:
            return None
        left,right = _bounds(part)
        rows = np.flatnonzero((right-left>.055*w)&part.any(axis=1))
        if len(rows)<.3*h:
            return None
        v,u = np.mgrid[0:1:512j,0:1:128j].astype(np.float32)
        y = rows[0]+v*(rows[-1]-rows[0])
        lo,hi = [np.interp(y,rows,x[rows]) for x in (left,right)]
        tex = _sample(bgra,lo+(.055+.89*u)*(hi-lo),y)
        good = tex[...,3]>100
        if not good.any():
            return None
        _,ids = cv2.distanceTransformWithLabels((~good).astype(np.uint8),cv2.DIST_L2,5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
        tex[~good,:3] = tex[good,:3][ids[~good]-1]
        result.append(tex[...,:3])
    return result


def draw_legs(shape,pose,textures,anchors):
    p = pose.points
    sides = leg_keys(pose)
    out = np.zeros((*shape,4),np.float32)
    z = np.full(shape,-np.inf,np.float32)
    lengths = [np.linalg.norm(p[s+"_ankle"]-p[s+"_hip"]) for s in sides]
    leg = float(np.mean(lengths))
    if leg<24:
        return None,None
    width = np.clip(np.linalg.norm(p["left_hip"]-p["right_hip"]),.24*leg,.46*leg)
    def depth(key):
        return float(-pose.world.get(key,(0,0,0))[2]*leg/.83)
    for index,side in enumerate(sides):
        texture = textures[index]
        hip,knee,ankle = [p[side+"_"+k] for k in ("hip","knee","ankle")]
        waist = hip-.10*(ankle-hip)
        hem = anchors[SIDES[index]+"_hem"]
        z0,z1,z2 = [depth(side+"_"+k) for k in ("hip","knee","ankle")]
        for j,(a,b,d0,d1,r0,r1) in enumerate(((waist,knee,z0,z1,.46,.345),(knee,hem,z1,z2,.345,.29))):
            length = np.linalg.norm(b-a)
            if length<3:
                continue
            axis = (b-a)/length
            pad = width*.7+2
            roi = _roi(shape,np.minimum(a,b)-pad,np.maximum(a,b)+pad)
            if roi is None:
                continue
            sl,x,y = roi
            x,y = x-a[0],y-a[1]
            t = x*axis[0]+y*axis[1]
            across = x*axis[1]-y*axis[0]
            f = np.clip(t/length,0.,1.)
            radius = width*(r0+(r1-r0)*f)
            # Extend the inside of each thigh to the centre of the waistband.
            if not j:
                inside = across*(1-2*index)>0
                radius = radius + inside*width*.19*np.clip(1.-f/.58,0,1)
            u = across/radius
            edge = u*u + ((t-f*length)/radius)**2
            valid = (edge<=1) & ((t>=0) if j==0 else (t<=length))
            nz = np.sqrt(np.maximum(0,1-edge))
            near = d0+(d1-d0)*f+radius*nz
            use = valid & (near>z[sl])
            if not use.any():
                continue
            # Project onto a cylinder, then sample the corresponding half-leg.
            uv = np.arcsin(np.clip(u,-1,1))/np.pi+.5
            tex = _sample(texture,uv*127,(.52*f if j==0 else .52+.48*f)*511)
            out[sl][use,:3] = (tex*(.76+.24*nz)[...,None])[use]
            out[sl][use,3] = 255
            z[sl][use] = near[use]
    if not np.isfinite(z).any():
        return None,None
    return out,z
