"""Body-fixed frame in MediaPipe world coordinates. +Z points away from the camera."""
import numpy as np


def orientation(pose):
    p, w = pose.points, pose.world
    keys = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if not all(k in p for k in keys):
        return None
    ls, rs, lh, rh = [p[k] for k in keys]
    trunk = (lh+rh-ls-rs)*.5
    length = float(np.linalg.norm(trunk))
    if not np.isfinite(length) or length<20 or trunk[1] < .22*length:
        return None
    roll = float(np.arctan2(trunk[0],trunk[1]))
    pitch = yaw = 0.
    if all(k in w for k in keys):
        a,b,c,d = [np.asarray(w[k],float) for k in keys]
        # Preserve anatomical order across the entire turn, including +/-180.
        lateral = (a-b) + .28*(c-d)
        vertical = (c+d-a-b)*.5
        normal = np.cross(lateral,vertical)
        if not np.isfinite(normal).all():
            return None
        if np.linalg.norm(normal) > 1e-5:
            # Remove camera-plane roll before extracting rotation about the trunk.
            x = -normal[0]*np.cos(roll) + normal[1]*np.sin(roll)
            yaw = float(np.arctan2(x,normal[2]))
            pitch = float(np.arctan2(vertical[2],np.linalg.norm(vertical[:2])))
    elif all(k in w for k in keys[:2]):
        delta = w[keys[0]]-w[keys[1]]
        yaw = float(np.arctan2(delta[2], delta[0]))
    return yaw, pitch, roll, length


def estimated_back(front):
    # Use side fabric colours only. No copied chest text, buttons or crest.
    import cv2
    h,w = front.shape[:2]
    strip = np.concatenate((front[:,int(.08*w):int(.22*w),:3],front[:,int(.78*w):int(.92*w),:3]),1)
    rows = np.median(strip,axis=1).astype(np.float32)
    rows[:h//5] = np.median(rows[h//5:h//3],axis=0)
    rows[-h//8:] = np.median(rows[3*h//4:7*h//8],axis=0)
    # Suppress colour bands caused by logos close to either side seam.
    base = np.median(rows,axis=0)
    rows = base + .26*np.clip(rows-base,-24,24)
    rows = cv2.GaussianBlur(rows[:,None,:],(1,51),12)
    out = np.full_like(front,255)
    out[:,:,:3] = rows
    # Slightly raised rear neck and sloping shoulders.
    u = np.linspace(-1,1,w)
    out[:h//6,:,3] = np.where(np.arange(h//6)[:,None] < h*(.050+.016*u*u),0,255)
    return out
