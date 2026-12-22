"""Multi-view CPU shirt renderer. No extra runtime dependencies.

A shirt has one tapered elliptical trunk and two articulated upper-arm surfaces.
The visible half of each cross section is solved analytically under weak perspective.
Depth is positive towards the camera. Texture coordinates are derived from the source
alpha, so both the old catalog and the aligned, newly extracted PNGs are usable.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult

F = np.float32


def _smooth(values, sigma):
    return cv2.GaussianBlur(np.asarray(values, F).reshape(1, -1), (0, 0), sigma)[0]


def _sample(pixels, x, y):
    return cv2.remap(pixels, np.asarray(x, F), np.asarray(y, F), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _bounds(mask):
    """First and last occupied column, interpolating across empty rows."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        raise ValueError("No visible shirt pixels")
    full = np.arange(len(mask))
    left = np.interp(full, rows, mask[rows].argmax(axis=1))
    right = np.interp(full, rows, mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1))
    return left, right


@dataclass
class ShirtPanels:
    front: np.ndarray
    sleeves: tuple[np.ndarray, np.ndarray]

    @classmethod
    def build(cls, bgra: np.ndarray) -> "ShirtPanels":
        # Remove padding and extrude edge colours so UV interpolation never samples
        # an invisible background or a black border. The neckline retains real alpha.
        opaque = bgra[..., 3] >= 150
        x, y, w, h = cv2.boundingRect(opaque.astype(np.uint8))
        if min(w, h) < 12:
            raise ValueError("Shirt texture is empty or too small")
        tex = bgra[y:y+h, x:x+w].copy()
        mask = opaque[y:y+h, x:x+w]
        _, ids = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
        tex[~mask, :3] = tex[mask, :3][ids[~mask] - 1]
        left, right = _bounds(mask)
        # Locate side seams below the sleeves. Ignore the outer sleeve pixels when
        # estimating the width of the upper chest. Smooth wrinkles, retain the taper.
        rows = np.arange(h)
        # Loose elbows may still occupy the 51-60% rows. Locate a late
        # bilateral cuff drop; leave standard T-shirts on their original UV map.
        span = (right-left)/w
        lower = slice(int(.66*h),int(.79*h))
        wide = np.median(span[int(.48*h):int(.55*h)]) > np.median(span[lower])+.15
        middle = lower if wide else slice(int(.51*h), int(.68*h))
        seams = []
        for edge in (left, right):
            anchor = np.median(edge[middle])
            edge = np.clip(edge, anchor - .11*w, anchor + .11*w)
            edge[:int((.66 if wide else .47)*h)] = anchor
            if wide:
                # Keep placket and vertical stripes straight through pocket folds.
                edge = anchor + .18*(edge-anchor)
            edge[int(.88*h):] = np.median(edge[int(.8*h):int(.87*h)])
            seams.append(_smooth(edge, max(1, .025*h)))
        l, r = seams
        v, u = np.mgrid[0:1:512j, 0:1:320j].astype(F)
        # Flatten the hem only near the bottom. Keep the chest lettering straight.
        _, last = _bounds(mask.T)
        hem_x = l[-1] + (.04 + .92 * u[0]) * (r[-1] - l[-1])
        hem_y = np.interp(hem_x, np.arange(w), _smooth(last, max(1, .012*w)))
        sy = v * (h-1) + np.clip((v-.70)/.30, 0, 1) * (np.maximum(hem_y, .82*h) - h - 3)
        lo = np.interp(sy, rows, l)
        hi = np.interp(sy, rows, r)
        sx = lo + (.015 + .97*u) * (hi-lo)
        front = _sample(tex, sx, sy)
        # Preserve the continuous collar and sloped shoulder contour. Interior tiny
        # segmentation gaps should not reveal the old shirt through the front.
        front[..., 3][v > .22] = 255
        sleeves = []
        sv, su = np.mgrid[0:1:256j, 0:1:128j].astype(F)
        for outer, seam, sign in ((left, l, -1), (right, r, 1)):
            extent = (outer - seam) * sign
            reaches = np.flatnonzero((rows < (.67 if wide else .54)*h) & (rows > .15*h) &
                                     (extent > max(.045*w, .34*np.max(extent[:h//2]))))
            end = reaches[-1] if len(reaches) else int(.37*h)
            start = min(.11*h, .48*end)
            if wide:
                valid = np.flatnonzero((rows<.35*h) & (extent>.065*w))
                if len(valid):
                    start = min(.45*end, max(start,valid[0]))
            yy = start + sv * max(2, end-start-1)
            inner = np.interp(yy, rows, seam)
            rim = np.interp(yy, rows, outer)
            # Texture axis goes from the seam to the outside of either arm.
            width = np.maximum((rim-inner)*sign, 3.)
            # Follow the cuff line in the source, which need not be horizontal.
            # Near the shoulder the width is less reliable, so blend this correction
            # in only over the last quarter of the sleeve.
            xx = inner + sign * ((.065 + .87*su)*width)
            cuff_row = np.interp(xx[-1], np.arange(w), _smooth(last, max(1, .008*w)))
            offset = np.clip(cuff_row-end, -.045*h, .025*h)
            yy += np.clip((sv-.68)/.32, 0., 1.) * offset
            xx = np.clip(xx, 0, w-1)
            sleeves.append(_sample(tex[..., :3], xx, yy))
        return cls(front, tuple(sleeves))


def ellipse_section(s, yaw: float, ratio: float = .62, full=False):
    """Inverse projection of the near side of a yawed ellipse with radii 1 and ratio.

    s is the horizontal coordinate divided by projected radius. Return UV, depth in
    projected radii, and the diffuse (camera-facing) normal component.
    """
    c, d = F(np.cos(yaw)), F(np.sin(yaw))
    projected = F(np.hypot(c, ratio*d))
    s = np.clip(s, -1., 1.)
    z = np.sqrt(np.maximum(0., 1.-s*s))
    # theta = asin(s) - atan2(ratio*sin(yaw), cos(yaw)).
    st = (s*c - z*ratio*d) / projected
    ct = (z*c + s*ratio*d) / projected
    depth = (ratio*ct*c - st*d) / projected
    normal = (ct*c - ratio*st*d) / np.sqrt(ct*ct + (ratio*st)**2 + 1e-6)
    if full:
        return st, depth, np.clip(normal, 0., 1.), ct
    # Legacy front-only mapping.
    u = np.where(ct < 0, np.sign(st), st)
    return u, depth, np.clip(normal, 0., 1.)


def _roi(shape, lo, hi):
    height, width = shape
    x0, y0 = np.maximum(0, np.floor(lo).astype(int))
    x1, y1 = np.minimum([width, height], np.ceil(hi).astype(int))
    if x0 >= x1 or y0 >= y1:
        return None
    return np.s_[y0:y1, x0:x1], np.arange(x0, x1, dtype=F)[None, :], np.arange(y0, y1, dtype=F)[:, None]


def shoulder_yaw(pose, sides):
    left, right = [pose.world.get(side + "_shoulder") for side in sides]
    if left is None or right is None:
        return 0.
    delta = right - left
    return float(np.arctan2(delta[2], np.hypot(*delta[:2]) + 1e-6))


def render_shirt(shape: tuple[int, int], panels: ShirtPanels, pose: PoseResult,
                 anchors: dict, yaw: float, curved: bool, mirror: bool, context=None) -> np.ndarray | None:
    """Rasterise three surfaces, retaining the nearest one at each pixel."""
    p = pose.points
    sides = sorted(("left", "right"), key=lambda side: p[side+"_shoulder"][0])
    sl, sr = [p[side+"_shoulder"].astype(F) for side in sides]
    mid = (sl+sr)*.5
    hip = (p["left_hip"] + p["right_hip"]).astype(F)*.5
    sw = float(np.linalg.norm(sr-sl))
    turn = context is not None and context["turn"]
    lean = context is not None and context["lean"]
    if not np.isfinite(sw) or (not turn and sw < 16):
        return None
    if turn or lean:
        down = (hip-mid)/max(1.,np.linalg.norm(hip-mid))
        across = np.array([down[1],-down[0]], F)
    else:
        across = (sr-sl)/sw
        down = np.array([-across[1], across[0]], F)
    length = float((hip-mid) @ down)
    if length < 16 or (not turn and (length < .48*sw or length > 3.2*sw)):
        return None
    shift = float(np.clip((hip-mid) @ across, -.62*sw, .62*sw))
    # MediaPipe shoulder span shortens with yaw. The torso still has thickness.
    width = min(sw / max(.54, np.cos(yaw)), length*1.05)
    radius = width*.5*np.hypot(np.cos(yaw), .62*np.sin(yaw))
    radius = float(max(.47*sw, radius))
    if turn:
        # A profile may have coincident shoulder pixels. Recover metric scale
        # from trunk length, then constrain radius using the local person mask.
        c = abs(np.cos(yaw))
        estimate = length*context["scale"]/max(.78,np.cos(context["pitch"]))
        width = float(np.clip(estimate*(1-c*c)+sw*c, .47*length,1.1*length))
        radius = .5*width*np.hypot(c,.68*np.sin(yaw))
        mask = context["person"]
        if mask is not None:
            sizes = []
            for offset in (.38,.55,.73):
                centre = mid + down*length*offset
                distances = np.arange(max(3,int(1.65*radius)))
                xy = np.rint(centre + np.array([-1,1])[:,None,None]*distances[None,:,None]*across).astype(int)
                inside = mask[xy[...,1].clip(0,shape[0]-1),xy[...,0].clip(0,shape[1]-1)]>.38
                widths = np.argmax(np.pad(~inside,((0,0),(0,1)),constant_values=True),axis=1)
                if min(widths)>.38*radius:
                    sizes.append(np.mean(widths))
            if sizes:
                radius = float(np.clip(np.median(sizes),.94*radius,1.30*radius))
    # Use the silhouette at the waist, but avoid expanding the chest into both arms.
    waist = [float(np.clip(np.linalg.norm(anchors[s+"_mid_side"] -
              (anchors["left_mid_side"] + anchors["right_mid_side"])*.5),
              1.015*radius, 1.13*radius)) for s in ("left", "right")]
    if turn:
        waist = [radius*1.035]*2
    top = -min(.217*length, .31*width)
    bottom = length + max(.18*length, .31*width)
    corners = np.array([mid + down*b + across*(offset + sign*radius*1.25)
                        for b, offset in ((top, 0), (bottom, shift)) for sign in (-1, 1)])
    roi = _roi(shape, corners.min(axis=0)-3, corners.max(axis=0)+3)
    if roi is None:
        return None
    region, x, y = roi
    out = np.zeros((*shape, 4), F)
    zbuf = np.full(shape, -np.inf, F)
    x, y = x-mid[0], y-mid[1]
    a = x*across[0] + y*across[1]
    b = x*down[0] + y*down[1]
    v = (b-top)/(bottom-top)
    a -= np.clip(b/length, 0, 1)*shift
    # Chest / waist / hem radii vary separately. Smooth interpolation at the waist.
    side = np.where(a < 0, F(waist[0]), F(waist[1]))
    half = side + (1.09*radius-side)*np.clip(1.-v/.53, 0., 1.)
    half += .11*radius*np.clip((v-.61)/.39, 0., 1.)
    if turn and mask is not None:
        # Trace left/right extents independently rather than using shoulder
        # separation, which tends to zero in a side view. Exclude the near arm.
        extent = int(max(4,1.58*radius))
        distances = np.arange(-extent,extent+1,dtype=F)[None,:]
        levels = np.linspace(0.,bottom,64,dtype=F)[:,None]
        mx = mid[0]+across[0]*distances+down[0]*levels
        my = mid[1]+across[1]*distances+down[1]*levels
        body = _sample(mask,mx,my)>.43
        for arm in sides:
            elbow,wrist = arm+"_elbow",arm+"_wrist"
            if not pose.has([elbow,wrist],.45) or elbow not in pose.world or pose.world[elbow][2]>.06:
                continue
            e,vec = p[elbow],p[wrist]-p[elbow]
            k = np.clip(((mx-e[0])*vec[0]+(my-e[1])*vec[1])/max(1.,vec@vec),0,1)
            body[(mx-e[0]-k*vec[0])**2+(my-e[1]-k*vec[1])**2 < (.112*width)**2]=False
        measured = []
        for rays in (body[:,extent::-1],body[:,extent:]):
            ray = np.argmax(np.pad(~rays,((0,0),(0,1)),constant_values=True),axis=1)
            ray = np.where(ray>.39*radius,ray+3,radius)
            measured.append(_smooth(np.clip(ray,.68*radius,1.43*radius),2.2))
        choose = np.where(a<0,0,1)
        lut = np.stack(measured)
        index = np.clip(b/bottom,0,1)*63
        low = index.astype(np.int32)
        span = lut[choose,low] + (index-low)*(lut[choose,np.minimum(low+1,63)]-lut[choose,low])
        weight = np.clip((b/length-.08)*4.,0,1)
        half += weight*(span-half)
    s = a/half
    # A shallow, rounded hem avoids a perfectly straight cut across the hips.
    v = v + .022*(s*s)*np.clip((v-.72)/.28, 0., 1.)
    valid = (v >= 0) & (v <= 1) & (np.abs(s) <= 1)
    if turn:
        u, depth, normal, ct = ellipse_section(s, yaw, full=True)
    else:
        u, depth, normal = ellipse_section(s, yaw if curved else 0.)
    if mirror:
        u = -u
    # Keep the collar centred on the shoulder midpoint even when world-depth
    # jitter estimates a slight turn. Let yaw influence the lower surface normally.
    if not turn:
        u += np.clip(1.-v/.32, 0., 1.)*(np.sin(yaw)*.48)*(1.-u*u)
    # Source is already a photograph, so avoid double magnification around the
    # centre of the chest. A shallow collar covers the usual crew-neck underlayer.
    u = u*(1.+.17*(1.-u*u))
    v = v + .044*np.maximum(0., 1.-(u/.57)**2)*np.clip(1.-v/.35, 0., 1.)
    front = panels.front
    tex = _sample(front, (u+1)*.5*(front.shape[1]-1), v*(front.shape[0]-1))
    if turn:
        rear = _sample(context["back"], (1-u)*.5*(front.shape[1]-1), v*(front.shape[0]-1))
        blend = np.clip((.10-ct)*5.,0.,1.)[...,None]
        tex = tex*(1-blend)+rear*blend
        # Keep a side-facing collar below the chin. Do not let a far sleeve
        # float above the visible shoulder.
        side_weight = abs(np.sin(yaw))
        valid &= v >= side_weight**2*(.064+.025*np.abs(s))
    layer = out[region]
    shade = .75+.25*normal if curved else np.ones_like(s)
    layer[..., :3] = tex[..., :3]*shade[..., None]
    layer[..., 3] = tex[..., 3]*valid
    zbuf[region] = np.where(layer[..., 3] > 80, depth*half, -np.inf)

    for idx, (side_name, shoulder) in enumerate(zip(sides, (sl, sr))):
        sign = 2*idx-1
        if turn and pose.visibility.get(side_name+"_shoulder",0)<.28:
            continue
        key = side_name+"_elbow"
        vec = p.get(key, shoulder) - shoulder
        projected = float(np.linalg.norm(vec))
        if pose.visibility.get(key, 0) < .35 or projected < .19*width or projected > 1.26*width:
            vec = (down + sign*.24*across) * (.70*width)
            projected = float(np.linalg.norm(vec))
        axis = np.asarray(vec/projected, F)
        outer = np.array([axis[1], -axis[0]], F)*sign
        if outer @ across * sign < 0 and axis @ down > -.15:
            outer *= -1
        # A short sleeve follows only the upper arm. Never stretch the front to
        # reach a raised elbow. The cap overlaps the shoulder to keep seams closed.
        cuff = min(.91*projected, .72*width)
        cap = (.255 if turn else .205)*width
        end = shoulder + axis*cuff
        roi = _roi(shape, np.minimum(shoulder, end)-.32*width,
                   np.maximum(shoulder, end)+.32*width)
        if roi is None:
            continue
        region, x, y = roi
        x, y = x-shoulder[0], y-shoulder[1]
        t = x*axis[0]+y*axis[1]
        q = x*outer[0]+y*outer[1]
        f = np.clip((t+cap)/(cuff+cap), 0, 1)
        arm_radius = width*((.212 if turn else .19) + .045*f)
        edge = q/arm_radius
        cap_shape = np.clip(-t/cap, 0, 2)
        inside = (edge**2 + cap_shape**2 <= 1.) & (t <= cuff)
        arm_z = np.sqrt(np.maximum(0., 1.-edge**2 - cap_shape**2))
        z0 = -sign*.5*width*np.sin(yaw)
        if turn:
            z0 = (-1 if side_name=="left" else 1)*.5*width*np.sin(yaw)
        z1 = 0.
        if key in pose.world and side_name+"_shoulder" in pose.world and pose.visibility.get(key, 0.) >= .35:
            dz = pose.world[side_name+"_shoulder"][2] - pose.world[key][2]
            z1 = float(np.clip(dz/.36, -.48, .48)*width)
        depth = z0 + arm_radius*arm_z + z1*np.clip(t/projected, 0., 1.)
        # A vertical arm is normally beside the ribcage, not in front of the
        # chest. Bias the seam towards the front unless the arm crosses inward.
        if axis @ across * sign > -.20:
            depth -= .073*width
        visible = inside & (depth > zbuf[region])
        if not visible.any():
            continue
        sleeve = panels.sleeves[1-idx if mirror else idx]
        tex = _sample(sleeve, (edge+1)*.5*(sleeve.shape[1]-1), f*(sleeve.shape[0]-1))
        shade = .80+.18*arm_z if curved else np.ones_like(edge)
        patch = out[region]
        patch[..., :3][visible] = (tex*shade[..., None])[visible]
        patch[..., 3][visible] = 255
        zbuf[region][visible] = depth[visible]
    if context is not None:
        context["depth"] = zbuf
    return out
