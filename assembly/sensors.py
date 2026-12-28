"""Rectified, depth-to-color registered streams. No simulation poses used for localization."""
import cv2
import numpy as np
import mujoco as mj
from .ports import Frame
from .piper import transform


class Optics:
    def __init__(self, profile, mount, quantum):
        self.profile = profile
        self.mount = mount
        w, h = profile["size"]
        fx, fy = np.array([w,h])/(2*np.tan(np.deg2rad(profile["rgb_fov"])/2))
        cx, cy = (w-1)/2, (h-1)/2
        fx, fy, cx, cy = mount.get("K", (fx,fy,cx,cy))
        if not (0 < cx < w and 0 < cy < h and fx > 0 and fy > 0):
            raise ValueError("invalid rectified calibration")
        self.K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],float)
        scale = min(fx*(w-1)/2/max(cx,w-1-cx), fy*(h-1)/2/max(cy,h-1-cy))
        mount["render_fovy"] = np.rad2deg(2*np.arctan(h/(2*scale)))
        y, x = np.indices((h,w),dtype=np.float32)
        x, y = (x-cx)/fx, (y-cy)/fy
        self.xy = ((x*scale+(w-1)/2).astype('f'), (y*scale+(h-1)/2).astype('f'))
        dx,dy = np.tan(np.deg2rad(profile["depth_fov"])/2)
        self.coverage = (abs(x)<=dx) & (abs(y)<=dy)
        self.fb = w/(2*dx)*profile["baseline"]
        self.quantum = quantum

    def read(self, renderer, data, name, states, arms, rng):
        renderer.update_scene(data, camera=name)
        renderer.disable_depth_rendering()
        rgb = cv2.remap(renderer.render(), *self.xy, cv2.INTER_LINEAR)
        renderer.enable_depth_rendering()
        d = cv2.remap(renderer.render(), *self.xy, cv2.INTER_NEAREST)
        near,far = self.profile["range"]
        ok = self.coverage & (d>=near) & (d<=far) & np.isfinite(d)
        if rng is not None:
            noise = rng.standard_normal(d.shape,dtype=np.float32) * self.profile['sigma_px']
            d += noise * d**2/self.fb
            d[:] = np.rint(d/self.quantum)*self.quantum
            # Depth discontinuities are less reliable for stereo correspondence.
            edges = cv2.dilate(d, np.ones((3,3),'uint8')) - d > .015
            ok &= ~(edges & (rng.random(d.shape,dtype=np.float32)<.35))
        d[~ok | (d<near) | (d>far)] = 0
        parent = self.mount["parent"]
        if parent:
            extrinsic = (transform(arms[parent]["operator_T_base"]) @ states[parent].base_T_tcp
                         @ transform(self.mount["tcp_T_camera"]))
        else:
            extrinsic = transform(self.mount['operator_T_camera'])
        return Frame(rgb,d,self.K.copy(),data.time,extrinsic)
