"""Operations on synchronized rectified sensor snapshots, never on simulator state."""
from collections import OrderedDict
import base64
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw
from uuid import uuid4

from .config import CONFIG
from .monitor import current
from .toolmaking import ToolError
from .vision_tools import analyze, RGBD
from .reasoning import VISUAL


def rigid(matrix):
    t = np.asarray(matrix, float)
    if (t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1])
            or not np.allclose(t[:3,:3].T @ t[:3,:3],np.eye(3),atol=1e-6)
            or np.linalg.det(t[:3,:3]) < 0):
        raise ToolError("expected_rigid_transform")
    return t


class Sensors:
    def __init__(self, cell, store, models):
        self.cell, self.store, self.models = cell, store, models
        self.frames = OrderedDict()
        self.motion_stamp = None
        self.cache = OrderedDict()
        self.reads = self.hits = 0

    def capture_multi(self, cameras=None):
        if self.cell is None:
            raise ToolError("no_camera")
        frames = self.cell.capture()
        self.reads += 1
        if cameras is None:
            cameras = list(frames)
        if (not isinstance(cameras,list) or not cameras or len(set(cameras))!=len(cameras)
                or not set(cameras)<=frames.keys()):
            raise ToolError("invalid_cameras")
        times = [float(frames[n].stamp) for n in cameras]
        if len(cameras)>1 and not all(getattr(frames[n],"synchronized",True) for n in cameras):
            raise ToolError("unsynchronized_sources_use_single_capture")
        if not np.isfinite(times).all() or 1000*(max(times)-min(times))>CONFIG.session.max_skew_ms:
            raise ToolError("unsynchronized_capture")
        group = uuid4().hex[:12]
        rows, entries = {}, []
        for name in cameras:
            f = frames[name]
            RGBD(f.rgb,f.depth_m,f.K).check(True)
            pose = f.operator_T_camera
            rows[name] = dict(name=name,stamp=float(f.stamp),group=group,K=f.K.tolist(),
                synchronized=getattr(f,"synchronized",True),
                stamp_source=getattr(f,"stamp_source","exposure"),
                operator_T_camera=None if pose is None else rigid(pose).tolist(),shape=list(f.depth_m.shape))
            d = f.depth_m
            if not np.isfinite(d).all() or np.any(d<0):
                d = np.where(np.isfinite(d) & (d>0),d,0)
            entries.extend([("image",f.rgb),("depth",d)])
        refs = iter(self.store.put_many(entries))
        ids = {}
        for name, row in rows.items():
            fid = "f_"+uuid4().hex[:16]
            row.update(rgb=next(refs),depth=next(refs))
            self.frames[fid] = row
            for ref in (row["rgb"],row["depth"]):
                self.store.origins[ref] = (fid,)
                self.store.producers[ref] = "capture_multi"
            ids[name] = fid
        while len(self.frames)>512:
            self.frames.popitem(last=False)
        trace = current.get()
        if trace:
            stored = {cam:self.store.items[rows[cam]["rgb"]][1] for cam in cameras}
            trace.snapshot({n:frames[n] for n in cameras},group,ids,stored)
        return ids

    def capture(self, camera):
        return self.capture_multi([camera])[camera]

    def get_camera(self, frame):
        row = self._frame(frame)
        info = {k:v for k,v in row.items() if k not in ("rgb","depth")}
        info["stale"] = self.motion_stamp is not None and row["stamp"] < self.motion_stamp
        return info

    def _frame(self, frame):
        if frame not in self.frames:
            raise ToolError("unknown_frame")
        row = self.frames[frame]
        if not {row['rgb'],row['depth']} <= self.store.items.keys():
            raise ToolError("evicted_frame")
        return row

    def get_rgb(self, frame):
        return self._frame(frame)['rgb']

    def get_depth(self, frame):
        return self._frame(frame)['depth']

    def data(self, frame):
        row = self._frame(frame)
        return RGBD(self.store.get(row['rgb']),self.store.get(row['depth']),np.array(row['K']))

    def intrinsics(self, frame):
        row = self.get_camera(frame)
        if row["operator_T_camera"] is None:
            raise ToolError("camera_extrinsics_unavailable")
        return np.array(row['K']), np.array(row['operator_T_camera'])

    def ray(self, frame, uv):
        u,v = uv
        h,w = self.get_camera(frame)['shape']
        if not (0<=u<w and 0<=v<h):
            raise ToolError("outside_image")
        k,t = self.intrinsics(frame)
        return t[:3,3], t[:3,:3] @ np.linalg.solve(k,[u,v,1.])

    def to_world(self, frame, uv, z=None):
        origin, ray = self.ray(frame,uv)
        if z is None:
            u,v = uv
            if not all(type(i) is int for i in uv):
                raise ToolError("integer_pixel_required_for_depth")
            z = self.store.get(self.get_depth(frame))[v,u]
        if not np.isfinite(z) or z<=0:
            raise ToolError("invalid_depth")
        return (origin+z*ray).tolist()

    def to_pixel(self, frame, xyz):
        k,t = self.intrinsics(frame)
        p = k @ (t[:3,:3].T @ (np.asarray(xyz)-t[:3,3]))
        if p.shape!=(3,) or not np.isfinite(p).all() or p[2]<=0:
            raise ToolError("point_behind_camera")
        return (p[:2]/p[2]).tolist()

    def triangulate(self, left, right, uv_left, uv_right):
        if self.get_camera(left)['group'] != self.get_camera(right)['group']:
            raise ToolError("different_capture_groups")
        o,a = self.ray(left,uv_left)
        p,b = self.ray(right,uv_right)
        mat = np.column_stack([a,-b])
        if np.linalg.norm(p-o)<1e-6 or np.linalg.cond(mat)>1e4:
            raise ToolError("degenerate_baseline")
        u,v = np.linalg.lstsq(mat,p-o,rcond=None)[0]
        if min(u,v)<=0:
            raise ToolError("behind_camera")
        xyz = (o+a*u+p+b*v)/2
        error = max(np.linalg.norm(np.array(self.to_pixel(f,xyz))-uv)
                    for f,uv in [(left,uv_left),(right,uv_right)])
        if error>CONFIG.session.reprojection_px:
            raise ToolError("reprojection_error")
        return dict(xyz=xyz.tolist(),error_px=float(error))

    def transform_points(self, points, matrix):
        t = rigid(self.store.get(matrix,"matrix") if isinstance(matrix,str) else matrix)
        a = self.store.get(points,"cloud") if isinstance(points,str) else np.asarray(points,float)
        return self.store.put("cloud",a @ t[:3,:3].T + t[:3,3])

    def cloud(self, frame, mask=None, depth=None):
        k,t = self.intrinsics(frame)
        d = self.store.get(depth or self.get_depth(frame),"depth")
        if d.shape != tuple(self.get_camera(frame)['shape']):
            raise ToolError("depth_size")
        valid = d>0
        if mask:
            m = self.store.get(mask,"mask")
            if valid.shape!=m.shape:
                raise ToolError("mask_size")
            valid &= m
        if not valid.any():
            raise ToolError("empty_selection")
        y,x = np.nonzero(valid)
        xyz = np.stack([(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones_like(x)],axis=1)
        world = (xyz*d[y,x,None]) @ t[:3,:3].T + t[:3,3]
        return self.store.put("cloud",world.astype("f"))

    def visual(self, task, frame, target="", threshold=CONFIG.vision.segment.threshold):
        if task != 'depth' and (not target.strip() or len(target)>CONFIG.vision.segment.max_target_chars):
            raise ToolError("target_required")
        if not 0<threshold<1:
            raise ToolError("invalid_threshold")
        if task == "depth":
            target,threshold = "",CONFIG.vision.segment.threshold
        key = (task,frame,target,threshold)
        seg_key = ("segment",frame,target,threshold)
        depth_key = ("depth",frame,"",CONFIG.vision.segment.threshold)
        def cached(k):
            item = self.cache.get(k)
            if item and all(r in self.store.items for r in item['refs']):
                self.hits += 1
                return item
        item = cached(key)
        if item:
            return item['value']
        saved = {}
        seg = refined = None
        if task=='locate':
            seg = cached(seg_key)
            refined = cached(depth_key)
            if refined:
                saved["depth_predicted_m"] = self.store.get(refined["value"]["depth"],"depth")
            if seg:
                saved.update(masks=np.stack([self.store.get(r) for r in seg['value']['masks']]),
                             scores=np.asarray(seg['value']['scores']))
        arrays,result,problem = analyze(self.data(frame),VISUAL[task],target,self.models,
                                        lambda *a,**k: None,threshold,saved=saved)
        if problem:
            raise ToolError(problem)
        value,refs = {},[]
        if 'masks' in arrays:
            refs = list(seg['value']['masks']) if seg else self.store.put_many(
                ('mask',m) for m in arrays['masks'])
            value.update(masks=refs.copy(),scores=arrays['scores'].tolist(),objects=result['objects'])
            if task=="locate" and not seg:
                objects = [{k:o[k] for k in ("index","score","area_px")} for o in result["objects"]]
                self.cache[seg_key] = dict(value=dict(value,objects=objects),refs=refs.copy())
        if 'depth_fused_m' in arrays:
            value['depth'] = (refined["value"]["depth"] if refined else
                              self.store.put('depth',arrays['depth_fused_m']))
            refs.append(value['depth'])
            if task=="locate" and not refined:
                self.cache[depth_key] = dict(value={"depth":value["depth"]},refs=[value["depth"]])
        if any(r not in self.store.items for r in refs):
            raise ToolError("increase_session_memory")
        self.cache[key] = dict(value=value,refs=refs)
        while len(self.cache)>128:
            self.cache.popitem(last=False)
        return value

    def render_overlay(self, image, mask=None, boxes=(), points=()):
        out = Image.fromarray(self.store.get(image,"image")).copy()
        if mask:
            m = self.store.get(mask,"mask")
            if m.shape != (out.height,out.width):
                raise ToolError("mask_size")
            out.paste((12,210,158), (0,0,*out.size), Image.fromarray(m.astype("u1")*110))
        draw = ImageDraw.Draw(out)
        for rect in boxes:
            draw.rectangle(tuple(rect),outline='#ffba16',width=2)
        for x,y in points:
            draw.ellipse((x-3,y-3,x+3,y+3),fill='#fa4257',outline='white')
        return self.store.put("image",np.asarray(out))

    def inspect_image(self, image):
        pil = Image.fromarray(self.store.get(image,"image"))
        pil.thumbnail((CONFIG.session.image_side,)*2)
        buf = BytesIO()
        pil.save(buf,format="JPEG",quality=85)
        return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()
