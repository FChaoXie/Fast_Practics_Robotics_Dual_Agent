"""Measured arrays only. No simulator access and no implicit motion."""
import numpy as np

from .tool_specs import spec
from .toolmaking import ToolError


spec("color_mask","image:ImageID lower:Vec3 upper:Vec3","MaskID","RGB 颜色阈值分割",
     "按 RGB 通道闭区间筛选像素，范围 0..255，无匹配报空。不能代替材质或语义判断。",image="$rgb",lower=[0,80,0],upper=[90,255,90])
spec("mask_stats","mask:MaskID","area_px,center_uv,box","掩码面积、质心与包围框",
     "按所有真像素统计，box 为含端点的 [u最小,v最小,u最大,v最大]，质心可能落在空洞。",mask="$mask")
spec("depth_stats","depth:DepthID mask:MaskID","count,median_m,p05_m,p95_m","统计有效深度",
     "可选同帧布尔掩码。忽略零深度，返回相机光轴深度分位数，非基座高度。",depth="$d",mask="$mask")
spec("crop_cloud","cloud:CloudID lower:Vec3 upper:Vec3","CloudID","按 XYZ 区域裁剪点云",
     "沿当前坐标轴取闭区间，lower 与 upper 是 XYZ 米值。空集需调整边界。",cloud="$pc",lower="$lo",upper="$hi")
spec("merge_clouds","clouds:Clouds","CloudID","拼接多视角点云",
     "输入 2 到 16 个已变换到同一坐标系的点云。仅堆叠，不做配准、去重或运动补偿。",clouds=["$left","$right"])
spec("filter_cloud","cloud:CloudID sigma:Number","CloudID","抑制点云离群点",
     "按距坐标中位点的半径剔除超过中位数加 sigma 倍稳健标准差的点。默认 3.5，适合紧凑单目标。",cloud="$pc")
spec("cloud_stats","cloud:CloudID","count,center,lower,upper,span,p05,p50,p95","点云范围与高度分位数",
     "全部向量按 XYZ 排列，center 为均值，span 为极差。p95.2 是 Z 高度 95 分位，单位 m。",cloud="$pc")
spec("cross_section","cloud:CloudID axis:Int center:Number thickness:Number","CloudID","提取点云截面",
     "axis=0/1/2 对应 X/Y/Z。保留距中心坐标不超过厚度一半的点，单位 m。",cloud="$pc",axis=2,center="$z",thickness=0.002)
spec("height_profile","cloud:CloudID axis:Int bins:Int","bins[],range_m","沿长度统计高度轮廓",
     "沿 X=0 或 Y=1 等宽分 2..128 段，各段返回中心 at_m、count、Z 高度 p50_m 和 p95_m，空段高度为 null。",cloud="$pc",axis=0,bins=12)
spec("fit_plane","cloud:CloudID","center,normal,offset,rms_m","最小二乘拟合平面",
     "至少三个非共线点，方程 normal·xyz+offset=0。返回单位法向和正交残差，先裁出单个平面。",cloud="$pc")
spec("fit_line","cloud:CloudID","center,axis,rms_m","估计直线与长轴方向",
     "至少两个不同点，主成分单位方向符号任意。rms_m 为点到轴线均方根距离。",cloud="$pc")
spec("estimate_obb","cloud:CloudID","center,axes,size_m","主成分有向包围盒",
     "至少三个非共线点。axes 各行是由主到次的单位轴，size_m 同序。对称物体朝向可能不稳定。",cloud="$pc")
spec("fit_circle","cloud:CloudID","center,normal,radius_m,rms_m","拟合圆孔或圆柱截面",
     "输入已提取的三维圆周边缘点，至少三个非共线点。投影到拟合平面再代数拟合，残差含离面误差。",cloud="$rim")
spec("estimate_alignment","source:Vec3 target:Vec3","delta_m,distance_m,xy_m","估计三维对齐偏差",
     "同一坐标系中目标减源点，返回三维距离及水平误差。只计算几何差，不发运动。",source="$part.center",target="$slot.center")
spec("estimate_clearance","outer_m:Number inner_m:Number","diametral_m,radial_m","计算圆孔插销间隙",
     "输入孔内径与销外径 m，径向间隙为直径差的一半，负值意味着干涉。未计入测量误差。",outer_m="$hole_d",inner_m="$peg_d")


def require(ok, reason="invalid_geometry"):
    if not ok:
        raise ToolError(reason)


class Geometry:
    def __init__(self, store):
        self.store = store

    def _points(self, cloud):
        return self.store.get(cloud,"cloud").astype(float,copy=False)

    def _put(self, points):
        require(len(points), "empty_selection")
        return self.store.put("cloud",points)

    def color_mask(self,image,lower,upper):
        rgb = self.store.get(image,"image")
        lo,hi = np.asarray(lower),np.asarray(upper)
        require(np.all((0<=lo)&(lo<=hi)&(hi<=255)))
        mask = np.all((rgb>=lo)&(rgb<=hi),axis=2)
        require(mask.any(),"empty_selection")
        return self.store.put("mask",mask)

    def mask_stats(self,mask):
        y,x = np.nonzero(self.store.get(mask,"mask"))
        require(len(x),"empty_selection")
        return dict(area_px=len(x), center_uv=[float(x.mean()),float(y.mean())],
                    box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())])

    def depth_stats(self,depth,mask=None):
        d = self.store.get(depth,"depth")
        valid = d>0
        if mask is not None:
            m = self.store.get(mask,"mask")
            require(m.shape==d.shape,"mask_size")
            valid &= m
        z = d[valid]
        require(len(z),"empty_selection")
        a,b,c = np.percentile(z,[5,50,95]).tolist()
        return dict(count=len(z),p05_m=a,median_m=b,p95_m=c)

    def crop_cloud(self,cloud,lower,upper):
        p = self._points(cloud)
        require(np.all(np.asarray(lower)<=upper))
        return self._put(p[np.all((p>=lower)&(p<=upper),axis=1)])

    def merge_clouds(self,clouds):
        arrays = [self.store.get(c,"cloud") for c in clouds]
        require(sum(len(p) for p in arrays)*24<=self.store.limit,"increase_session_memory")
        return self._put(np.concatenate(arrays))

    def filter_cloud(self,cloud,sigma=3.5):
        require(sigma>0)
        p = self._points(cloud)
        r = np.linalg.norm(p-np.median(p,axis=0),axis=1)
        m = np.median(r)
        return self._put(p[r<=m+sigma*1.4826*np.median(abs(r-m))+1e-12])

    def cloud_stats(self,cloud):
        p = self._points(cloud)
        a,b,c = np.percentile(p,[5,50,95],axis=0).tolist()
        return dict(count=len(p),center=p.mean(0).tolist(),lower=p.min(0).tolist(),
                    upper=p.max(0).tolist(),span=np.ptp(p,axis=0).tolist(),p05=a,p50=b,p95=c)

    def cross_section(self,cloud,axis,center,thickness):
        require(axis in (0,1,2) and thickness>0)
        p = self._points(cloud)
        return self._put(p[abs(p[:,axis]-center)<=thickness/2])

    def height_profile(self,cloud,axis=0,bins=12):
        require(axis in (0,1) and 2<=bins<=128)
        p = self._points(cloud)
        x,z = p[:,axis],p[:,2]
        require(np.ptp(x)>0,"degenerate_geometry")
        edges = np.linspace(x.min(),x.max(),bins+1)
        idx = np.searchsorted(edges[1:-1],x,side="right")
        rows = []
        for i in range(bins):
            v = z[idx==i]
            a,b = np.percentile(v,[50,95]).tolist() if len(v) else (None,None)
            rows.append(dict(at_m=float((edges[i]+edges[i+1])/2),count=len(v),p50_m=a,p95_m=b))
        return dict(bins=rows,range_m=[float(x.min()),float(x.max())])

    def _basis(self,cloud,rank=2):
        p = self._points(cloud)
        center = p.mean(0)
        x = p-center
        vals,vec = np.linalg.eigh(x.T@x)
        require(vals[-rank]>max(1e-20,vals[-1]*1e-12),"degenerate_geometry")
        axes = vec.T[::-1].copy()
        axes[2] = np.cross(axes[0],axes[1])
        return center,axes,x@axes.T

    def fit_plane(self,cloud):
        c,r,x = self._basis(cloud)
        return dict(center=c.tolist(),normal=r[2].tolist(),offset=float(-c@r[2]),
                    rms_m=float(np.sqrt(np.mean(x[:,2]**2))))

    def fit_line(self,cloud):
        c,r,x = self._basis(cloud,1)
        return dict(center=c.tolist(),axis=r[0].tolist(),
                    rms_m=float(np.sqrt(np.mean(np.sum(x[:,1:]**2,axis=1)))))

    def estimate_obb(self,cloud):
        c,r,x = self._basis(cloud)
        mid = (x.max(0)+x.min(0))/2
        return dict(center=(c+mid@r).tolist(),axes=r.tolist(),size_m=np.ptp(x,axis=0).tolist())

    def fit_circle(self,cloud):
        c,r,x = self._basis(cloud)
        p = x[:,:2]
        a = np.column_stack((2*p,np.ones(len(p))))
        u,v,k = np.linalg.lstsq(a,(p*p).sum(1),rcond=None)[0]
        radius = np.sqrt(max(0,k+u*u+v*v))
        require(radius>0,"degenerate_geometry")
        error = np.linalg.norm(p-[u,v],axis=1)-radius
        return dict(center=(c+u*r[0]+v*r[1]).tolist(),normal=r[2].tolist(),
                    radius_m=float(radius),rms_m=float(np.sqrt(np.mean(error**2+x[:,2]**2))))

    def estimate_alignment(self,source,target):
        d = np.asarray(target,float)-source
        return dict(delta_m=d.tolist(),distance_m=float(np.linalg.norm(d)),
                    xy_m=float(np.linalg.norm(d[:2])))

    def estimate_clearance(self,outer_m,inner_m):
        require(min(outer_m,inner_m)>0)
        d = outer_m-inner_m
        return dict(diametral_m=d,radial_m=d/2)


GEOMETRY = tuple(k for k in vars(Geometry) if not k.startswith("_"))
