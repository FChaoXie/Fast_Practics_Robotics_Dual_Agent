"""Measured arrays only. No simulator access and no implicit motion."""
import numpy as np

from .toolmaking import ToolError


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
