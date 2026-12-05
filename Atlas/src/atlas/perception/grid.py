"""Conservative experimental voxel evidence and ground-plane traversability.

A point cloud is NOT a free-space map. Valid surface rays supply free evidence
before a conservative endpoint margin; occupied evidence always wins.
Free evidence requires distinct scan views. Learned-depth errors can still make
this map wrong; this is not a collision-certified real robot map.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


@dataclass
class VoxelMap:
    map_id: str
    origin: np.ndarray
    resolution: float
    state: np.ndarray  # indexed [ix,iy,iz], values above
    meta: dict

    def __post_init__(self):
        self.origin=np.asarray(self.origin,float)
        self.state=np.asarray(self.state)
        if (not self.map_id or self.origin.shape!=(3,) or
                not np.isfinite(self.origin).all() or not np.isfinite(self.resolution)
                or self.resolution<=0 or self.state.ndim!=3 or
                min(self.state.shape)<1 or self.state.size>5_000_000 or
                not np.isin(self.state,[UNKNOWN,FREE,OCCUPIED]).all()):
            raise ValueError("Invalid voxel map")

    def index(self,p):
        a=np.asarray(p,float)
        if a.shape!=(3,) or not np.isfinite(a).all():
            raise ValueError("Invalid metric point")
        i=np.floor((a-self.origin)/self.resolution).astype(int)
        if (i<0).any() or (i>=self.state.shape).any():
            return None
        return tuple(map(int, i))

    def center(self,idx):
        return self.origin+(np.asarray(idx)+.5)*self.resolution

    def save(self,path):
        with Path(path).open("xb") as f:
            np.savez_compressed(f,state=self.state,origin=self.origin,
                                resolution=self.resolution,map_id=self.map_id,
                                meta=json.dumps(self.meta,allow_nan=False))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            return cls(str(d["map_id"].item()),d["origin"],float(d["resolution"]),
                       d["state"],json.loads(str(d["meta"].item())))

    def ray_indices(self,a,b):
        """Sample a segment at <= quarter voxel intervals, including endpoints.
        Approximate traversal; not a formal supercover / safety certification.
        Out-of-bounds is explicitly None rather than treated as free.
        """
        a,b=np.asarray(a,float),np.asarray(b,float)
        distance=float(np.linalg.norm(b-a))
        n=max(1,int(np.ceil(distance/(self.resolution*.25))))
        if n>20000:
            raise ValueError("Ray exceeds bounded traversal budget")
        previous=object()
        for i in range(n+1):
            idx=self.index(a+(b-a)*(i/n))
            if idx!=previous:
                yield idx
                previous=idx

    def visible(self,a,b):
        """Same quarter-voxel samples as ray_indices, evaluated in a bounded batch."""
        a,b=np.asarray(a,float),np.asarray(b,float)
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():
            raise ValueError("Invalid metric ray")
        distance=float(np.linalg.norm(b-a))
        n=max(1,int(np.ceil(distance/(self.resolution*.25))))
        if n>20000:
            raise ValueError("Ray exceeds bounded traversal budget")
        samples=a+(b-a)*(np.arange(n+1,dtype=float)/n)[:,None]
        indices=np.floor((samples-self.origin)/self.resolution)
        # Unknown or out-of-map rays do not count as useful expected visibility.
        if (indices<0).any() or (indices>=self.state.shape).any():
            return False
        return bool(np.all(self.state[tuple(indices.astype(np.intp).T)]==FREE))

    def ground_clearance(self,height_m,radius_m,floor_z=0.,floor_margin_m=.12):
        if min(height_m,radius_m)<=0 or floor_margin_m<0 or height_m<=floor_margin_m:
            raise ValueError("Invalid footprint/height")
        z0=int(np.floor((floor_z+floor_margin_m-self.origin[2])/self.resolution))
        z1=int(np.floor((floor_z+height_m-self.origin[2])/self.resolution))
        if not 0<=z0<=z1<self.state.shape[2]:
            raise ValueError("Robot height outside map")
        free=(self.state[:,:,z0:z1+1]==FREE).all(axis=2)
        # Cell center clearance includes half diagonal uncertainty on each cell.
        n=int(np.ceil((radius_m+np.sqrt(2)*self.resolution/2)/self.resolution))
        nx,ny=free.shape
        padded=np.pad(free,n,constant_values=False)
        clear=free.copy()
        for dx in range(-n,n+1):
            for dy in range(-n,n+1):
                if np.hypot(dx,dy)*self.resolution<=radius_m+np.sqrt(2)*self.resolution/2:
                    clear &= padded[n+dx:n+dx+nx,n+dy:n+dy+ny]
        return clear


def from_scene(bundle,lower,upper,*,resolution=.15,stride=12,min_views=2,
               confidence_quantile=.25,surface_margin_m=.2,max_ray_m=15.):
    bundle.require_metric()
    lower,upper=np.asarray(lower,float),np.asarray(upper,float)
    if (lower.shape!=(3,) or upper.shape!=(3,) or not np.isfinite([lower,upper]).all()
            or not (upper>lower).all() or resolution<=0 or stride<1 or
            not 2<=min_views<=len(bundle.xyz) or not 0<=confidence_quantile<1 or
            surface_margin_m<=0 or max_ray_m<=surface_margin_m):
        raise ValueError("Invalid voxel evidence policy")
    shape=tuple(np.ceil((upper-lower)/resolution).astype(int))
    if np.prod(shape,dtype=float)>5_000_000:
        raise ValueError("Voxel budget exceeded")
    vm=VoxelMap(bundle.meta["map_id"],lower,resolution,np.zeros(shape,np.uint8),{})
    votes=np.zeros(shape,np.uint8)
    occupied=np.zeros(shape,bool)
    rays=0
    for i in range(len(bundle.xyz)):
        center=bundle.T_WC[i,:3,3]
        if vm.index(center) is None:
            raise ValueError("Scan camera outside map bounds")
        xyz=bundle.xyz[i,::stride,::stride]
        valid=bundle.valid[i,::stride,::stride]
        score=bundle.confidence[i,::stride,::stride]
        if not valid.any():
            continue
        threshold=np.quantile(score[valid],confidence_quantile)
        # Even low-confidence valid surfaces block navigation conservatively;
        # only confidence-filtered rays support free space.
        seen=np.zeros(shape,bool)
        for p,q in zip(xyz[valid],score[valid]):
            delta=p-center
            distance=float(np.linalg.norm(delta))
            if not 0<distance<=max_ray_m:
                continue
            idx=vm.index(p)
            if idx is not None:
                occupied[idx]=True
            if q<threshold or distance<=surface_margin_m:
                continue
            endpoint=center+delta*(1-surface_margin_m/distance)
            for j in vm.ray_indices(center,endpoint):
                if j is not None:
                    seen[j]=True
            rays+=1
        votes+=seen.astype(np.uint8)
    vm.state[votes>=min_views]=FREE
    vm.state[occupied]=OCCUPIED
    vm.meta=dict(schema="atlas-voxels/1",source_map_id=vm.map_id,
                 evidence="learned surface endpoints and distinct-view ray carving",
                 min_views=min_views,stride=stride,confidence_quantile=confidence_quantile,
                 surface_margin_m=surface_margin_m,rays=rays,
                 counts={str(k):int((vm.state==k).sum()) for k in (UNKNOWN,FREE,OCCUPIED)},
                 physical_safety_validated=False)
    return vm
