"""Small recursive probability filter on a known traversable grid.

Mass moves only along clear cardinal edges. Blocked transitions stay put;
unknown cells are not traversed. Heading persistence and detection likelihood
are provisional demo assumptions, not calibrated probabilities.
"""
import numpy as np

DIRECTIONS=np.array([[1,0],[-1,0],[0,1],[0,-1]],float)
MAX_SPEED=2.
EVIDENCE_INTERVAL_NS=250_000_000


class GridSearchBelief:
    def __init__(self, floor, cells, resolution):
        self.resolution=float(resolution)
        self.dt=self.resolution/MAX_SPEED
        self.n=len(cells)
        lookup=np.full(floor.shape,-1,dtype=np.intp)
        lookup[tuple(cells.T)]=np.arange(self.n)
        self.dest=[]
        for direction in DIRECTIONS.astype(int):
            dest=cells+direction
            inside=((dest>=0)&(dest<np.asarray(floor.shape))).all(axis=1)
            idx=np.full(self.n,-1,dtype=np.intp)
            idx[inside]=lookup[tuple(dest[inside].T)]
            self.dest.append(np.where(idx>=0,idx,np.arange(self.n)))
        self.reset()

    def reset(self):
        self.key=None
        self.p=None
        self.tick=0
        self.last_negative_ns=None
        self.last_removed=0.

    def seed(self,key,p,velocity,confidence):
        self.reset()
        self.key=key
        self.p=np.asarray(p,float).copy()
        self.velocity=np.asarray(velocity,float)
        self.confidence=float(confidence)

    def tick_at(self,stamp):
        return max(0,int(np.floor((stamp-self.key)/1e9/self.dt+1e-9)))

    def propagate(self,p,start,end):
        p=p.copy()
        speed=float(np.linalg.norm(self.velocity))
        directional=np.maximum(0.,DIRECTIONS@self.velocity)
        directional/=max(float(directional.sum()),1e-12)
        for tick in range(start,end):
            strength=self.confidence*np.exp(-tick*self.dt/5.)
            drift=strength*min(speed/MAX_SPEED,.80)
            noise=.12+.18*(1.-strength)
            weights=drift*directional+min(noise,.95-drift)/4.
            q=p*(1.-weights.sum())
            for weight,dest in zip(weights,self.dest):
                q+=weight*np.bincount(dest,weights=p,minlength=self.n)
            p=q
        return p

    def current(self,stamp,detectability=None):
        """Update once per evidence timestamp; no invented future misses."""
        end=self.tick_at(stamp)
        if end<self.tick:
            raise ValueError("Search evidence moved backwards")
        self.p=self.propagate(self.p,self.tick,end)
        self.tick=end
        if detectability is not None and (self.last_negative_ns is None or
                stamp-self.last_negative_ns>=EVIDENCE_INTERVAL_NS):
            prior=self.p.sum()
            self.p*=1.-.85*detectability
            total=self.p.sum()
            self.last_removed=1.-float(total/prior) if prior>0 else 0.
            if total>0:self.p/=total
            self.last_negative_ns=stamp
        # The soft posterior retains a fallback for detector/map error. The
        # primary displayed/search-planning hypothesis excludes clear cells.
        primary=self.p.copy()
        if detectability is not None:primary[detectability>=1.]=0.
        support=float(primary.sum())
        return (primary/support if support>1e-12 else None),support

    def forecast(self,p,stamp):
        """Propagate the current primary hypothesis, without new observations."""
        return self.propagate(p,self.tick,max(self.tick,self.tick_at(stamp)))
