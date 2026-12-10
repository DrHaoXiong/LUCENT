"""Thread independent probability rows; preserve quadrature, fit and Gaussian draws."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from scipy.special import ndtr
from threadpoolctl import ThreadpoolController
from .rectangles import fast_rectangle
from .copula import rectangle


def count_categories(raw):
    """Sorted observed levels, their inverse map and frequencies for a receiver."""
    raw = np.asarray(raw)
    if (raw.ndim != 1 or raw.dtype.kind not in 'iu' or not raw.size
            or raw.min() < 0 or raw.max() >= raw.size):
        return np.unique(raw, return_inverse=True, return_counts=True)
    # Bound the histogram by the pool size even for very large count values.
    indices = raw.astype(np.intp, copy=False)
    histogram = np.bincount(indices)
    levels = np.flatnonzero(histogram)
    inverse = (np.cumsum(histogram != 0) - 1)[indices]
    return levels.astype(raw.dtype, copy=False), inverse, histogram[levels]


def grouped_pair_indices(distance_ids, left, right, categories):
    """Group by distance and unordered count categories, retaining the first pair's orientation."""
    lower, upper = np.minimum(left, right), np.maximum(left, right)
    # Distance IDs are dense and bounded by the number of selected pairs.
    if len(distance_ids) * categories**2 <= (1 << 63):
        keys = (distance_ids.astype(np.int64, copy=False) * categories + lower) * categories + upper
        axis = None
    else:
        keys = np.column_stack((distance_ids, lower, upper))
        axis = 0
    _, first, weights = np.unique(keys, axis=axis, return_index=True, return_counts=True)
    return first, weights


class ThreadedBackend:
    def __init__(self,geom,threads=4):
        self.geom=geom;self.threads=threads;self.executor=ThreadPoolExecutor(max_workers=threads);self.controller=ThreadpoolController()
        self.distance_ids=np.unique(geom.distance,return_inverse=True)[1];self.fit_seconds=self.bootstrap_seconds=0.;self.fits=self.fallbacks=0
    def probability(self,func,al,ah,bl,bh,r,order=None):
        args=np.broadcast_arrays(al,ah,bl,bh,r);shape=args[-1].shape;size=args[-1].size
        threshold=1024 if order else 16384
        if func is fast_rectangle and order is None:
            # Marginal bounds are shared by the correlation-grid rows. Keep
            # them compact when the usual flat chunks end on row boundaries.
            if self.threads <= 1 or size < threshold:
                return func(al, ah, bl, bh, r)
            if (len(shape) == 2 and np.shape(r) == shape and shape[0] % self.threads == 0
                    and all(np.shape(x) == (1, shape[1]) for x in (al, ah, bl, bh))):
                futures = [self.executor.submit(func, al, ah, bl, bh, block)
                           for block in np.split(r, self.threads)]
                return np.concatenate([future.result() for future in futures])
        if self.threads<=1 or size<threshold:return func(*args) if order is None else func(*args,order)
        flat=[a.ravel() for a in args];cuts=np.linspace(0,size,self.threads+1,dtype=int)
        def part(lo,hi):
            a=[x[lo:hi] for x in flat];return func(*a) if order is None else func(*a,order)
        futures=[self.executor.submit(part,int(lo),int(hi)) for lo,hi in zip(cuts[:-1],cuts[1:])]
        return np.concatenate([f.result() for f in futures]).reshape(shape)
    def fit(self,raw):
        t=time.perf_counter();self.fits+=1;values,labels,counts=count_categories(raw)
        if len(values)<2:raise ValueError('RESPONSE_CONSTANT')
        cumulative=np.r_[0.,np.cumsum(counts)/len(raw)]
        left,right=labels[self.geom.pairs[:,0]],labels[self.geom.pairs[:,1]]
        first,weight=grouped_pair_indices(self.distance_ids,left,right,len(values))
        l,r=left[first],right[first]
        al,ah,bl,bh=cumulative[l],cumulative[l+1],cumulative[r],cumulative[r+1];rho=self.geom.rho[:,first]
        ll=np.log(self.probability(fast_rectangle,al[None,:],ah[None,:],bl[None,:],bh[None,:],rho))@weight
        best=np.argsort(-ll,kind='stable')[:2]
        check=np.log(self.probability(rectangle,al[None,:],ah[None,:],bl[None,:],bh[None,:],rho[best],256))@weight
        drift=np.abs(check-ll[best])
        if drift.max()>.02 or best[np.argmax(check)]!=best[0] or ll[best[0]]-ll[best[1]]<1e-7:
            self.fallbacks+=1;result=self.geom.fit(raw)
        else:
            chosen=int(best[0]);shape=self.geom.model.shapes[chosen]
            result={'shape':chosen,'fraction':shape.fraction,'range_multiplier':shape.range_multiplier,'values':values,'counts':counts,'cumulative':cumulative,'log_likelihood':float(ll[chosen]),'pair_count':len(left),'quadrature_order':0,'quadrature_loglik_drift':float(drift.max())}
        self.fit_seconds+=time.perf_counter()-t;return result
    def bootstrap(self,fit,eps):
        t=time.perf_counter();shape=self.geom.model.shapes[fit['shape']]
        if shape.group==0:z=eps
        else:
            with self.controller.limit(limits=8):z=self.geom.model.bases[shape.group]@(np.sqrt(shape.eigenvalues)[:,None]*eps)
        labels=np.searchsorted(fit['cumulative'][1:],ndtr(z),side='left');result=fit['values'][np.minimum(labels,len(fit['values'])-1)]
        self.bootstrap_seconds+=time.perf_counter()-t;return result
    def close(self):self.executor.shutdown(wait=True)
