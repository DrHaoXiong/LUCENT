"""Grid screening and 256-node verification for the fitted count copula."""
from collections import OrderedDict
import ctypes as ct
import time
import weakref

import numpy as np
from scipy.special import ndtr, ndtri, cython_special
from ..copula import quadrature, rectangle
from ..rectangles import fast_rectangle
from ..threaded import count_categories, grouped_pair_indices


def ptr(arr):
    return ct.c_void_p(arr.ctypes.data)

def capsule(name, sig):
    cp=cython_special.__pyx_capi__[name]
    get=ct.pythonapi.PyCapsule_GetPointer
    get.argtypes=[ct.py_object,ct.c_char_p];get.restype=ct.c_void_p
    return get(cp,sig.encode())

def make_probability(lib):
    def probability(func,al,ah,bl,bh,r,order=None):
        bounds=np.ascontiguousarray(np.stack([x.ravel() for x in (al,ah,bl,bh)]))
        r=np.ascontiguousarray(r)
        rows,n=r.shape
        out=np.empty_like(r)
        if order is None:
            z=ndtri(bounds);cdf=ndtr(z)
            lib.rectangles(rows,n,4 if r.size>=16384 else 1,ptr(z),ptr(cdf),ptr(r),ptr(out))
            bad=~np.isfinite(out)|(out<1e-10)
            if bad.any():
                ii,jj=np.nonzero(bad)
                out[ii,jj]=rectangle(*(a[jj] for a in bounds),r[ii,jj],256)
        else:
            al,ah,bl,bh=bounds
            swap=(ah-al)>(bh-bl)
            al,ah,bl,bh=(np.where(swap,bl,al),np.where(swap,bh,ah),np.where(swap,al,bl),np.where(swap,ah,bh))
            spans,inv=np.unique(np.stack((al,ah),axis=1),axis=0,return_inverse=True)
            u,w=quadrature(order)
            latent=ndtri(spans[:,0,None]+(spans[:,1]-spans[:,0])[:,None]*u)
            inputs=[np.ascontiguousarray(x) for x in (inv.astype(np.int64),latent,w,ah-al,bh-bl,ndtri(bl),ndtri(bh),r,out)]
            lib.integrate(rows,n,order,4 if r.size>=1024 else 1,*map(ptr,inputs))
            if not np.isfinite(out).all() or (out<=0).any(): raise ArithmeticError("invalid probability")
        return out
    return probability


class Prepared:
    def __init__(self,n,scalar,vector):
        self.n=n
        self.base=make_probability(scalar)
        self.vector=vector
        self.bound=np.arange(n+1,dtype=float)/n
        self.z=ndtri(self.bound)
        self.u,self.w=quadrature(256)
        self.nodes=OrderedDict()

    def __call__(self,func,al,ah,bl,bh,r,order=None):
        if order!=256:
            return self.base(func,al,ah,bl,bh,r,order)
        # The RC1 fitted empirical marginal has exactly n observations.
        bounds=np.stack([x.ravel() for x in (al,ah,bl,bh)])
        ids=np.rint(bounds*self.n).astype(np.int64)
        if not np.array_equal(self.bound[ids],bounds):
            return self.base(func,al,ah,bl,bh,r,order)
        ia,ib,ic,id_=ids
        # Preserve the original floating span comparison, including exact ties.
        swap=(bounds[1]-bounds[0])>(bounds[3]-bounds[2])
        a,b=np.where(swap,ic,ia),np.where(swap,id_,ib)
        c,d=np.where(swap,ia,ic),np.where(swap,ib,id_)
        stride=self.n+1
        unique,inv=np.unique(a*stride+b,return_inverse=True)
        latent=[]
        for item in unique:
            key=int(item)
            row=self.nodes.get(key)
            if row is None:
                lo,hi=divmod(key,stride)
                start,stop=self.bound[lo],self.bound[hi]
                row=ndtri(start+(stop-start)*self.u)
                self.nodes[key]=row
                if len(self.nodes)>2048:
                    self.nodes.popitem(last=False)
            else:
                self.nodes.move_to_end(key)
            latent.append(row)
        r=np.ascontiguousarray(r)
        out=np.empty_like(r)
        args=[np.ascontiguousarray(x) for x in
              (inv.astype(np.int64),np.stack(latent),self.w,self.bound[b]-self.bound[a],
               self.bound[d]-self.bound[c],self.z[c],self.z[d],r,out)]
        self.vector.integrate(*r.shape,256,4 if r.size>=1024 else 1,*map(ptr,args))
        if not np.isfinite(out).all() or (out<=0).any():
            raise ArithmeticError("invalid rectangle")
        return out


class EmpiricalPairs:
    """Per-worker scratch for a fixed pair layout and a small count support."""

    def __init__(self, pair_count, bounds, rectangles, verifier):
        self.bounds = bounds
        self.rectangles = rectangles
        self.verifier = verifier
        # Filled by empirical_bounds on every fit, including the observed fit.
        self.packed = np.empty((12, pair_count))
        self.span = np.empty(pair_count, dtype=np.int64)
        self.grid_args = ptr(self.packed[0]), ptr(self.packed[4])
        self.check_args = tuple(map(ptr, self.packed[8:]))
        self.outputs = ptr(self.packed), ptr(self.span)

    def probabilities(self, rho, cumulative, check):
        out = np.empty_like(rho)
        if check:
            # Nonempty count categories are already ordered, unique intervals.
            # Use their labels as indices, preserving the original node formula.
            v = self.verifier
            nodes = ndtri(cumulative[:-1, None] + np.diff(cumulative)[:, None] * v.u)
            v.vector.integrate(*rho.shape, 256, 1, ptr(self.span), ptr(nodes),
                               ptr(v.w), *self.check_args, ptr(rho), ptr(out))
            if np.isfinite(out).all() and out.min() > 0:
                return out
        else:
            self.rectangles(*rho.shape, 1, *self.grid_args, ptr(rho), ptr(out))
            if np.isfinite(out).all() and out.min() >= 1e-10:
                return out
        # Preserve generic handling of rare tails and invalid probabilities.
        return None


def make_fit(bounds,counters,tighten=False, *, workspace=None):
    def fit(self,raw):
        start=time.perf_counter()
        self.fits+=1
        values,labels,counts=count_categories(raw)
        n=len(values)
        if n<2: raise ValueError("RESPONSE_CONSTANT")
        cumulative=np.r_[0.,np.cumsum(counts)/len(raw)]
        fixed = self.geom.distinct_pair_layout
        if fixed is None:
            l, r = labels[self.geom.pairs[:, 0]], labels[self.geom.pairs[:, 1]]
            first, w = grouped_pair_indices(self.distance_ids, l, r, n)
            left, right = l[first], r[first]
            rho = np.ascontiguousarray(self.geom.rho[:, first])
        else:
            i, j, w, rho = fixed
            left, right = labels[i], labels[j]
        lo=np.empty(len(rho));hi=np.empty_like(lo)
        if tighten:
            half=.25*np.diff(cumulative)
            inner_l=ndtri(cumulative[:-1]+half)
            inner_u=ndtri(cumulative[1:]-half)
        else:
            inner_l=inner_u=cumulative
        z=ndtri(cumulative)
        inputs=tuple(map(ptr,(z,cumulative,left,right,w,rho,lo,hi)))
        pairs = workspace if fixed is not None and n <= 64 and not tighten else None
        if pairs is not None and len(pairs.span) == rho.shape[1]:
            ok = pairs.bounds(*rho.shape, n, *inputs, *pairs.outputs)
            if not ok:
                pairs = None
        else:
            pairs = None
            ok=bounds(*rho.shape,n,*inputs,ptr(inner_l),ptr(inner_u),int(tighten))
        all_ids=np.arange(len(rho))
        keep=layout=all_ids
        if ok:
            possible=hi>=np.partition(lo,-2)[-2]
            candidates=np.flatnonzero(possible)
            if len(candidates)>=2:
                open_lower=np.isneginf(lo)
                layout=np.flatnonzero(possible | open_lower)
                # If a tail row is competitive, preserve the quadrature batch as well.
                keep=layout if np.any(possible & open_lower) else candidates
        args = None

        def probabilities(ids, check=False):
            nonlocal args
            selected = rho[ids]
            if pairs is not None:
                out = pairs.probabilities(selected, cumulative, check)
                if out is not None:
                    return out
            if args is None:
                args = (cumulative[left][None,:], cumulative[left+1][None,:],
                        cumulative[right][None,:], cumulative[right+1][None,:])
            if check:
                return self.probability(rectangle, *args, selected, 256)
            return self.probability(fast_rectangle, *args, selected)

        def evaluate(ids, layout=None):
            logs = np.log(probabilities(ids))
            if layout is None or len(layout) == len(ids):
                return logs@w
            # A BLAS reduction can round differently when the row count changes.
            # Preserve rows that had an open tail bound, without integrating them.
            positions = np.searchsorted(layout, ids)
            padded = np.zeros((len(layout), logs.shape[1]))
            padded[positions] = logs
            return (padded@w)[positions]
        ll=np.full(len(rho),-np.inf)
        ll[keep]=evaluate(keep, layout)
        best=np.argsort(-ll,kind="stable")[:2]
        if len(keep)<len(rho) and (np.any(ll[keep]<lo[keep]) or np.any(ll[keep]>hi[keep])
                or ll[best[0]]-ll[best[1]]<1.e-7):
            counters["rechecks"]+=1
            ll=evaluate(all_ids)
            best=np.argsort(-ll,kind="stable")[:2]
        counters["evaluated"]+=len(keep)
        counters["fits"]+=1
        check=np.log(probabilities(best, check=True))@w
        drift=np.abs(check-ll[best])
        gap=ll[best[0]]-ll[best[1]]
        if drift.max()>.02 or best[np.argmax(check)]!=best[0] or gap<1.e-7:
            self.fallbacks+=1
            result=self.geom.fit(raw)
        else:
            chosen=int(best[0])
            shape=self.geom.model.shapes[chosen]
            result=dict(shape=chosen,fraction=shape.fraction,range_multiplier=shape.range_multiplier,
                        values=values,counts=counts,cumulative=cumulative,log_likelihood=float(ll[chosen]),
                        pair_count=len(self.geom.pairs),quadrature_order=0,quadrature_loglik_drift=float(drift.max()))
        self.fit_seconds+=time.perf_counter()-start
        return result
    return fit

class Moments:
    def __init__(self,lib):
        self.lib=lib;self.ctx=lib.create_ctx()
        if not self.ctx: raise MemoryError("quadrature moment context")
        self.close=weakref.finalize(self,lib.free_ctx,self.ctx)
    def integrate(self,*args):
        self.lib.moment_integrate(self.ctx,*args)
    def stats(self):
        data=np.zeros(5,np.uint64)
        self.lib.context_stats(self.ctx,ptr(data))
        return data.tolist()
