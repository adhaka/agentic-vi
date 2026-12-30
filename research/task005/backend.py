"""Task 005 only: native Stan primitives and the four-TEU HVP charge.

Do not change the original VDP meter or estimators. Reserve a whole batch even
if the backend fails part-way. Native call attempts are tracked independently.
"""
from collections import Counter
from threading import Lock
import numpy as np
from agentic_vi.vdp.budget import Denied, Primitives

COUNTS = {1:(1,0,0), 2:(1,1,0), 3:(2,1,1)}

class AtlasBudget:
    def __init__(self, limit, dimension, backend, allocations):
        if type(limit) is not int or limit < 0 or dimension < 1:
            raise ValueError('invalid budget/dimension')
        if any(type(q) is not int or q < 0 for q in allocations.values()) or sum(allocations.values()) > limit:
            raise ValueError('invalid allocations')
        self.limit, self.dimension, self.backend = limit, dimension, backend
        self.allocations = dict(allocations)
        self.lock = Lock()
        self.ledger = {k:Counter(dict.fromkeys(('attempts','completed','failed','denied','f','g','h','used'),0)) for k in allocations}

    def scope(self,key):
        if key not in self.allocations: raise KeyError(key)
        return Primitives(lambda order,x,v: self.call(key,order,x,v))

    def call(self,key,order,x,v):
        x=np.asarray(x)
        if x.ndim not in (1,2) or not x.size or x.shape[-1] != self.dimension or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError('expected finite float64 points')
        if order == 3 and (not isinstance(v,np.ndarray) or v.shape!=x.shape or v.dtype!=x.dtype or not np.isfinite(v).all()):
            raise ValueError('invalid directions')
        n=x.size//self.dimension
        counts=COUNTS[order]; charge=n*sum(counts); row=self.ledger[key]
        with self.lock:
            row['attempts']+=1
            if charge>self.allocations[key]-row['used']:
                row['denied']+=1
                raise Denied(key)
            row['used']+=charge
            for k,c in zip(('f','g','h'),counts): row[k]+=n*c
        try:
            result=self.backend(order,x,v)
            if len(result)!=order: raise ValueError('wrong output count')
            for i,(a,shape) in enumerate(zip(result,(x.shape[:-1],x.shape,x.shape)[:order])):
                a=np.asarray(a)
                if a.shape!=shape or a.dtype!=np.float64: raise ValueError('invalid primitive output')
                if not (np.isfinite(a)|(np.isneginf(a) if order==1 else False)).all():
                    raise FloatingPointError('nonfinite target value/derivative')
        except Exception:
            with self.lock: row['failed']+=1
            raise
        with self.lock: row['completed']+=1
        return result

    def report(self):
        with self.lock:
            total=Counter(dict.fromkeys(('attempts','completed','failed','denied','f','g','h','used'),0))
            for row in self.ledger.values(): total.update(row)
            assert total['used']==total['f']+total['g']+total['h'] <= self.limit
            return dict(B=self.limit,remaining=self.limit-total['used'],**total,charge_schedule=[1,2,4],allocations=self.allocations.copy(),ledger={k:dict(v) for k,v in self.ledger.items()})

class NativeStan:
    def __init__(self, model):
        self.model=model
        self.native=Counter(dict.fromkeys(('value','value_grad','value_hvp'),0))
    def __call__(self,order,x,v):
        shape=x.shape; d=shape[-1]; points=np.ascontiguousarray(x.reshape(-1,d))
        dirs=None if v is None else np.ascontiguousarray(v.reshape(-1,d))
        vals=np.empty(len(points)); grads=np.empty_like(points); hvps=np.empty_like(points)
        for i,p in enumerate(points):
            if order==1:
                self.native['value']+=1
                vals[i]=self.model.log_density(p,propto=True,jacobian=True)
            else:
                self.native['value_grad']+=1
                vals[i],grads[i]=self.model.log_density_gradient(p,propto=True,jacobian=True)
                if order==3:
                    self.native['value_hvp']+=1
                    fv,hv=self.model.log_density_hessian_vector_product(p,dirs[i],propto=True,jacobian=True)
                    if not np.isclose(fv,vals[i],rtol=1e-8,atol=1e-7): raise FloatingPointError('native density disagreement')
                    hvps[i]=-hv # VDP uses negative Hessian
        return (vals.reshape(shape[:-1]),grads.reshape(shape),hvps.reshape(shape))[:order]
