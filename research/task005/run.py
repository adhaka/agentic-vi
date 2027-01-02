"""Frozen Task 005 shared-prefix MFVI runner. See PROTOCOL.md.

Only start after all preflight rows are terminal and freeze.json is written.
The reference archive is not opened by this module.
"""
import argparse, json, os, time, resource, sys, hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
import bridgestan as bs
from agentic_vi.vdp.budget import Denied
from agentic_vi.vdp.probe import Config, streams, pathwise, endpoint, diagnostic
from agentic_vi.vdp.diagnostics import agreement, curvature, drift, gradient, importance, metric, rhat, within_run_rhat
from agentic_vi.vdp.schema import finalize
from research.task005.backend import AtlasBudget,NativeStan
from research.task005.preflight import TARGETS,sha,git

HORIZONS=(250,1000)
MAIN_LIMIT=528384

def convert(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    raise TypeError(type(obj))

def save(path,obj):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,default=convert,allow_nan=False,indent=2)+'\n'); temp.replace(path)

class Trajectory:
    """Same Adam update as probe.fit, with persistent moments across horizons."""
    def __init__(self,d,root,config):
        _,rng=streams(root,config.steps)
        self.rng=rng['train']; self.p=np.stack([rng['init'].standard_normal(d),.25*rng['init'].standard_normal(d)])
        self.first=np.zeros_like(self.p); self.second=np.zeros_like(self.p); self.states=[self.p.copy()]
        self.gradients=[]; self.objectives=[]; self.status='ok'; self.reason=None; self.config=config
    def advance(self,api,horizon,deadline=float('inf')):
        c=self.config
        for step in range(len(self.states),horizon+1):
            if self.status!='ok': break
            if time.monotonic()>=deadline:
                self.status='wall_limit'; self.reason='wall limit before next batch'; break
            p=self.p; lam=p[1].clip(-12,8); eps=self.rng.standard_normal((c.batch,p.shape[1]))
            try:
                values,g=api.value_grad(p[0]+np.exp(lam)*eps)
                grad=pathwise(g,eps,p[1])
                self.first=.9*self.first+.1*grad
                self.second=.999*self.second+.001*grad**2
                candidate=p+c.lr*(self.first/(1-.9**step))/(np.sqrt(self.second/(1-.999**step))+1e-8)
                obj=values.mean()+lam.sum()+len(lam)*(1+np.log(2*np.pi))/2
                if not np.isfinite(candidate).all() or not np.isfinite(obj) or not np.isfinite(self.second).all():
                    raise FloatingPointError('nonfinite optimizer update')
            except Exception as exc:
                self.status='insufficient_budget' if isinstance(exc,Denied) else 'run_failed'; self.reason=str(exc); break
            self.p=candidate; self.states.append(candidate.copy()); self.gradients.append(grad); self.objectives.append(obj)
    def checkpoint(self):
        return dict(raw_states=np.asarray(self.states),preupdate_gradient=np.asarray(self.gradients).reshape(-1,*self.p.shape),preupdate_objective=np.asarray(self.objectives),first=self.first,second=self.second,rng_state=self.rng.bit_generator.state,status=self.status,reason=self.reason,steps=len(self.states)-1)

def allocations(c):
    a={}
    for i in range(4):
        for h,steps in [(250,250),(1000,750)]:
            for k,need in [('train',2*c.batch*steps),('gradient',2*c.G),('importance',c.S),('curvature',4*c.J*c.R)]: a[f'{h}/{i}/{k}']=need
    return a

def checkpoint_profile(trajs,h,c,meter,id,source,deadline):
    runs=[]; windows=[]; manifests=[]; d=trajs[0].p.shape[1]
    for i,tr in enumerate(trajs):
        seeds,rng=streams(i,h); manifests.append(seeds)
        e=endpoint(tr.p); raw=np.asarray(tr.states)[1:]; n=len(raw)//2
        win=np.concatenate([raw[:,0],raw[:,1].clip(-12,8)],axis=1)[len(raw)-n:]; windows.append(win)
        status=tr.status if len(raw)<h else 'ok'
        rec=dict(id=i,start=endpoint(tr.states[0]),end=e,steps=len(raw),status=status,reason=tr.reason,drift=drift(win))
        rec['within_run_rhat'] = within_run_rhat(win) if status == 'ok' else metric(None, 'ratio', 0, status)
        runs.append(rec)
        if status!='ok' or time.monotonic()>=deadline:
            for key in ('gradient','importance','curvature'):
                rec[key]=metric(None,'unavailable',0,'run_failed' if status!='ok' else 'insufficient_budget',warnings=[status if status!='ok' else 'wall limit'])
            continue
        mu,sigma=tr.p[0],np.exp(e['effective_lambda']); scope=lambda k: meter.scope(f'{h}/{i}/{k}')
        eps=rng['gradient'].standard_normal((c.G,d))
        rec['gradient']=diagnostic(lambda:gradient(scope('gradient').value_grad(mu+eps*sigma)[1],eps,sigma),c.G,'standardized')
        if e['clamp_flags'].any():
            rec['gradient']['warnings'].append('clamped endpoint, effective-parameter gradient')
            if rec['gradient']['status']=='ok': rec['gradient']['status']='inconclusive'
        eps=rng['importance'].standard_normal((c.S,d)); x=mu+eps*sigma
        logq=-.5*(eps**2+np.log(2*np.pi)).sum(axis=1)-e['effective_lambda'].sum()
        rec['importance']=diagnostic(lambda:importance(scope('importance').value(x)-logq),c.S,'weights and nats') if time.monotonic()<deadline else metric(None,'unavailable',0,'insufficient_budget',warnings=['wall limit'])
        def measure():
            z=rng['curvature'].choice([-1.,1.],size=(c.R,d)); points=np.repeat(x[:c.J],c.R,axis=0); directions=np.tile(z*sigma,(c.J,1))
            _,_,hz=scope('curvature').value_grad_hvp(points,directions)
            return curvature((hz*sigma).reshape(c.J,c.R,d),z,rng['bootstrap'],c.bootstrap)
        rec['curvature']=diagnostic(measure,c.J*c.R,'standardized curvature') if time.monotonic()<deadline else metric(None,'unavailable',0,'insufficient_budget',warnings=['wall limit'])
    valid=all(r['status']=='ok' for r in runs)
    rh=rhat(np.stack(windows) if valid and len(set(map(len,windows)))==1 else None)
    matrix=[[0. if a==b and runs[a]['status']=='ok' else None for b in range(4)] for a in range(4)]; pairs={}
    for i,j in combinations(range(4),2):
        if any(runs[k]['status']!='ok' for k in (i,j)):
            pairs[f'{i}-{j}']=metric(None,'nats',0,'run_failed'); continue
        a,b=(runs[k]['end'] for k in (i,j)); v=agreement((a['mu'],a['effective_lambda']),(b['mu'],b['effective_lambda'])); pairs[f'{i}-{j}']=metric(v,'nats',2); matrix[i][j]=matrix[j][i]=v['joint']
    vals=[p['value']['joint'] for p in pairs.values() if p['status']=='ok']; budget=meter.report()
    for i,r in enumerate(runs): r['costs']={k:sum(budget['ledger'][f'{hh}/{i}/{k}']['used'] for hh in HORIZONS if hh<=h) for k in ('train','gradient','importance','curvature')}
    pointers=lambda name:[f'runs/{i}/{name}' for i in range(4)]
    missing=[f'runs/{i}/{name}' for i,r in enumerate(runs) for name in ('gradient','importance','curvature','drift','within_run_rhat') if r[name]['status']!='ok']
    return finalize(dict(schema_version='vdp/0.1',protocol_revision='task005/1',source_commit=source,target_instance_id=id,dimension=d,dtype='float64',transform='Stan unconstrained with Jacobian',configuration=dict(steps=h,batch=c.batch,G=c.G,S=c.S,J=c.J,R=c.R,bootstrap=c.bootstrap,lr=c.lr,common_start=False),rng_manifest=manifests,budget=budget,runs=runs,profile=dict(optimization=dict(rhat=rh,within_run_rhat=pointers('within_run_rhat'),drift=pointers('drift'),stationarity=pointers('gradient'),agreement=dict(matrix=matrix,pairs=pairs,median=np.median(vals) if valid else None,maximum=max(vals) if valid else None)),dependence=pointers('curvature'),geometry=pointers('curvature'),tails=pointers('importance'),possible_basins=metric(None,'basins',4,'inconclusive',warnings=['see agreement, ELBO, drift and gradient'])),evidence=dict(missing_or_flagged=missing,recommendation='abstain',warnings=['Four starts can miss modes; optimizer iterates are not posterior samples.'])) )

def run_target(row,build,out,source,deadline):
    id,d=row['id'],row['d']; target=build/id; model_name=Path(row['manifest']['paths']['model']).stem
    lib=target/(model_name+'_model.so'); data=target/'data.json'
    if sha(lib)!=row['sha256_model_library'] or sha(data)!=row['manifest']['sha256']['data_json']: raise ValueError('hash mismatch')
    model=bs.StanModel(lib,data,seed=1234); native=NativeStan(model); c=Config(1000)
    meter=AtlasBudget(MAIN_LIMIT,d,native,allocations(c)); assert sum(allocations(c).values())==MAIN_LIMIT
    trajs=[Trajectory(d,i,c) for i in range(4)]; start=time.monotonic(); results=[]
    for h in HORIZONS:
        for i,tr in enumerate(trajs):
            tr.advance(meter.scope(f'{h}/{i}/train'),h,deadline)
            save(out/f'{id}-{h}-seed{i}-trajectory.json',tr.checkpoint())
        profile=checkpoint_profile(trajs,h,c,meter,id,source,deadline)
        profile['budget']['native_calls']=dict(native.native); profile['budget']['seconds']=time.monotonic()-start
        profile['budget']['peak_process_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        limit=136192 if h==250 else MAIN_LIMIT
        assert profile['budget']['used']<=limit
        path=out/f'{id}-{h}-profile.json'; save(path,profile)
        results.append(dict(horizon=h,profile=path.name,used=profile['budget']['used'],steps=[len(t.states)-1 for t in trajs],statuses=[t.status for t in trajs]))
        print(id,h,results[-1],flush=True)
    return results

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--build',type=Path,required=True); ap.add_argument('--bridgestan',type=Path,required=True); ap.add_argument('--freeze',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    fr=json.loads(args.freeze.read_text()); pf=args.build/'preflight.json'
    if sha(pf)!=fr['preflight_sha256']: raise ValueError('preflight changed')
    source=git(Path.cwd()); assert source==fr['source_commit']; assert fr['main_limit']==5283840
    rows=json.loads(pf.read_text())['results']; assert all(r['status'] in ('passed','failed') for r in rows)
    assert [(r['id'],r['d']) for r in rows]==TARGETS
    args.out.mkdir(parents=True,exist_ok=False); bs.set_bridgestan_path(args.bridgestan.resolve())
    deadline=time.monotonic()+fr['wall_seconds']; index={'source_commit':source,'freeze':fr,'targets':[],'status':'running'}
    for row in rows:
        rec={'id':row['id'],'d':row['d'],'status':'pending'}; index['targets'].append(rec)
        if row['status']!='passed': rec.update(status='preflight_failed',reason=row.get('error'))
        elif row['projected_main_target_seconds']>max(0,deadline-time.monotonic()): rec.update(status='runtime_gate',reason='preflight estimate exceeds remaining wall limit')
        else:
            try: rec.update(status='run_finished',checkpoints=run_target(row,args.build,args.out,source,deadline))
            except Exception as e:
                rec.update(status='run_failed',reason=f'{type(e).__name__}: {e}',checkpoints=[])
                for h in HORIZONS:
                    path=args.out/f"{row['id']}-{h}-profile.json"
                    if path.exists():
                        p=json.loads(path.read_text()); rec['checkpoints'].append(dict(horizon=h,profile=path.name,used=p['budget']['used'],steps=[r['steps'] for r in p['runs']],statuses=[r['status'] for r in p['runs']]))
        save(args.out/'index.json',index)
    index['status']='finished'; save(args.out/'index.json',index)
if __name__=='__main__': main()
