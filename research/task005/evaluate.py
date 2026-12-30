"""Independent evaluator. Run only after index.json is marked finished."""
import argparse, json, re, zipfile
from pathlib import Path
import numpy as np
import bridgestan as bs
from scipy.stats import wasserstein_distance
from research.task005.preflight import sha,git,RELEASE
from research.task005.run import save

# posteriorDB uses bracket-indexed names; BridgeStan uses dot-indexed names.
def normalize(name): return re.sub(r'[\[\],\s]+','.',name).rstrip('.')

def reference_matrix(path,names):
    with zipfile.ZipFile(path) as z:
        name,=[n for n in z.namelist() if n.endswith('.json')]; raw=json.loads(z.read(name))
    chains=raw if isinstance(raw,list) else [raw]
    vectors=[]
    for chain in chains:
        if not isinstance(chain,dict): raise ValueError('unsupported reference JSON chain structure')
        mapped={normalize(k):np.asarray(v,dtype=np.float64) for k,v in chain.items()}
        cols=[mapped[normalize(k)] for k in names]
        if any(a.ndim!=1 for a in cols) or len({len(a) for a in cols})!=1: raise ValueError('invalid reference shape')
        vectors.append(np.column_stack(cols))
    a=np.concatenate(vectors,axis=0)
    if len(a)!=10000 or not np.isfinite(a).all(): raise ValueError('reference not 10,000 finite draws')
    return a

def evaluate_fit(model,ref,names,run,h,target_number):
    rec=dict(seed=run['id'],horizon=h,fit_status=run['status'],steps=run['steps'],valid_coordinates=0,total_coordinates=len(names))
    if run['steps']==0: return dict(rec,status='no_trained_endpoint')
    try:
        rng=np.random.default_rng(np.random.SeedSequence([5005,target_number,h,run['id']]))
        e=run['end']; mu=np.asarray(e['mu']); std=np.exp(e['effective_lambda']); points=mu+std*rng.standard_normal((10000,len(mu)))
        q=np.array([model.param_constrain(p,include_tp=False,include_gq=False) for p in points])
        if q.shape!=ref.shape or not np.isfinite(q).all(): raise ValueError('invalid constrained samples')
        sd=ref.std(axis=0,ddof=1); qs=[.05,.5,.95]; rq=np.quantile(ref,qs,axis=0); qq=np.quantile(q,qs,axis=0)
        coord=[]
        for i,k in enumerate(names):
            c=dict(name=k)
            if not np.isfinite(sd[i]) or sd[i]<=0: c['status']='undefined_reference_sd'
            else: c.update(status='ok',wasserstein_sd=wasserstein_distance(q[:,i],ref[:,i])/sd[i],mean_error_sd=(q[:,i].mean()-ref[:,i].mean())/sd[i],sd_ratio=q[:,i].std(ddof=1)/sd[i],quantile_errors_sd=(qq[:,i]-rq[:,i])/sd[i])
            coord.append(c)
        ok=[x for x in coord if x['status']=='ok']; rec.update(status='ok' if ok else 'undefined',coordinates=coord,valid_coordinates=len(ok),mean_wasserstein_sd=np.mean([v['wasserstein_sd'] for v in ok]) if ok else None,mean_abs_standardized_mean_error=np.mean([abs(v['mean_error_sd']) for v in ok]) if ok else None,mean_sd_ratio=np.mean([v['sd_ratio'] for v in ok]) if ok else None)
    except Exception as e: rec.update(status='mapping_or_evaluation_failed',error=f'{type(e).__name__}: {e}')
    return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pdb',type=Path,required=True); ap.add_argument('--build',type=Path,required=True); ap.add_argument('--bridgestan',type=Path,required=True); ap.add_argument('--results',type=Path,required=True); args=ap.parse_args()
    root=args.pdb.resolve()/'posterior_database'; assert git(args.pdb)==RELEASE
    pf=json.loads((args.build/'preflight.json').read_text()); index=json.loads((args.results/'index.json').read_text()); assert index['status']=='finished'; assert index['freeze']['preflight_sha256']==sha(args.build/'preflight.json')
    bs.set_bridgestan_path(args.bridgestan.resolve()); records=[]
    for ti,(row,target) in enumerate(zip(pf['results'],index['targets'])):
        id=row['id']; rec=dict(id=id,status=target['status'],fits=[]); records.append(rec)
        for cp in target.get('checkpoints',[]):
            try:
                m=row['manifest']; folder=args.build/id; lib=folder/(Path(m['paths']['model']).stem+'_model.so'); z=root/m['paths']['reference_archive']; assert sha(z)==m['sha256']['reference_archive']
                model=bs.StanModel(lib,folder/'data.json',seed=1234); names=model.param_names(include_tp=False,include_gq=False)
                ref=reference_matrix(z,names); profile=json.loads((args.results/cp['profile']).read_text())
                for r in profile['runs']: rec['fits'].append(evaluate_fit(model,ref,names,r,cp['horizon'],ti))
            except Exception as e: rec['fits'].append(dict(horizon=cp['horizon'],status='mapping_or_evaluation_failed',error=f'{type(e).__name__}: {e}'))
        print(id,'evaluation',len(rec['fits']),flush=True); save(args.results/'evaluation.json',records)
if __name__=='__main__': main()
