"""Bounded engineering preflight. Never fit a variational distribution here."""
import argparse, hashlib, json, os, platform, resource, shutil, subprocess, time, zipfile
from pathlib import Path
import numpy as np
import bridgestan as bs
from research.task005.backend import AtlasBudget, NativeStan

RELEASE='5f3bdb64799058fd76bcab0d3fb42f7f4b8f309a'
TARGETS=[('kilpisjarvi_mod-kilpisjarvi',3),('earnings-logearn_interaction',5),('kidiq-kidscore_interaction',5),('bball_drive_event_0-hmm_drive_0',6),('bball_drive_event_1-hmm_drive_1',6),('mesquite-logmesquite',8),('hudson_lynx_hare-lotka_volterra',8),('nes2000-nes',10),('diamonds-diamonds',26),('mcycle_gp-accel_gp',66)]
FLAGS=['BRIDGESTAN_AD_HESSIAN=true','O=1','-j1']

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,obj):
    with open(path.with_suffix('.tmp'),'w') as f: json.dump(obj,f,indent=2,allow_nan=False)
    path.with_suffix('.tmp').replace(path)

def git(p): return subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()

def load_manifest(root,id,d):
    meta=root/'posteriors'/f'{id}.json'; p=json.loads(meta.read_text())
    stan=root/'models/stan'/f'{p["model_name"]}.stan'
    data=root/'data/data'/f'{p["data_name"]}.json.zip'
    ref=root/'reference_posteriors/draws/draws'/f'{p["reference_posterior_name"]}.json.zip'
    refinfo=root/'reference_posteriors/draws/info'/f'{p["reference_posterior_name"]}.info.json'
    info=json.loads(refinfo.read_text())
    if not all(info['checks_made'].values()): raise ValueError('reference quality checks not all passing')
    # Hash archive bytes and inspect ZIP structure only. Draw values remain evaluator-only.
    with zipfile.ZipFile(ref) as z:
        members=z.namelist()
        if not any(n.endswith('.json') for n in members): raise ValueError('no reference JSON member')
    paths={'posterior_metadata':meta,'model':stan,'data_archive':data,'reference_archive':ref,'reference_info':refinfo}
    return dict(id=id,d=d,paths={k:str(v.relative_to(root)) for k,v in paths.items()},sha256={k:sha(v) for k,v in paths.items()},reference_names=info['diagnostics']['diagnostic_information']['names'],reference_members=members)

def setup(root,work,manifest):
    out=work/manifest['id']; out.mkdir(parents=True,exist_ok=True)
    stan=root/manifest['paths']['model']; dst=out/stan.name
    if not dst.exists() or sha(dst)!=sha(stan): shutil.copyfile(stan,dst)
    with zipfile.ZipFile(root/manifest['paths']['data_archive']) as z:
        name,=[n for n in z.namelist() if n.endswith('.json')]
        data=out/'data.json'; data.write_bytes(z.read(name))
    manifest['sha256']['data_json']=sha(data)
    return dst,data

def check_model(model,d):
    observed=model.param_unc_num()
    if observed!=d: raise ValueError(f'unconstrained dimension {observed} != {d}')
    names=model.param_names(include_tp=False,include_gq=False)
    # BridgeStan returns a list of dotted Stan parameter names.
    return names

def derivative_checks(api,model,d):
    items=[]
    for scale in [0.,.1,-.1]:
        x=scale*np.linspace(-1,1,d); v=np.where(np.arange(d)%2==0,1.,-1.)/np.sqrt(d)
        x=np.asarray(x,dtype=np.float64); v=np.asarray(v,dtype=np.float64)
        fv,g,h=api.value_grad_hvp(x,v)
        hstep=1e-4
        vp,gp=api.value_grad(x+hstep*v); vm,gm=api.value_grad(x-hstep*v)
        approx_g=(vp-vm)/(2*hstep); approx_h=-(gp-gm)/(2*hstep)
        rg=abs(approx_g-g@v)/max(1.,abs(approx_g),abs(g@v))
        rh=np.linalg.norm(approx_h-h)/max(1.,np.linalg.norm(approx_h),np.linalg.norm(h))
        y=model.param_constrain(x,include_tp=False,include_gq=False); back=model.param_unconstrain(y)
        rt=float(np.max(abs(back-x)))
        items.append(dict(relative_g_error=float(rg),relative_hvp_error=float(rh),transform_max_abs_error=rt))
        if rg>3e-4 or rh>3e-3 or rt>1e-8: raise ValueError(f'derivative/transform check failed: {items[-1]}')
    # Fixed small timing design, no fitting or oracle use. 32 full-value, 32 VG, 8 exact HVP.
    points=np.linspace(-.1,.1,32)[:,None]*np.linspace(-1.,1.,d)[None,:]
    directions=np.ones((8,d))/np.sqrt(d)
    timings={}
    for key,fn,n in [('value',lambda:api.value(points),32),('value_grad',lambda:api.value_grad(points),32),('value_grad_hvp',lambda:api.value_grad_hvp(points[:8],directions),8)]:
        t=time.perf_counter(); fn(); timings[key]=(time.perf_counter()-t)/n
    return items,timings

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pdb',type=Path,required=True); ap.add_argument('--bridgestan',type=Path,required=True); ap.add_argument('--work',type=Path,required=True); ap.add_argument('--compile-seconds',type=int,default=300); args=ap.parse_args()
    root=args.pdb.resolve()/'posterior_database'; work=args.work.resolve(); work.mkdir(parents=True,exist_ok=True); bridge=args.bridgestan.resolve()
    assert git(args.pdb)==RELEASE, 'posteriorDB release mismatch'
    bs.set_bridgestan_path(bridge)
    report=dict(status='preflight_only',posteriorDB_commit=RELEASE,source_commit=git(Path.cwd()),python=platform.python_version(),numpy=np.__version__,bridgestan=bs.__version__,stanc_sha256=sha(bridge/'bin/stanc'),build_flags=FLAGS,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],target_limit=1024,overall_limit=10240,results=[])
    # One row for every target, even on interruption.
    report['results']=[dict(id=id,d=d,status='pending') for id,d in TARGETS]; save(work/'preflight.json',report)
    for row in report['results']:
        print('PREFLIGHT',row['id'],flush=True); start=time.perf_counter(); meter=None; native=None
        try:
            manifest=load_manifest(root,row['id'],row['d']); row['manifest']=manifest
            stan,data=setup(root,work,manifest); lib=stan.with_name(stan.stem+'_model.so')
            log=stan.parent/'compile.log'; row['stage']='compile'; tic=time.perf_counter()
            with open(log,'w') as f:
                subprocess.run(['make','-C',str(bridge),*FLAGS,str(lib)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=args.compile_seconds)
            row['compile_seconds']=time.perf_counter()-tic; row['sha256_model_library']=sha(lib)
            row['stage']='model'; model=bs.StanModel(lib,data,seed=1234)
            names=check_model(model,row['d']); row['constrained_names']=names
            # Compare names only; tolerate differing bracket/dotted naming by using exact index normalization.
            import re
            normal=lambda x: re.sub(r'[\[\],]+','.',x).rstrip('.')
            ref_names=manifest['reference_names']
            if set(map(normal,names))!=set(map(normal,ref_names)): raise ValueError('scientific parameter names differ from reference metadata')
            row['stage']='derivatives'; native=NativeStan(model); meter=AtlasBudget(1024,row['d'],native,{'checks':1024})
            row['checks'],row['seconds_per_point']=derivative_checks(meter.scope('checks'),model,row['d'])
            t=row['seconds_per_point']; row['projected_main_target_seconds']=256000*t['value_grad']+2048*t['value_grad']+8192*t['value']+1024*t['value_grad_hvp']
            row['status']='passed'; row.pop('stage',None)
        except Exception as e:
            row['status']='failed'; row['error']=f'{type(e).__name__}: {e}'; print(row['error'],flush=True)
        finally:
            row['budget']=None if meter is None else meter.report(); row['native_calls']=dict(native.native) if native else {}; row['elapsed_seconds']=time.perf_counter()-start
            row['peak_child_rss_kib']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            save(work/'preflight.json',report); print(row['id'],row['status'],row['elapsed_seconds'],flush=True)
    report['total_used']=sum((row['budget'] or {}).get('used',0) for row in report['results']); save(work/'preflight.json',report)

if __name__=='__main__': main()
