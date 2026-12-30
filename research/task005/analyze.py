"""Task 005 diagnostic atlas, raw CSVs, and reconciliation after fitting."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.task005.preflight import TARGETS,sha
from research.task005.run import HORIZONS,save
AXES=('R-hat','Dependence','Pareto k','Geometry','Pair KL/d')
KEYS=('rhat_max','dependence_median','pareto_k_median','geometry_median','max_pair_kl_per_d')

def value(metric,key=None):
    p=metric.get('value')
    if key is not None: return (p or {}).get(key)
    return p

def median4(v): return float(np.median(v)) if len(v)==4 and all(x is not None and np.isfinite(x) for x in v) else None

def display(x,i):
    if x is None or not np.isfinite(x): return np.nan
    u=max(x-1 if i==0 else x,0); return u/(1+u)

def radar(ax,rows,title):
    angles=np.linspace(0,2*np.pi,5,endpoint=False); ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1); ax.set_xticks(angles,AXES,fontsize=7); ax.set_ylim(0,1); ax.set_yticks([.25,.5,.75,1],['','','',''],fontsize=5); ax.set_title(title,fontsize=9,pad=14)
    for ri,(r,color) in enumerate(zip(rows,['#277da1','#e76f51'] if len(rows)==2 else ['#277da1' if rows[0]['horizon']==250 else '#e76f51'])):
        x=np.array([display(r.get(k),i) for i,k in enumerate(KEYS)]); angles2=np.r_[angles,angles[0]]; y=np.r_[x,x[0]]
        if np.isfinite(x).any(): ax.plot(angles2,y,color=color,marker='o',ms=3,label=str(r['horizon']))
        if np.isfinite(x).all(): ax.fill(angles2,y,color=color,alpha=.065)
        if not np.isfinite(x).all(): ax.text(.5,-.13-.055*ri,f"{r['horizon']}: {np.isfinite(x).sum()}/5 axes ({r['status']})",transform=ax.transAxes,ha='center',fontsize=6,color=color)

def table(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results',type=Path,required=True); a=ap.parse_args(); root=a.results
    index=json.loads((root/'index.json').read_text()); assert index['status']=='finished'
    evals=json.loads((root/'evaluation.json').read_text()) if (root/'evaluation.json').exists() else []
    evalmap={(e['id'],f.get('horizon'),f.get('seed')):f for e in evals for f in e['fits']}; targets={t['id']:t for t in index['targets']}; profiles=[]; fits=[]; actual=0
    for id,d in TARGETS:
        t=targets[id]; cp={x['horizon']:x for x in t.get('checkpoints',[])}; prev=0
        for h in HORIZONS:
            row=dict(id=id,d=d,horizon=h,status=t['status'],used_teu=None,complete_fits=0)
            if h in cp:
                p=json.loads((root/cp[h]['profile']).read_text()); b=p['budget']; assert b['used']==b['f']+b['g']+b['h']; assert prev<=b['used']<=(136192 if h==250 else 528384); prev=b['used']
                row.update(used_teu=b['used'],f=b['f'],g=b['g'],hvp=b['h'],complete_fits=sum(r['status']=='ok' for r in p['runs']),status='complete' if all(r['status']=='ok' for r in p['runs']) else 'partial')
                rh=p['profile']['optimization']['rhat']; q=((rh.get('value') or {}).get('maximum') or {}).get('quantiles'); row['rhat_max']=q[-1] if q is not None else None
                for k,raw,subkey in [('dependence_median','curvature','dependence'),('geometry_median','curvature','geometry'),('pareto_k_median','importance','k_hat')]: row[k]=median4([value(r[raw],subkey) for r in p['runs']])
                pair=p['profile']['optimization']['agreement']['maximum']; row['max_pair_kl_per_d']=None if pair is None else pair/d
                for r in p['runs']:
                    w=r['importance']; g=r['gradient']; ev=evalmap.get((id,h,r['id']),{}); e=dict(id=id,d=d,horizon=h,seed=r['id'],status=r['status'],step=r['steps'],elbo=value(w,'elbo'),elbo_se=(w.get('uncertainty') or {}).get('elbo_se'),raw_ess=value(w,'raw_ess'),psis_ess=value(w,'psis_ess'),k_hat=value(w,'k_hat'),gradient_rms=value(g,'rms'),dependence=value(r['curvature'],'dependence'),geometry=value(r['curvature'],'geometry'),eval_status=ev.get('status','not_evaluated'),mean_wasserstein_sd=ev.get('mean_wasserstein_sd'),mean_abs_standardized_mean_error=ev.get('mean_abs_standardized_mean_error'),mean_sd_ratio=ev.get('mean_sd_ratio'),valid_coordinates=ev.get('valid_coordinates'))
                    fits.append(e)
                if any(row.get(k) is None for k in KEYS): row['status']='partial'
                row['median_wasserstein_sd']=median4([fits[-4+i]['mean_wasserstein_sd'] for i in range(4)])
            else:
                for i in range(4): fits.append(dict(id=id,d=d,horizon=h,seed=i,status=t['status']))
            profiles.append(row)
        actual+=prev
    assert actual<=5283840
    table(root/'profiles.csv',profiles); table(root/'per_fit.csv',fits)
    fig,axs=plt.subplots(2,5,figsize=(17,7.6),subplot_kw={'projection':'polar'}); fig.subplots_adjust(hspace=.55,wspace=.65,left=.035,right=.965,top=.89,bottom=.1)
    for i,ax in enumerate(axs.flat): radar(ax,profiles[2*i:2*i+2],TARGETS[i][0].replace('-','\n',1))
    handles=[plt.Line2D([0],[0],color=c,lw=2,label=h) for c,h in [('#277da1','250 updates'),('#e76f51','1,000 updates')]]
    fig.legend(handles=handles,loc='lower center',ncol=2); fig.suptitle('Task 005 • MFVI diagnostic atlas | identical monotone axis transforms; gaps = unavailable',fontsize=14)
    for ext in ('svg','png'): fig.savefig(root/f'atlas.{ext}',dpi=150,bbox_inches='tight'); plt.close(fig) if ext=='png' else None
    mat=np.array([[display(p.get(k),i) for i,k in enumerate(KEYS)] for p in profiles]); fig,ax=plt.subplots(figsize=(8,10)); im=ax.imshow(np.ma.masked_invalid(mat),aspect='auto',vmin=0,vmax=1,cmap='viridis'); ax.set_xticks(range(5),AXES,rotation=35,ha='right'); ax.set_yticks(range(20),[p['id']+' / '+str(p['horizon']) for p in profiles],fontsize=7); fig.colorbar(im,ax=ax,label='illustrative transformed value'); ax.set_title('Diagnostic profile heatmap'); fig.tight_layout()
    fig.savefig(root/'heatmap.svg'); fig.savefig(root/'heatmap.png',dpi=150); plt.close(fig)
    individual=root/'individual'; individual.mkdir(exist_ok=True)
    for row in profiles:
        fig,ax=plt.subplots(figsize=(4.5,4.5),subplot_kw={'projection':'polar'}); radar(ax,[row],row['id']+' / '+str(row['horizon'])); fig.savefig(individual/f"{row['id']}-{row['horizon']}.svg",bbox_inches='tight'); plt.close(fig)
    audit=dict(main_used_TEUs=actual,main_limit=5283840,profiles_planned=20,profiles_generated=sum(p.get('used_teu') is not None for p in profiles),complete_profiles=sum(p['status']=='complete' for p in profiles),complete_fits=sum(p.get('complete_fits',0) for p in profiles),fit_endpoints_planned=80,profile_csv_sha256=sha(root/'profiles.csv'),per_fit_csv_sha256=sha(root/'per_fit.csv'))
    save(root/'audit.json',audit); print(audit,flush=True)
if __name__=='__main__': main()
