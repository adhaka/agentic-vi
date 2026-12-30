"""Post-run presentation-only charts; consume the frozen CSVs without refitting."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from research.task005.analyze import radar,KEYS,AXES,display
from research.task005.preflight import TARGETS

def row_cast(r):
    out=dict(r)
    for key in ['horizon','used_teu',*KEYS,'median_wasserstein_sd']:
        out[key]=float(r[key]) if r.get(key) else None
    out['horizon']=int(out['horizon']); return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True); a=p.parse_args(); r=a.results
    profiles=[row_cast(x) for x in csv.DictReader(open(r/'profiles.csv'))]; fits=list(csv.DictReader(open(r/'per_fit.csv')))
    fig,axs=plt.subplots(2,5,figsize=(17,9),subplot_kw={'projection':'polar'}); fig.subplots_adjust(hspace=.65,wspace=.60,left=.035,right=.965,top=.81,bottom=.10)
    for i,ax in enumerate(axs.flat):
        radar(ax,profiles[2*i:2*i+2],TARGETS[i][0].replace('-','\n',1))
        if all(x['used_teu'] is None for x in profiles[2*i:2*i+2]): ax.text(.5,.5,'Preflight\nfailed',ha='center',va='center',fontsize=8,color='#6b7280',transform=ax.transAxes)
    handles=[plt.Line2D([0],[0],color=c,lw=2,label=h) for c,h in [('#277da1','250 updates'),('#e76f51','1,000 updates')]]
    fig.legend(handles=handles,loc='lower center',ncol=2,bbox_to_anchor=(.5,.015)); fig.suptitle('Task 005 — MFVI diagnostic atlas',fontsize=17,y=.98); fig.text(.5,.94,'Common monotone display scales; absent axes are unavailable, not zero.',ha='center',fontsize=11)
    for ext in ('svg','png'): fig.savefig(r/f'atlas.{ext}',dpi=150,bbox_inches='tight')
    plt.close(fig)
    eligible=[t for t,d in TARGETS if any(x['id']==t and x['used_teu'] is not None for x in profiles)]; palette=['#277da1','#e76f51','#4d908e','#7c3aed']
    fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for target,ax in zip(eligible,axs.flat):
        pp=[x for x in profiles if x['id']==target and x['used_teu'] is not None]; fs=[x for x in fits if x['id']==target]
        for seed in range(4):
            v=[next((float(f['mean_wasserstein_sd']) for f in fs if int(f['seed'])==seed and int(f['horizon'])==p['horizon'] and f.get('mean_wasserstein_sd')),np.nan) for p in pp]
            ax.plot([p['used_teu']/1000 for p in pp],v,marker='o',ms=4,color=palette[seed],label=f'Seed {seed}')
        ax.plot([p['used_teu']/1000 for p in pp],[p['median_wasserstein_sd'] for p in pp],color='black',linestyle='--',lw=2,label='Median'); ax.set_title(target.replace('-','\n',1),fontsize=9);ax.set_xlabel('Cumulative TEU (thousands)');ax.set_ylabel('Mean marginal W1 / ref. SD');ax.grid(alpha=.2)
    hh,ll=axs.flat[0].get_legend_handles_labels();fig.legend(hh,ll,loc='outside lower center',ncol=5);fig.suptitle('Posterior accuracy at matched computational checkpoints');fig.savefig(r/'quality_cost.svg');fig.savefig(r/'quality_cost.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained'); colors=['#264653','#2a9d8f','#e76f51','#7c3aed','#c0841a']
    for target,ax in zip(eligible,axs.flat):
        pp=[x for x in profiles if x['id']==target and x['used_teu'] is not None];fs=[x for x in fits if x['id']==target];xs=[p['used_teu']/1000 for p in pp]
        for i,k in enumerate(KEYS):
            ax.plot(xs,[display(p[k],i) for p in pp],'-o',color=colors[i],label=AXES[i],ms=4)
            if i in (1,2,3):
                field={1:'dependence',2:'k_hat',3:'geometry'}[i]
                for j,p in enumerate(pp):
                    for f in fs:
                        if int(f['horizon'])==p['horizon'] and f.get(field): ax.scatter(xs[j],display(float(f[field]),i),color=colors[i],marker='x',s=13,alpha=.5)
        ax.set_ylim(0,1.05);ax.set_title(target.replace('-','\n',1),fontsize=9);ax.set_xlabel('Cumulative TEU (thousands)');ax.set_ylabel('Illustrative transformed value');ax.grid(alpha=.2)
    hh,ll=axs.flat[0].get_legend_handles_labels(); fig.legend(hh,ll,loc='outside lower center',ncol=5);fig.suptitle('VDP measurements at matched computational checkpoints');fig.savefig(r/'diagnostics_cost.svg');fig.savefig(r/'diagnostics_cost.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
