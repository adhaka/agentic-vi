"""Descriptive analysis only. Preserve every planned profile and fit, including failures."""
import argparse
import csv
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from research.task005.analyze import KEYS, AXES, median4, value, display, table
from research.task007.design import HORIZONS, ROOTS, ARMS, TARGETS, TOTAL_LIMIT


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def finite(x):
    return x is not None and math.isfinite(x)


def param_label(target):
    return "NCP" if "noncentered" in target else "CP"


def analyze(root, out, allow_partial=False):
    index=load(root/"index.json")
    assert index is not None
    if not allow_partial: assert index["status"]=="finished"
    out.mkdir(parents=True,exist_ok=True)
    profiles=[]; fits=[]
    for armrec in index["targets"]:
        target,arm=armrec["id"],armrec["arm"]
        folder=root/target/arm
        # A terminal record can arrive before the parent updates the full index.
        terminal=load(folder/"terminal.json",armrec)
        initial=load(folder/"initial.json",[])
        for h in HORIZONS:
            p=load(folder/f"{h}-profile.json")
            r=dict(id=target,parameterization=param_label(target),arm=arm,lr=armrec["lr"],horizon=h,
                   reference_status="reference_unavailable",status="missing_checkpoint",
                   complete_fits=0,used_teu=None,elapsed_seconds=None,elapsed_seconds_scope=None,
                   **dict.fromkeys(KEYS),median_elbo=None,median_raw_ess=None)
            if p is not None:
                r["used_teu"]=p["budget"]["used"]
                r["elapsed_seconds"]=p["budget"]["seconds"]
                r["elapsed_seconds_scope"]=p["budget"].get("elapsed_seconds_scope","original arm elapsed")
                r["complete_fits"]=sum(x["status"]=="ok" and x["steps"]==h for x in p["runs"])
                opt=p["profile"]["optimization"]
                q=((opt["rhat"].get("value") or {}).get("maximum") or {}).get("quantiles")
                r["rhat_max"]=q[-1] if q is not None else None
                pair=opt["agreement"]["maximum"]
                r["max_pair_kl_per_d"]=pair/p["dimension"] if pair is not None else None
                for field,group,key in (("dependence_median","curvature","dependence"),
                                        ("geometry_median","curvature","geometry"),
                                        ("pareto_k_median","importance","k_hat"),
                                        ("median_elbo","importance","elbo"),
                                        ("median_raw_ess","importance","raw_ess")):
                    r[field]=median4([value(run[group],key) for run in p["runs"]])
                r["status"]="complete" if r["complete_fits"]==4 and all(finite(r[k]) for k in KEYS) else "partial"
            r["missing_axes"]=";".join(k for k in KEYS if not finite(r[k]))
            for i in ROOTS:
                rec=dict(id=target,parameterization=param_label(target),arm=arm,horizon=h,seed=i,
                         reference_status="reference_unavailable",fit_status=terminal["status"],steps=0,
                         reason=terminal.get("reason"),objective_outcome="not_attempted",
                         initial_elbo=None,checkpoint_elbo=None,checkpoint_elbo_se=None,
                         raw_ess=None,pareto_k=None,gradient_rms=None,dependence=None,geometry=None,
                         diagnostic_flags=None)
                if i<len(initial): rec["initial_elbo"]=initial[i].get("elbo")
                if p is not None:
                    run=p["runs"][i]
                    rec.update(fit_status=run["status"],steps=run["steps"],reason=run["reason"],
                               objective_outcome=run["objective_outcome"],objective_reason=run["objective_reason"],
                               checkpoint_elbo=run["checkpoint_elbo"].get("elbo"),checkpoint_elbo_se=run["checkpoint_elbo"].get("se"),
                               raw_ess=value(run["importance"],"raw_ess"),pareto_k=value(run["importance"],"k_hat"),
                               gradient_rms=value(run["gradient"],"rms"),
                               dependence=value(run["curvature"],"dependence"),geometry=value(run["curvature"],"geometry"),
                               diagnostic_flags=json.dumps({k:dict(status=run[k]["status"],warnings=run[k]["warnings"])
                                                            for k in ["gradient","importance","curvature","drift"]}))
                else:
                    progress=load(folder/f"root{i}"/"progress.json",{})
                    rec["steps"]=min(h,progress.get("steps",0))
                    if progress.get("status") not in (None,"ok"):
                        rec.update(fit_status=progress["status"],reason=progress.get("reason"))
                    if terminal["status"] in ("finished","worker_failed","wall_limit"):
                        rec["objective_outcome"]="hard" if rec["steps"]<h else "unevaluable"
                fits.append(rec)
            profiles.append(r)
    assert len(profiles)==len(TARGETS)*len(ARMS)*len(HORIZONS)==16
    assert len(fits)==len(profiles)*len(ROOTS)==64
    table(out/"profiles.csv",profiles); table(out/"failure_ledger.csv",fits)
    # Complete polygons only, with one explicitly annotated panel per planned checkpoint.
    colors={"CP":"#237C9D","NCP":"#BC582F"}
    angles=np.linspace(0,2*np.pi,len(KEYS),endpoint=False); closed=np.r_[angles,angles[0]]
    for arm,lr in ARMS:
        subset=[r for r in profiles if r["arm"]==arm]
        eligible=[r for r in subset if r["status"]=="complete"]
        if not eligible:
            print(arm,"no eligible complete profiles",flush=True)
            continue
        fig,axs=plt.subplots(2,2,figsize=(10,9),subplot_kw={"projection":"polar"})
        for ax,h in zip(axs.flat,HORIZONS):
            ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
            ax.set_xticks(angles,AXES,fontsize=10); ax.tick_params(pad=12)
            ax.set_ylim(0,1); ax.set_yticks([.25,.5,.75,1],["","","",""])
            ax.set_title(f"{h:,} updates",pad=18,fontsize=12)
            absent=[]
            for r in subset:
                if r["horizon"]!=h: continue
                tag=r["parameterization"]; color=colors[tag]
                if r["status"]=="complete":
                    vals=[display(r[k],j) for j,k in enumerate(KEYS)]
                    ax.plot(closed,[*vals,vals[0]],color=color,lw=2,marker="o",ms=4)
                    ax.fill(closed,[*vals,vals[0]],color=color,alpha=.065)
                else:
                    absent.append(f'{tag}: {r["status"].replace("_"," ")}')
            if absent: ax.text(.5,-.15,"; ".join(absent),transform=ax.transAxes,ha="center",fontsize=9,color="#56616A")
        fig.suptitle(f"Minnesota Radon · PDP · Adam {lr:g}",fontsize=17,fontweight="semibold",y=.98)
        fig.text(.5,.925,f"{len(eligible)}/8 complete planned profiles · 85 counties, 919 observations",ha="center",fontsize=11)
        fig.legend([plt.Line2D([0],[0],color=c,lw=2) for c in colors.values()],["Centered","Non-centered"],loc="lower center",bbox_to_anchor=(.5,.04),ncol=2,frameon=False)
        fig.text(.5,.02,"Illustrative monotone axes, not calibrated severity. No missing-to-zero conversion.",ha="center",fontsize=9)
        fig.subplots_adjust(left=.11,right=.89,top=.81,bottom=.15,hspace=.6,wspace=.5)
        for ext in ("png","svg"):
            fig.savefig(out/f"radon_pdp_{arm}.{ext}",dpi=160, bbox_inches="tight")
        plt.close(fig)
    planned=sum(1 for r in profiles if r["status"]=="complete")
    audit=dict(status=index["status"],profiles_planned=16,complete_profiles=planned,
               persisted_profiles=sum(r["status"]!="missing_checkpoint" for r in profiles),
               fit_endpoints_planned=64,completed_fit_endpoints=sum(r["complete_fits"] for r in profiles),
               main_limit=TOTAL_LIMIT,main_used=index.get("total_used"))
    if index.get("continuation"):
        amendment=index["continuation"]
        assert amendment["original_limit"]==TOTAL_LIMIT and amendment["approved_extra"]==4992
        assert amendment["amended_limit"]==TOTAL_LIMIT+amendment["approved_extra"]
        audit.update(approved_interruption_extra=amendment["approved_extra"],amended_main_limit=amendment["amended_limit"],
                     original_run_preserved=True,wall_seconds_original_upper_bound=amendment["original_wall_upper_seconds"],
                     continuation_wall_allowance=amendment["continuation_wall_seconds"])
    if audit["main_used"] is not None: assert audit["main_used"]<=audit.get("amended_main_limit",TOTAL_LIMIT)
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--snapshot",action="store_true")
    args=ap.parse_args(); analyze(args.results,args.output,args.snapshot)
