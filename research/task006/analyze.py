"""Independent evaluation, terminal failure ledger and complete-case atlas."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
import bridgestan as bs
from research.task005 import evaluate as ev
from research.task005 import analyze as old
from research.task005.preflight import sha,git
from research.task006.preflight import TARGETS,RELEASE
from research.task006.run import ARMS,HORIZONS,LIMITS,TOTAL_LIMIT,save
from research.task006.complete_radar import render

KEYS=old.KEYS


def table(path,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def optional_json(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def valid(x):
    return x is not None and math.isfinite(x)


def evaluate(rows,index,build,root,results):
    """No density/gradient/HVP calls, only reference reads and transforms."""
    entries=[]
    for arm in index["targets"]:
        target=arm["id"]
        row=rows[target]
        folder=results/target/arm["arm"]
        rec=dict(id=target,arm=arm["arm"],reference_status=arm["reference_status"],fits=[])
        entries.append(rec)
        names=ref=model=None
        error=None
        if arm["reference_status"]=="available" and arm["checkpoints"]:
            try:
                m=row["manifest"]
                lib=build/target/(Path(m["paths"]["model"]).stem+"_model.so")
                data=build/target/"data.json"
                z=root/m["paths"]["reference_archive"]
                assert sha(z)==m["sha256"]["reference_archive"]
                model=bs.StanModel(lib,data,seed=1234)
                names=model.param_names(include_tp=False,include_gq=False)
                ref=ev.reference_matrix(z,names)
            except Exception as exc:
                error=f"{type(exc).__name__}: {exc}"
        for h in HORIZONS:
            p=optional_json(folder/f"{h}-profile.json")
            for seed in range(4):
                base=dict(seed=seed,horizon=h)
                if arm["reference_status"]!="available":
                    val=dict(base,status="reference_unavailable")
                elif p is None:
                    val=dict(base,status="no_checkpoint")
                elif error:
                    val=dict(base,status="mapping_or_evaluation_failed",error=error)
                else:
                    # Same evaluation root and target number across the two settings.
                    ti=next(i for i,t in enumerate(TARGETS) if t[0]==target)
                    val=ev.evaluate_fit(model,ref,names,p["runs"][seed],h,ti)
                rec["fits"].append(val)
        save(results/"evaluation.json",entries)
    return entries


def seed_cost(ledger,seed,h):
    return sum(v["used"] for k,v in ledger.items() if k==f"initial/{seed}" or
               (len(k.split("/"))==3 and int(k.split("/")[0])<=h and int(k.split("/")[1])==seed))


def summarize(index,preflight,evaluation,results):
    emap={(t["id"],t["arm"],f["horizon"],f["seed"]):f for t in evaluation for f in t["fits"]}
    pf={r["id"]:r for r in preflight["results"]}
    profiles=[]
    fits=[]
    for a in index["targets"]:
        id,d,arm=a["id"],a["d"],a["arm"]
        folder=results/id/arm
        final_budget=a["budget"]
        inits=optional_json(folder/"initial.json",[])
        for h in HORIZONS:
            p=optional_json(folder/f"{h}-profile.json")
            budget=p["budget"] if p else final_budget
            if p:
                assert budget["used"]<=LIMITS[h]
            r=dict(id=id,d=d,arm=arm,lr=a["lr"],horizon=h,status=a["status"],
                   reference_status=a["reference_status"],complete_fits=0,
                   used_teu=sum(seed_cost(budget["ledger"],seed,h) for seed in range(4)),
                   rhat_max=None,dependence_median=None,pareto_k_median=None,geometry_median=None,max_pair_kl_per_d=None,
                   arm_elapsed_seconds=a["elapsed_seconds"],checkpoint_elapsed_seconds=budget.get("seconds"))
            if p:
                r["complete_fits"]=sum(run["status"]=="ok" and run["steps"]==h for run in p["runs"])
                rh=p["profile"]["optimization"]["rhat"]
                q=((rh.get("value") or {}).get("maximum") or {}).get("quantiles")
                r["rhat_max"]=q[-1] if q is not None else None
                for key,raw,subkey in [("dependence_median","curvature","dependence"),
                                       ("geometry_median","curvature","geometry"),
                                       ("pareto_k_median","importance","k_hat")]:
                    r[key]=old.median4([old.value(run[raw],subkey) for run in p["runs"]])
                pair=p["profile"]["optimization"]["agreement"]["maximum"]
                r["max_pair_kl_per_d"]=None if pair is None else pair/d
                r["status"]="complete" if r["complete_fits"]==4 and all(valid(r[k]) for k in KEYS) else "partial"
            for seed in range(4):
                e=emap[(id,arm,h,seed)]
                b=dict(id=id,d=d,arm=arm,lr=a["lr"],horizon=h,seed=seed,
                       reference_status=a["reference_status"],eval_status=e["status"],
                       eval_error=e.get("error"),mean_wasserstein_sd=e.get("mean_wasserstein_sd"),
                       mean_abs_standardized_mean_error=e.get("mean_abs_standardized_mean_error"),
                       mean_sd_ratio=e.get("mean_sd_ratio"),valid_coordinates=e.get("valid_coordinates"),
                       cost_teu=seed_cost(budget["ledger"],seed,h),
                       arm_elapsed_seconds=a["elapsed_seconds"],checkpoint_elapsed_seconds=budget.get("seconds"))
                jsec=final_budget["scope_seconds"]
                b["metered_batch_seconds"]=sum(v for k,v in jsec.items() if k==f"initial/{seed}" or
                   (len(k.split("/"))==3 and int(k.split("/")[0])<=h and int(k.split("/")[1])==seed))
                init=inits[seed] if seed<len(inits) else {}
                b.update(initial_elbo=init.get("elbo"),initial_elbo_se=init.get("se"),
                         initial_status=init.get("status"),initial_warnings=json.dumps(init.get("warnings",[])),
                         initial_rng_seed=init.get("seed"))
                if p:
                    run=p["runs"][seed]
                    missing=[]
                    diag_flags={}
                    for key in ("gradient","importance","curvature","drift"):
                        m=run[key]
                        diag_flags[key]=dict(status=m["status"],warnings=m["warnings"])
                        if m["value"] is None: missing.append(key)
                    for key,group in [("k_hat","importance"),("dependence","curvature"),("geometry","curvature")]:
                        if not valid(old.value(run[group],key)):missing.append(key)
                    b.update(stage="checkpoint",fit_status=run["status"],steps=run["steps"],reason=run["reason"],
                             objective_outcome=run["objective_outcome"],objective_reason=run["objective_reason"],
                             checkpoint_elbo=run["checkpoint_elbo"]["elbo"],
                             checkpoint_elbo_se=run["checkpoint_elbo"]["se"],
                             checkpoint_elbo_status=run["checkpoint_elbo"]["status"],
                             gradient_rms=old.value(run["gradient"],"rms"),
                             raw_ess=old.value(run["importance"],"raw_ess"),
                             psis_ess=old.value(run["importance"],"psis_ess"),
                             k_hat=old.value(run["importance"],"k_hat"),
                             dependence=old.value(run["curvature"],"dependence"),
                             geometry=old.value(run["curvature"],"geometry"),
                             unavailable=";".join(missing),
                             diagnostic_flags=json.dumps(diag_flags))
                else:
                    progress=optional_json(folder/f"{h}-seed{seed}-trajectory.json") or optional_json(folder/f"seed{seed}-progress.json",{})
                    steps=min(h,progress.get("steps",0))
                    engineering=a["status"]=="preflight_failed"
                    b.update(stage=pf[id].get("stage","preflight") if engineering else "missing_checkpoint",
                             steps=steps,fit_status=a["status"],reason=a.get("reason"),
                             objective_outcome="not_attempted" if engineering else ("hard" if steps<h else "unevaluable"),
                             objective_reason="engineering gate" if engineering else "checkpoint not persisted",
                             unavailable="checkpoint;gradient;importance;curvature;drift;rhat;agreement")
                fits.append(b)
            r["missing_axes"]=";".join(k for k in KEYS if not valid(r[k]))
            for label in ("hard","soft","improvement","unevaluable","not_attempted"):
                r[label]=sum(b["objective_outcome"]==label for b in fits[-4:])
            r["median_wasserstein_sd"]=old.median4([b["mean_wasserstein_sd"] for b in fits[-4:]])
            profiles.append(r)
    assert len(profiles)==20 and len(fits)==80
    assert len({(r["id"],r["arm"],r["horizon"],r["seed"]) for r in fits})==80
    table(results/"profiles.csv",profiles)
    table(results/"failure_ledger.csv",fits)
    for arm,_ in ARMS:
        subset=[r for r in profiles if r["arm"]==arm]
        p=results/f"profiles_{arm}.csv"
        table(p,subset)
        for suffix in ("svg","png"):
            render(p,results/f"atlas_{arm}.{suffix}",title=f"MFVI | {arm.replace('adam_', 'Adam ')} | Complete VDP profiles only")
    used=sum(a["budget"]["used"] for a in index["targets"])
    assert used==index["total_used"]<=TOTAL_LIMIT
    counts={k:sum(a["budget"][k] for a in index["targets"]) for k in ("f","g","h","attempts","completed","failed","denied")}
    assert used==counts["f"]+counts["g"]+counts["h"]
    audit=dict(main_used_TEUs=used,main_limit=TOTAL_LIMIT,preflight_used_TEUs=preflight["total_used"],preflight_limit=5120,
               end_to_end_used_TEUs=used+preflight["total_used"],end_to_end_limit=TOTAL_LIMIT+5120,
               **counts,arm_seconds=sum(a["elapsed_seconds"] for a in index["targets"]),
               interrupted_reservations=sum(a["budget"]["interrupted_reservation"] is not None for a in index["targets"]),
               planned_profiles=20,completed_profiles=sum(r["status"]=="complete" for r in profiles),
               fit_endpoints=sum(r["complete_fits"] for r in profiles),planned_fit_endpoints=80,
               outcome_counts={label:sum(b["objective_outcome"]==label for b in fits) for label in ("hard","soft","improvement","unevaluable","not_attempted")},
               profile_csv_sha256=sha(results/"profiles.csv"),failure_ledger_sha256=sha(results/"failure_ledger.csv"))
    save(results/"audit.json",audit)
    print(audit,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pdb",type=Path,required=True)
    ap.add_argument("--build",type=Path,required=True)
    ap.add_argument("--bridgestan",type=Path,required=True)
    ap.add_argument("--results",type=Path,required=True)
    a=ap.parse_args()
    index=json.loads((a.results/"index.json").read_text())
    assert index["status"]=="finished"
    assert git(a.pdb)==RELEASE
    assert sha(a.build/"preflight.json")==index["freeze"]["preflight_sha256"]
    assert git(Path.cwd())==index["freeze"]["source_commit"]
    preflight=json.loads((a.build/"preflight.json").read_text())
    rows={r["id"]:r for r in preflight["results"]}
    bs.set_bridgestan_path(a.bridgestan.resolve())
    start=time.monotonic()
    evidence=evaluate(rows,index,a.build,a.pdb/"posterior_database",a.results)
    elapsed=time.monotonic()-start
    save(a.results/"evaluation_meta.json",dict(seconds=elapsed,target_evaluations=0,coordinate_transform_evaluation_only=True))
    summarize(index,preflight,evidence,a.results)


if __name__=="__main__":
    main()
