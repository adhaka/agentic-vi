"""Frozen Task 006 paired Adam study. No posterior reference values are read here."""
import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import bridgestan as bs
from agentic_vi.vdp.probe import Config
from research.task005 import run as prior
from research.task005.backend import AtlasBudget, NativeStan, COUNTS
from research.task005.preflight import sha, git
from research.task006.preflight import TARGETS

ARMS = (("adam_1e-3", 1e-3), ("adam_1e-4", 1e-4))
HORIZONS = prior.HORIZONS
LIMIT = 532480
LIMITS = {250: 140288, 1000: LIMIT}
TOTAL_LIMIT = 5324800
WALL_SECONDS = 300


def allocations(c):
    return {**prior.allocations(c), **{f"initial/{i}": c.S for i in range(4)}}


def initial_seed(root):
    return int(np.random.SeedSequence([6006, root, 0]).generate_state(1, dtype=np.uint64)[0])


def finite(x):
    return x is not None and math.isfinite(x)


def initial_elbo(api, p, root, c):
    seed = initial_seed(root)
    eps = np.random.default_rng(seed).standard_normal((c.S, p.shape[1]))
    lam = p[1].clip(-12,8)
    logq = -.5*(eps**2+np.log(2*np.pi)).sum(axis=1)-lam.sum()
    rec = dict(seed=seed, n=c.S, elbo=None, se=None, status="ok", warnings=[])
    try:
        logw = api.value(p[0]+np.exp(lam)*eps)-logq
        if not np.isfinite(logw).all():
            rec.update(status="nonfinite", warnings=["nonfinite initial ELBO"], nonfinite_samples=int((~np.isfinite(logw)).sum()))
        else:
            e, s = float(logw.mean()), float(logw.std(ddof=1)/np.sqrt(c.S))
            if finite(e) and finite(s):
                rec.update(elbo=e,se=s)
            else:
                rec.update(status="nonfinite",warnings=["nonfinite initial ELBO or MC SE"])
    except Exception as exc:
        rec.update(status="target_exception",warnings=[f"{type(exc).__name__}: {exc}"])
    return rec


def checkpoint_elbo(r, target_failure=False):
    m = r["importance"]
    v = m.get("value") or {}
    s = (m.get("uncertainty") or {}).get("elbo_se")
    status = "ok" if finite(v.get("elbo")) and finite(s) else "unavailable"
    if target_failure:
        status = "target_exception"
    elif v.get("zero_weights",0) > 0 or m["status"] == "nonfinite":
        status = "nonfinite"
    return dict(elbo=v.get("elbo"),se=s,status=status,warnings=m["warnings"])


def classify(initial, final, fit_status, steps, horizon):
    if fit_status != "ok" or steps < horizon:
        return "hard", f"fit incomplete: {fit_status} ({steps}/{horizon})"
    for label, rec in (("initial", initial), ("checkpoint", final)):
        if rec["status"] in ("nonfinite","target_exception"):
            return "hard", f"{label} ELBO {rec['status']}"
    if not all(finite(rec.get(k)) for rec in (initial,final) for k in ("elbo","se")):
        return "unevaluable", "independent ELBO/SE unavailable"
    e0,s0,e,s = initial["elbo"],initial["se"],final["elbo"],final["se"]
    if e+s < e0-s0:
        return "hard","ELBO deterioration exceeds one-SE comparison"
    if e-s <= e0+s0:
        return "soft","no demonstrated ELBO improvement"
    return "improvement","ELBO improvement exceeds one-SE comparison"


def json_safe(x):
    """Preserve finite values; serialize nonfinite numerical state as explicit null."""
    if isinstance(x,np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x,np.generic):
        return json_safe(x.item())
    if isinstance(x,dict):
        return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):
        return None
    return x


def save(path,obj):
    prior.save(path,json_safe(obj))


class JournalBudget(AtlasBudget):
    """Write a reservation intent and terminal scope ledger for every batch.

    On process termination an unmatched intent is charged conservatively;
    exact physical native calls in that batch are then unknown. Never retry.
    """
    def __init__(self, limit, d, backend, quotas, journal):
        super().__init__(limit,d,backend,quotas)
        self.journal = journal

    def write(self, data):
        self.journal.write(json.dumps(data,separators=(",",":"))+"\n")
        self.journal.flush()

    def call(self,key,order,x,v):
        n = np.asarray(x).size//self.dimension
        counts = COUNTS[order]
        charge = n*sum(counts)
        reserve = charge <= self.allocations[key]-self.ledger[key]["used"]
        self.write(dict(event="begin",key=key,n=n,counts=counts,reserve=reserve))
        start=time.monotonic()
        try:
            return super().call(key,order,x,v)
        finally:
            self.write(dict(event="end",key=key,ledger=dict(self.ledger[key]),
                            native=dict(self.backend.native),seconds=time.monotonic()-start))


def recover_journal(path, c):
    """Recover exact completed charges and an upper reservation for an interrupted batch."""
    quotas = allocations(c)
    ledger = {k:dict.fromkeys(("attempts","completed","failed","denied","f","g","h","used"),0) for k in quotas}
    seconds = dict.fromkeys(quotas,0.)
    native = {}
    pending = None
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                event=json.loads(line)
            except json.JSONDecodeError:
                break  # interrupted write; preceding intent is preserved
            key=event["key"]
            if event["event"]=="begin":
                if pending is not None:
                    raise ValueError("unpaired earlier batch intent")
                pending=event
            else:
                assert pending is not None and pending["key"]==key
                ledger[key]=event["ledger"]
                seconds[key]+=event["seconds"]
                native=event["native"]
                pending=None
    if pending is not None:
        row=ledger[pending["key"]]
        row["attempts"]+=1
        if pending["reserve"]:
            for name,count in zip(("f","g","h"),pending["counts"]):
                row[name]+=pending["n"]*count
            row["used"]=sum(row[k] for k in ("f","g","h"))
            row["failed"]+=1
        else:
            row["denied"]+=1
    assert all(v["used"]<=quotas[k] for k,v in ledger.items())
    total={k:sum(r[k] for r in ledger.values()) for k in next(iter(ledger.values()))}
    assert total["used"] == total["f"]+total["g"]+total["h"] <= LIMIT
    return dict(B=LIMIT,remaining=LIMIT-total["used"],**total,ledger=ledger,allocations=quotas,
                charge_schedule=[1,2,4],native_calls=native,scope_seconds=seconds,
                interrupted_reservation=pending,accounting="conservative_interrupted_batch" if pending else "exact")


def worker(row, build, out, source, arm, lr, deadline):
    id,d=row["id"],row["d"]
    target=build/id
    lib=target/(Path(row["manifest"]["paths"]["model"]).stem+"_model.so")
    data=target/"data.json"
    assert sha(lib)==row["sha256_model_library"] and sha(data)==row["manifest"]["sha256"]["data_json"]
    model=bs.StanModel(lib,data,seed=1234)
    native=NativeStan(model)
    c=Config(1000,lr=lr)
    quotas=allocations(c)
    assert sum(quotas.values())==LIMIT
    trajs=[prior.Trajectory(d,i,c) for i in range(4)]
    initial=[]
    start=time.monotonic()
    with (out/"journal.jsonl").open("w",buffering=1) as journal:
        meter=JournalBudget(LIMIT,d,native,quotas,journal)
        for i,tr in enumerate(trajs):
            if time.monotonic()>=deadline:
                rec=dict(seed=initial_seed(i),n=0,elbo=None,se=None,status="unavailable",warnings=["wall limit"])
            else:
                rec=initial_elbo(meter.scope(f"initial/{i}"),tr.p,i,c)
            initial.append(rec)
            save(out/"initial.json",initial)
        for h in HORIZONS:
            for i,tr in enumerate(trajs):
                # Write exact persisted states at deterministic 25-update increments.
                # This does not consume any target calls or change the trajectory RNG.
                while len(tr.states)-1<h and tr.status=="ok":
                    tr.advance(meter.scope(f"{h}/{i}/train"),min(h,len(tr.states)-1+25),deadline)
                    save(out/f"seed{i}-progress.json",tr.checkpoint())
                save(out/f"{h}-seed{i}-trajectory.json",tr.checkpoint())
            p=prior.checkpoint_profile(trajs,h,c,meter,id,source,deadline)
            p["protocol_revision"]="task006/1"
            p["optimizer_arm"]=arm
            p["budget"]["native_calls"]=dict(native.native)
            p["budget"]["seconds"]=time.monotonic()-start
            p["budget"]["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            for i,r in enumerate(p["runs"]):
                r["costs"]["initial"]=p["budget"]["ledger"][f"initial/{i}"]["used"]
                rec=checkpoint_elbo(r,p["budget"]["ledger"][f"{h}/{i}/importance"]["failed"]>0)
                outcome,reason=classify(initial[i],rec,r["status"],r["steps"],h)
                r["initial_elbo"]=initial[i]
                r["checkpoint_elbo"]=rec
                r["objective_outcome"]=outcome
                r["objective_reason"]=reason
            assert p["budget"]["used"]<=LIMITS[h]
            save(out/f"{h}-profile.json",p)
            print(id,arm,h,"steps",[r["steps"] for r in p["runs"]],
                  "TEU",p["budget"]["used"],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--build",type=Path,required=True)
    ap.add_argument("--bridgestan",type=Path,required=True)
    ap.add_argument("--freeze",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--worker",nargs=2,metavar=("TARGET","ARM"))
    ap.add_argument("--deadline",type=float)
    a=ap.parse_args()
    fr=json.loads(a.freeze.read_text())
    pf=a.build/"preflight.json"
    assert sha(pf)==fr["preflight_sha256"] and git(Path.cwd())==fr["source_commit"]
    assert fr["main_limit"]==TOTAL_LIMIT and fr["wall_seconds_per_arm"]==WALL_SECONDS
    rows=json.loads(pf.read_text())["results"]
    assert [(r["id"],r["d"],r["expected_reference"]) for r in rows]==list(TARGETS)
    assert all(r["status"] in ("passed","failed") for r in rows)
    if a.worker:
        bs.set_bridgestan_path(a.bridgestan.resolve())
        id,arm=a.worker
        row=next(r for r in rows if r["id"]==id)
        worker(row,a.build,a.out,fr["source_commit"],arm,dict(ARMS)[arm],a.deadline)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    index=dict(status="running",freeze=fr,targets=[
        dict(id=r["id"],d=r["d"],arm=arm,lr=lr,status="pending",reference_status="available" if r["expected_reference"] else "reference_unavailable")
        for r in rows for arm,lr in ARMS])
    save(a.out/"index.json",index)
    for rec in index["targets"]:
        row=next(r for r in rows if r["id"]==rec["id"])
        c=Config(1000,lr=rec["lr"])
        folder=a.out/rec["id"]/rec["arm"]
        folder.mkdir(parents=True)
        started=time.monotonic()
        if row["status"]!="passed":
            rec.update(status="preflight_failed",reason=row.get("error"),stage=row.get("stage"))
        else:
            rec["status"]="running"
            save(a.out/"index.json",index)
            cmd=[sys.executable,"-m","research.task006.run",
                 "--build",str(a.build.resolve()),"--bridgestan",str(a.bridgestan.resolve()),
                 "--freeze",str(a.freeze.resolve()),"--out",str(folder.resolve()),
                 "--worker",rec["id"],rec["arm"],"--deadline",str(started+WALL_SECONDS)]
            try:
                with (folder/"worker.log").open("w") as log:
                    res=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=max(.001,started+WALL_SECONDS-time.monotonic()))
                rec.update(status="finished" if res.returncode==0 else "worker_failed",returncode=res.returncode)
                if res.returncode!=0:
                    rec["reason"]=f"worker exit {res.returncode}; see worker.log"
            except subprocess.TimeoutExpired:
                rec.update(status="wall_limit",reason="300-second arm process limit")
            except Exception as exc:
                rec.update(status="worker_failed",reason=f"{type(exc).__name__}: {exc}")
        rec["elapsed_seconds"]=time.monotonic()-started
        rec["checkpoints"]=[h for h in HORIZONS if (folder/f"{h}-profile.json").exists()]
        rec["budget"]=recover_journal(folder/"journal.jsonl",c)
        for h in rec["checkpoints"]:
            p=json.loads((folder/f"{h}-profile.json").read_text())
            assert p["budget"]["used"]<=rec["budget"]["used"]<=LIMIT
        save(a.out/"index.json",index)
        print(rec["id"],rec["arm"],rec["status"],rec["budget"]["used"],rec["checkpoints"],flush=True)
    index["status"]="finished"
    index["total_used"]=sum(r["budget"]["used"] for r in index["targets"])
    assert index["total_used"]<=TOTAL_LIMIT
    save(a.out/"index.json",index)


if __name__=="__main__":
    main()
