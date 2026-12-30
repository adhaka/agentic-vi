"""Task 007 approved design: paired Radon PDP runner; no oracle or reference access."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import bridgestan as bs
import numpy as np
from agentic_vi.vdp.probe import Config, streams
from research.task005 import run as historical
from research.task005.backend import NativeStan
from research.task005.preflight import sha, git
from research.task006 import run as paired
from research.task007.design import (ARMS, ARM_LIMIT, HORIZONS, PREFLIGHT_LIMIT,
                                     ROOTS, TARGETS, TOTAL_LIMIT, WALL_SECONDS,
                                     allocations, cumulative)

# These are explicitly frozen in the run manifest. Both models are single-threaded;
# arms may run concurrently, so wall time is descriptive, not a timing benchmark.
CADENCE = 25
WORKERS = 4
PROTOCOL_MERGE = "5ece3c474359b4751beaf356dad7bba4f721a1fd"
SOURCE_PATHS = ("research/task007/PROTOCOL.md", "research/task007/design.py",
                "research/task007/preflight.py", "research/task007/run.py",
                "research/task007/analyze.py", "research/task005/run.py",
                "research/task005/backend.py", "research/task006/run.py",
                "agentic_vi/vdp/probe.py", "agentic_vi/vdp/diagnostics.py",
                "agentic_vi/vdp/schema.py", "agentic_vi/vdp/budget.py")
save = paired.save


def config(lr):
    return Config(HORIZONS[-1], lr=lr)


def scientific_mean(p, noncentered):
    """Exact marginal expectations for shared scientific coordinates under diagonal q.
    These are descriptive only; no target or posterior reference calls.
    """
    m = np.asarray(p[0], dtype=np.float64).copy()
    v = np.exp(2*np.clip(p[1], -12, 8))
    with np.errstate(over="ignore", invalid="ignore"):
        sigma_alpha = np.exp(m[88] + v[88]/2)
        sigma_y = np.exp(m[89] + v[89]/2)
        if noncentered:
            m[:85] = m[87] + sigma_alpha*m[:85]
        m[88], m[89] = sigma_alpha, sigma_y
    return m


def expected_configuration():
    return dict(targets=[list(t) for t in TARGETS], arms=[dict(id=a,config=asdict(config(lr))) for a,lr in ARMS],
                horizons=list(HORIZONS), roots=list(ROOTS), cadence=CADENCE, workers=WORKERS,
                main_limit=TOTAL_LIMIT, wall_seconds_per_arm=WALL_SECONDS,
                arm_limit=ARM_LIMIT, checkpoint_limits={str(h):cumulative(config(ARMS[0][1]),h) for h in HORIZONS},
                allocation=allocations(config(ARMS[0][1])),
                seeds={str(i):dict(initial_elbo=paired.initial_seed(i),
                                   checkpoints={str(h):streams(i,h)[0] for h in HORIZONS}) for i in ROOTS})


def verify_preflight(build):
    path=build/"preflight.json"
    archived=Path("research/task007/evidence/preflight.json")
    assert sha(path)==sha(archived), "local preflight differs from reviewed evidence"
    p=json.loads(path.read_text())
    assert p["status"]=="passed" and p["equivalence"]["status"]=="passed"
    assert p["total_used"]<=PREFLIGHT_LIMIT
    assert [(r["id"],r["d"],r["expected_reference"]) for r in p["results"]]==list(TARGETS)
    assert all(r["status"]=="passed" for r in p["results"])
    assert p["preflight_source_sha256"]==sha(Path("research/task007/preflight.py"))
    assert p["design_sha256"]==sha(Path("research/task007/design.py"))
    for r in p["results"]:
        folder=build/r["id"]
        stan=folder/Path(r["manifest"]["paths"]["model"]).name
        assert sha(stan)==r["manifest"]["sha256"]["model"]
        assert sha(folder/"data.json")==r["manifest"]["sha256"]["data_json"]
        assert sha(stan.with_name(stan.stem+"_model.so"))==r["sha256_model_library"]
    return p


def check_freeze(freeze, build):
    assert freeze["approved_protocol_merge"]==PROTOCOL_MERGE
    assert freeze["configuration"]==expected_configuration()
    assert freeze["source_commit"]==git(Path.cwd())
    assert freeze["source_hashes"]=={p:sha(Path(p)) for p in SOURCE_PATHS}
    assert sha(build/"preflight.json")==freeze["preflight_sha256"]
    return verify_preflight(build)


def make_freeze(build, freeze_path, public_commit):
    p=verify_preflight(build)
    assert subprocess.check_output(["git","status","--porcelain"],text=True).strip()=="", "dirty source checkout"
    assert not freeze_path.exists()
    save(freeze_path,dict(approved_protocol_merge=PROTOCOL_MERGE,
                         source_commit=git(Path.cwd()), public_equivalent_commit=public_commit,
                         source_tree=subprocess.check_output(["git","rev-parse","HEAD^{tree}"],text=True).strip(),
                         source_hashes={p:sha(Path(p)) for p in SOURCE_PATHS},
                         preflight_sha256=sha(build/"preflight.json"),preflight_used=p["total_used"],
                         posteriorDB_commit=p["posteriorDB_commit"],configuration=expected_configuration(),
                         environment=dict(python=platform.python_version(), numpy=np.__version__, bridgestan=bs.__version__,
                                          platform=platform.platform(), omp=os.environ.get("OMP_NUM_THREADS"),mkl=os.environ.get("MKL_NUM_THREADS"),
                                          openblas=os.environ.get("OPENBLAS_NUM_THREADS"),
                                          packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines())))
    print("Frozen",freeze_path,sha(freeze_path),flush=True)


def persist_chunk(folder, tr, before):
    """Atomic incremental raw arrays. Retain all updates, moments and RNG state, no retry."""
    end=len(tr.states)-1
    dest=folder/f"updates-{before:05d}-{end:05d}.npz"
    assert not dest.exists()
    tmp=dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, postupdate_state=np.asarray(tr.states[before+1:end+1]).reshape(-1,*tr.p.shape),
                 preupdate_gradient=np.asarray(tr.gradients[before:end]).reshape(-1,*tr.p.shape),
                 preupdate_objective=np.asarray(tr.objectives[before:end]),
                 first=tr.first,second=tr.second,
                 rng_state=np.array(json.dumps(tr.rng.bit_generator.state)),
                 status=np.array(tr.status), reason=np.array(tr.reason or ""),
                 prior_steps=np.array(before),steps=np.array(end))
        file.flush()
    tmp.replace(dest)
    save(folder/"progress.json",dict(steps=end,status=tr.status,reason=tr.reason,
                                     last_chunk=dest.name))


def profile_at(trajs, h, c, meter, target, source, deadline):
    # The historical estimator only consults its global HORIZONS to sum the prior
    # per-root scope costs. Extend that schedule in this isolated worker, retaining
    # the exact estimator implementation and leaving archived modules unchanged.
    with patch.object(historical,"HORIZONS",HORIZONS):
        result=historical.checkpoint_profile(trajs,h,c,meter,target,source,deadline)
    return result


def recover(path,c):
    # Reuse the interruption-reservation accounting verbatim with the new quotas.
    with patch.object(paired,"allocations",allocations), patch.object(paired,"LIMIT",ARM_LIMIT):
        return paired.recover_journal(path,c)


def worker(row, build, folder, fr, arm, deadline):
    target=row["id"]; d=row["d"]; noncentered="noncentered" in target
    c=config(dict(ARMS)[arm])
    model_path=build/target/(Path(row["manifest"]["paths"]["model"]).stem+"_model.so")
    data=build/target/"data.json"
    assert sha(model_path)==row["sha256_model_library"] and sha(data)==row["manifest"]["sha256"]["data_json"]
    native=NativeStan(bs.StanModel(model_path,data,seed=1234))
    trajs=[historical.Trajectory(d,i,c) for i in ROOTS]
    qs=allocations(c); assert sum(qs.values())==ARM_LIMIT
    raw=[]
    for i,tr in enumerate(trajs):
        rd=folder/f"root{i}"; rd.mkdir(); raw.append(rd)
        save(rd/"start.json",dict(start=historical.endpoint(tr.p),scientific_mean=scientific_mean(tr.p,noncentered),
                                  rng_state=tr.rng.bit_generator.state,first=tr.first,second=tr.second))
    start=time.monotonic(); initial=[]
    with (folder/"journal.jsonl").open("w",buffering=1) as journal:
        meter=paired.JournalBudget(ARM_LIMIT,d,native,qs,journal)
        for i,tr in enumerate(trajs):
            if time.monotonic()>=deadline:
                rec=dict(seed=paired.initial_seed(i),n=0,elbo=None,se=None,status="unavailable",warnings=["wall limit"])
            else:
                rec=paired.initial_elbo(meter.scope(f"initial/{i}"),tr.p,i,c)
            initial.append(rec); save(folder/"initial.json",initial)
        for h in HORIZONS:
            for i,tr in enumerate(trajs):
                while len(tr.states)-1<h and tr.status=="ok":
                    before=len(tr.states)-1
                    tr.advance(meter.scope(f"{h}/{i}/train"),min(h,before+CADENCE),deadline)
                    persist_chunk(raw[i],tr,before)
                if time.monotonic()>=deadline:
                    break
            if time.monotonic()>=deadline:
                break
            p=profile_at(trajs,h,c,meter,target,fr["source_commit"],deadline)
            p.update(protocol_revision="task007/1",profile_name="PDP",optimizer_arm=arm)
            p["budget"].update(native_calls=dict(native.native),seconds=time.monotonic()-start,
                                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            for i,r in enumerate(p["runs"]):
                r["costs"]["initial"]=p["budget"]["ledger"][f"initial/{i}"]["used"]
                rec=paired.checkpoint_elbo(r,p["budget"]["ledger"][f"{h}/{i}/importance"]["failed"]>0)
                outcome,reason=paired.classify(initial[i],rec,r["status"],r["steps"],h)
                r.update(initial_elbo=initial[i],checkpoint_elbo=rec,objective_outcome=outcome,objective_reason=reason,
                         scientific_mean=scientific_mean(trajs[i].p,noncentered))
            assert p["budget"]["used"]<=cumulative(c,h)
            save(folder/f"{h}-profile.json",p)
            print(target,arm,h,"steps",[r["steps"] for r in p["runs"]],"TEU",p["budget"]["used"],flush=True)


def run_arm(rec, build, bridge, freeze_path, out):
    folder=out/rec["id"]/rec["arm"]
    start=time.monotonic()
    cmd=[sys.executable,"-m","research.task007.run","--build",str(build),"--bridge",str(bridge),
         "--freeze",str(freeze_path),"--out",str(folder),"--worker",rec["id"],rec["arm"],
         "--deadline",str(start+WALL_SECONDS)]
    try:
        with (folder/"worker.log").open("w") as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=max(.001,start+WALL_SECONDS-time.monotonic()))
        rec.update(status="finished" if result.returncode==0 else "worker_failed",returncode=result.returncode)
        if result.returncode!=0: rec["reason"]=f"worker exit {result.returncode}; see worker.log"
    except subprocess.TimeoutExpired:
        rec.update(status="wall_limit",reason="1800-second arm process limit")
    except Exception as e:
        rec.update(status="worker_failed",reason=f"{type(e).__name__}: {e}")
    rec["elapsed_seconds"]=time.monotonic()-start
    rec["checkpoints"]=[h for h in HORIZONS if (folder/f"{h}-profile.json").exists()]
    if rec["status"]=="finished" and len(rec["checkpoints"])<len(HORIZONS):
        rec.update(status="wall_limit",reason="worker reached arm deadline before all checkpoints")
    rec["budget"]=recover(folder/"journal.jsonl",config(rec["lr"]))
    assert all(json.loads((folder/f"{h}-profile.json").read_text())["budget"]["used"]<=rec["budget"]["used"] for h in rec["checkpoints"])
    save(folder/"terminal.json",rec)
    print(rec["id"],rec["arm"],rec["status"],rec["budget"]["used"],rec["checkpoints"],flush=True)
    return rec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",type=Path,required=True)
    parser.add_argument("--bridge",type=Path,required=True)
    parser.add_argument("--freeze",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--prepare-freeze",action="store_true")
    parser.add_argument("--public-commit",default=None)
    parser.add_argument("--worker",nargs=2)
    parser.add_argument("--deadline",type=float)
    a=parser.parse_args()
    build,bridge,freeze_path=(x.resolve() for x in (a.build,a.bridge,a.freeze))
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        assert os.environ.get(k)=="1", f"set {k}=1"
    if a.prepare_freeze:
        make_freeze(build,freeze_path,a.public_commit)
        return
    fr=json.loads(freeze_path.read_text()); pf=check_freeze(fr,build)
    assert a.out is not None
    if a.worker:
        bs.set_bridgestan_path(bridge)
        target,arm=a.worker
        worker(next(r for r in pf["results"] if r["id"]==target),build,a.out.resolve(),fr,arm,a.deadline)
        return
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    index=dict(status="running",freeze=fr,targets=[
        dict(id=t,d=d,arm=arm,lr=lr,status="pending",reference_status="reference_unavailable")
        for t,d,_ in TARGETS for arm,lr in ARMS])
    for rec in index["targets"]: (out/rec["id"]/rec["arm"]).mkdir(parents=True)
    save(out/"index.json",index)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures={pool.submit(run_arm,rec.copy(),build,bridge,freeze_path,out):i for i,rec in enumerate(index["targets"])}
        for f in as_completed(futures):
            i=futures[f]; index["targets"][i]=f.result(); save(out/"index.json",index)
    index["status"]="finished"; index["total_used"]=sum(r["budget"]["used"] for r in index["targets"])
    assert index["total_used"]<=TOTAL_LIMIT
    save(out/"index.json",index)


if __name__=="__main__":
    main()
