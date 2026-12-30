"""Build both pinned Radon targets and validate their change of variables, without fitting."""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
import bridgestan as bs
import numpy as np
from research.task005 import preflight as old
from research.task005.backend import AtlasBudget, NativeStan
from research.task006.preflight import load_manifest
from research.task007.design import TARGETS, PREFLIGHT_LIMIT

J = 85
MU = 87
LOG_SIGMA = 88


def to_centered(z):
    x = z.copy()
    x[:J] = z[MU] + np.exp(z[LOG_SIGMA])*z[:J]
    return x


def pullback_gradient(z, g):
    scale = np.exp(z[LOG_SIGMA])
    answer = g.copy()
    answer[:J] = scale*g[:J]
    answer[MU] += np.sum(g[:J])
    answer[LOG_SIGMA] += np.dot(scale*z[:J], g[:J]) + J
    return answer


def equality_checks(cp, ncp):
    # Both use the same propto=True log-density and unconstraining conventions.
    records = []
    for scale in (0., .1, -.2):
        z = np.linspace(-1., 1., 90, dtype=np.float64)*scale
        x = to_centered(z)
        fc,gc = cp.value_grad(x)
        fn,gn = ncp.value_grad(z)
        expected = pullback_gradient(z,gc)
        rel = float(np.linalg.norm(gn-expected)/max(1.,np.linalg.norm(gn),np.linalg.norm(expected)))
        records.append(dict(scale=scale, density_residual=float(fn-fc-J*z[LOG_SIGMA]), gradient_relative_error=rel))
    offset = records[0]["density_residual"]
    assert all(abs(r["density_residual"]-offset) <= 1e-6 and r["gradient_relative_error"] <= 1e-8 for r in records), records
    return dict(records=records, constant_offset=offset, status="passed")


def main():
    parser = argparse.ArgumentParser()
    for arg in ("pdb", "bridgestan", "work"):
        parser.add_argument("--"+arg,type=Path,required=True)
    a = parser.parse_args()
    root = a.pdb.resolve()/"posterior_database"
    bridge = a.bridgestan.resolve()
    work = a.work.resolve(); work.mkdir(parents=True,exist_ok=False)
    assert old.git(a.pdb) == old.RELEASE
    bs.set_bridgestan_path(bridge)
    report = dict(status="preflight_only", source_commit=old.git(Path.cwd()),
                  preflight_source_sha256=old.sha(Path(__file__)),
                  design_sha256=old.sha(Path(__file__).with_name("design.py")),
                  posteriorDB_commit=old.RELEASE, python=platform.python_version(),
                  numpy=np.__version__, bridgestan=bs.__version__, build_flags=old.FLAGS,
                  stanc_sha256=old.sha(bridge/"bin/stanc"),
                  compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                  overall_limit=PREFLIGHT_LIMIT,
                  results=[dict(id=t,d=d,expected_reference=ref,status="pending") for t,d,ref in TARGETS])
    old.save(work/"preflight.json",report)
    models=[]
    for row in report["results"]:
        print("PREFLIGHT",row["id"],flush=True)
        start=time.monotonic(); meter=native=None
        try:
            row["stage"]="manifest"
            m=load_manifest(root,row["id"],row["d"],False); row["manifest"]=m
            stan,data=old.setup(root,work,m)
            lib=stan.with_name(stan.stem+"_model.so")
            row["stage"]="compile"
            tic=time.monotonic()
            with (stan.parent/"compile.log").open("w") as log:
                subprocess.run(["make","-C",str(bridge),*old.FLAGS,str(lib)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            row["compile_seconds"]=time.monotonic()-tic
            row["sha256_model_library"]=old.sha(lib)
            row["stage"]="model"
            model=bs.StanModel(lib,data,seed=1234)
            names=old.check_model(model,row["d"]); row["constrained_names"]=names
            expected=[f"{'alpha_raw' if 'noncentered' in row['id'] else 'alpha'}.{j}" for j in range(1,J+1)]+["beta.1","beta.2","mu_alpha","sigma_alpha","sigma_y"]
            assert names==expected, names
            native=NativeStan(model)
            meter=AtlasBudget(1024,row["d"],native,{"checks":1024})
            row["stage"]="derivatives"
            row["checks"],row["seconds_per_point"]=old.derivative_checks(meter.scope("checks"),model,row["d"])
            row["status"]="passed"; row.pop("stage")
            models.append(model)
        except Exception as e:
            row.update(status="failed",error=f"{type(e).__name__}: {e}")
        finally:
            row["budget"]=None if meter is None else meter.report()
            row["native_calls"]=dict(native.native) if native else {}
            row["elapsed_seconds"]=time.monotonic()-start
            old.save(work/"preflight.json",report)
            print(row["status"],row.get("error",""),row["elapsed_seconds"],flush=True)
    report["equivalence"]={"status":"not_attempted"}
    if all(r["status"]=="passed" for r in report["results"]):
        pair_meters=[AtlasBudget(32,90,NativeStan(m),{"pair":32}) for m in models]
        try:
            assert report["results"][0]["manifest"]["sha256"]["data_json"]==report["results"][1]["manifest"]["sha256"]["data_json"]
            report["equivalence"]=equality_checks(*(m.scope("pair") for m in pair_meters))
        except Exception as e:
            report["equivalence"]={"status":"failed","error":f"{type(e).__name__}: {e}"}
        report["equivalence"]["budgets"]=[m.report() for m in pair_meters]
    report["total_used"]=sum((r["budget"] or {}).get("used",0) for r in report["results"])+sum(b["used"] for b in report["equivalence"].get("budgets",[]))
    report["status"]="passed" if report["equivalence"]["status"]=="passed" else "failed"
    assert report["total_used"]<=PREFLIGHT_LIMIT
    old.save(work/"preflight.json",report)
    print("PAIR",report["status"],report["equivalence"],flush=True)


if __name__=="__main__":
    main()
