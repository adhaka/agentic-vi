"""Task 006 engineering gate: identical derivative checks, optional references."""
import argparse
import hashlib
import json
import platform
import resource
import subprocess
import time
from pathlib import Path
import bridgestan as bs
import numpy as np
from research.task005 import preflight as prior
from research.task005.backend import AtlasBudget, NativeStan

TARGETS = (
    ("wells_data-wells_dist", 2, False),
    ("radon_mn-radon_pooled", 3, False),
    ("seeds_data-seeds_stanified_model", 26, False),
    ("nes1996-nes", 10, True),
    ("kilpisjarvi_mod-kilpisjarvi", 3, True),
)
RELEASE = prior.RELEASE
FLAGS = prior.FLAGS


def load_manifest(root, target, d, has_reference):
    meta = root / "posteriors" / f"{target}.json"
    p = json.loads(meta.read_text())
    if bool(p.get("reference_posterior_name")) != has_reference:
        raise ValueError("reference availability differs from approved target manifest")
    if has_reference:
        m = prior.load_manifest(root, target, d)
        m["reference_status"] = "available"
    else:
        paths = {
            "posterior_metadata": meta,
            "model": root / "models/stan" / f'{p["model_name"]}.stan',
            "data_archive": root / "data/data" / f'{p["data_name"]}.json.zip',
        }
        m = dict(id=target, d=d, paths={k: str(v.relative_to(root)) for k,v in paths.items()},
                 sha256={k: prior.sha(v) for k,v in paths.items()},
                 reference_status="reference_unavailable")
    m["posterior_metadata"] = p
    data_info = root / "data/info" / f'{p["data_name"]}.info.json'
    if data_info.exists():
        m["data_metadata"] = json.loads(data_info.read_text())
        m["sha256"]["data_metadata"] = prior.sha(data_info)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", type=Path, required=True)
    ap.add_argument("--bridgestan", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    root = a.pdb.resolve() / "posterior_database"
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    bridge = a.bridgestan.resolve()
    assert prior.git(a.pdb) == RELEASE
    bs.set_bridgestan_path(bridge)
    report = dict(status="preflight_only", posteriorDB_commit=RELEASE,
                  python=platform.python_version(), numpy=np.__version__, bridgestan=bs.__version__,
                  preflight_source_sha256=prior.sha(Path(__file__)),
                  stanc_sha256=prior.sha(bridge/"bin/stanc"), build_flags=FLAGS,
                  compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                  target_limit=1024, overall_limit=5120,
                  results=[dict(id=t,d=d,expected_reference=ref,status="pending") for t,d,ref in TARGETS])
    prior.save(work/"preflight.json", report)
    for row in report["results"]:
        print("PREFLIGHT", row["id"], flush=True)
        start = time.monotonic()
        meter = native = None
        try:
            row["stage"] = "manifest"
            m = load_manifest(root, row["id"], row["d"], row["expected_reference"])
            row["manifest"] = m
            stan, data = prior.setup(root, work, m)
            lib = stan.with_name(stan.stem+"_model.so")
            row["stage"] = "compile"
            tic = time.monotonic()
            with (stan.parent/"compile.log").open("w") as log:
                subprocess.run(["make","-C",str(bridge),*FLAGS,str(lib)],
                               stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            row["compile_seconds"] = time.monotonic()-tic
            row["sha256_model_library"] = prior.sha(lib)
            row["stage"] = "model"
            model = bs.StanModel(lib,data,seed=1234)
            row["observed_d"] = model.param_unc_num()
            names = prior.check_model(model,row["d"])
            row["constrained_names"] = names
            if row["expected_reference"]:
                import re
                norm = lambda x: re.sub(r"[\[\],]+",".",x).rstrip(".")
                if set(map(norm,names)) != set(map(norm,m["reference_names"])):
                    raise ValueError("scientific parameter names differ from reference metadata")
            row["stage"] = "derivatives"
            native = NativeStan(model)
            meter = AtlasBudget(1024,row["d"],native,{"checks":1024})
            row["checks"], row["seconds_per_point"] = prior.derivative_checks(meter.scope("checks"),model,row["d"])
            t = row["seconds_per_point"]
            row["projected_main_target_seconds"] = 258048*t["value_grad"]+12288*t["value"]+1024*t["value_grad_hvp"]
            row["status"] = "passed"
            row.pop("stage",None)
        except Exception as e:
            row["status"] = "failed"
            row["error"] = f"{type(e).__name__}: {e}"
            print(row["error"],flush=True)
        finally:
            row["budget"] = None if meter is None else meter.report()
            row["native_calls"] = dict(native.native) if native else {}
            row["elapsed_seconds"] = time.monotonic()-start
            row["peak_child_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            prior.save(work/"preflight.json",report)
            print(row["id"],row["status"],row["elapsed_seconds"],flush=True)
    report["total_used"] = sum((r["budget"] or {}).get("used",0) for r in report["results"])
    report["status"] = "finished"
    prior.save(work/"preflight.json",report)


if __name__ == "__main__":
    main()
