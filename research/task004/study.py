"""Collect score diagnostics on frozen Task 002 and 003 endpoints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import torch

from agentic_vi.vdp.budget import Budget, autodiff_backend
from research.task002.benchmark import load_instance, target_backend
from research.task003.target import density
from .fisher import diagnose
from .oracle import gaussian

ROOT = Path(__file__).resolve().parents[2]
BATCHES, SIZE = 16, 256
COST = 2 * BATCHES * SIZE


def write_json(path, data):
    path.write_text(
        json.dumps(data, allow_nan=False, default=lambda a: a.tolist()) + "\n"
    )


def profiles():
    schools = ROOT / "research/task003"
    with (schools / "evaluation/per_fit.csv").open() as f:
        kl = {
            (r["form"], int(r["steps"]), int(r["run"])): float(r["kl"])
            for r in csv.DictReader(f)
        }
    for task in (2, 3):
        folder = ROOT / f"research/task00{task}/results"
        cells = json.loads((folder / "index.json").read_text())["cells"]
        for index, cell in enumerate(cells):
            if task == 2:
                name = cell["name"]
                path = folder / name / "profile.json"
                ev = json.loads((path.parent / "evaluator.json").read_text())
                target, arm = ev["kind"], cell["arm"]
                labels = [
                    dict(kl=e["reverse_kl"], gap=e["gap"], floor=e["floor"])
                    for e in ev["runs"]
                ]
            else:
                name = cell["profile"]
                path = folder / (name + ".json")
                target, arm = cell["form"], "standard"
                labels = [dict(kl=kl[target, cell["steps"], i]) for i in range(4)]
            raw = path.read_bytes()
            p = json.loads(raw)
            if [r["id"] for r in p["runs"]] != list(range(4)) or len(labels) != 4:
                raise ValueError(f"unexpected run IDs in {path}")
            meta = dict(
                task=task,
                index=index,
                cell=name,
                target=target,
                arm=arm,
                d=p["dimension"],
                archive_commit=p["source_commit"],
                profile_sha256=hashlib.sha256(raw).hexdigest(),
                archive_cost=p["budget"]["used"],
            )
            yield meta, p["runs"], labels


def collect(meta, runs, labels):
    d = meta["d"]
    if meta["task"] == 2:
        mean, cov = load_instance(meta["target"], d)
        backend = target_backend(mean, cov)
    else:
        backend = autodiff_backend(density(meta["target"]))
    for run, label in zip(runs, labels, strict=True):
        i = run["id"]
        seed = [4, meta["task"], meta["index"], i]
        meter = Budget(COST, d, backend, {"fisher": COST})
        end = run["end"]
        g = run["gradient"]
        c = run["curvature"]["value"]
        record = dict(
            run=i,
            steps=run["steps"],
            fit_status=run["status"],
            clamped=any(end["clamp_flags"]),
            seed=seed,
            evaluation=label,
            grad=g["value"]["rms"],
            noise=g["uncertainty"]["noise_rms"],
            dependence=c["dependence"],
            geometry=c["geometry"],
            vdp_off=np.mean(c["off_energy"]),
        )
        start = time.perf_counter()
        try:
            mu = np.asarray(end["mu"])
            sigma = np.exp(end["effective_lambda"])
            record["estimate"] = diagnose(
                mu,
                sigma,
                meter.scope("fisher"),
                np.random.default_rng(seed),
                batches=BATCHES,
                size=SIZE,
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            record["failure"] = repr(exc)
        record["seconds"] = time.perf_counter() - start
        record["budget"] = meter.report()
        if meta["task"] == 2 and "failure" not in record:
            record["exact"] = gaussian(mu, sigma, mean, cov)
        yield record


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    index = dict(
        source=source.strip(),
        protocol="task004/1",
        batches=BATCHES,
        size=SIZE,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        platform=platform.platform(),
        device="cpu",
        dtype="float64",
        threads=1,
        profiles=[],
    )
    for meta, runs, labels in profiles():
        results = list(collect(meta, runs, labels))
        path = output / (meta["cell"] + ".json")
        write_json(path, dict(**meta, runs=results))
        index["profiles"].append(
            dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    index.update(
        seconds=time.perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write_json(output / "index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
