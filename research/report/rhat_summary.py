"""Run from the repo root with python -m research.report.rhat_summary."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from agentic_vi.vdp.diagnostics import rhat, within_run_rhat

ROOT = Path(__file__).resolve().parent


def read_chunk(root, item):
    raw = gzip.decompress((root / item["path"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != item["sha256_npy"]:
        raise ValueError(item["path"])
    return np.load(io.BytesIO(raw), allow_pickle=False)


def summary(metric):
    if metric["status"] != "ok":
        raise ValueError(metric["status"])
    return metric["value"]["maximum"]["quantiles"][[1, 3, 4]]


def rows(label, root, filename):
    p = json.loads((root / filename).read_text())
    d = p["dimension"]
    windows = []
    for run in p["runs"]:
        chunks = run["trajectory"]["chunks"]
        raw = np.concatenate([read_chunk(root, c) for c in chunks])
        assert len(raw) == run["steps"] and run["status"] == "ok"
        window = raw[-(len(raw) // 2):, :2*d].copy()
        window[:, d:] = window[:, d:].clip(-12, 8)
        windows.append(window)
        yield label, len(raw), run["id"], *summary(within_run_rhat(window))
    pooled = rhat(np.stack(windows))
    saved = p["profile"]["optimization"]["rhat"]["value"]["maximum"]
    np.testing.assert_allclose(pooled["value"]["maximum"]["values"], saved["values"],
                               rtol=1e-10, atol=1e-12)
    yield label, len(raw), "across", *summary(pooled)


def main():
    data = []
    for i, label in zip((2, 5, 8), ("Independent", "Correlated", "Ill-conditioned")):
        data.extend(rows(label, ROOT.parent / "task002/results",
                         f"standard-instance-{i:02}-3000/profile.json"))
    for n in (250, 500, 1000, 3000):
        for label, form in (("CP", "centered"), ("NCP", "noncentered")):
            data.extend(rows(label, ROOT.parent / "task003/results", f"{form}-{n}.json"))
    with (ROOT / "evidence/rhat.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case", "updates", "run_or_across", "median", "p95", "max"])
        writer.writerows(data)


if __name__ == "__main__":
    main()
