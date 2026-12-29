"""Audit archived charges and estimates, then produce tables without target calls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from .study import profiles, BATCHES, SIZE, COST, write_json


def audit(root):
    index = json.loads((root / "index.json").read_text())
    assert index["batches"] == BATCHES and index["size"] == SIZE
    assert len(index["profiles"]) == 47
    rows = []
    original = used = 0
    for entry, (meta, runs, labels) in zip(index["profiles"], profiles(), strict=True):
        raw = (root / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        profile = json.loads(raw)
        assert all(profile[k] == v for k, v in meta.items())
        original += meta["archive_cost"]
        d = meta["d"]
        for fit, run, label in zip(profile["runs"], runs, labels, strict=True):
            i = run["id"]
            assert fit["seed"] == [4, meta["task"], meta["index"], i]
            assert fit["run"] == i and fit["steps"] == run["steps"]
            assert fit["fit_status"] == run["status"] and fit["evaluation"] == label
            if "failure" in fit:
                raise ValueError((entry["file"], i, fit["failure"]))
            budget = fit["budget"]
            for log in (budget, budget["ledger"]["fisher"]):
                assert log["f"] == log["g"] == SIZE * BATCHES
                assert (
                    log["used"] == COST
                    and log["attempts"] == log["completed"] == BATCHES
                )
                assert log["h"] == log["denied"] == log["failed"] == 0
            assert budget["B"] == COST and budget["remaining"] == 0
            used += budget["used"]
            est = fit["estimate"]
            batches = {k: np.asarray(v) for k, v in est["batches"].items()}
            for k, v in batches.items():
                assert v.shape == (BATCHES,) and np.isfinite(v).all()
                assert_allclose(est["mean"][k], v.mean())
                assert_allclose(est["se"][k], v.std(ddof=1) / np.sqrt(BATCHES))
            assert_allclose(batches["T"], batches["A"] + batches["B"])
            assert_allclose(batches["R"], batches["F_std"] - batches["T"])
            assert_allclose(batches["delta_T"], batches["T"] - batches["vdp_T"])
            row = {k: meta[k] for k in ("cell", "target", "arm", "d")}
            row.update(
                {
                    k: fit[k]
                    for k in (
                        "run",
                        "steps",
                        "fit_status",
                        "clamped",
                        "grad",
                        "noise",
                        "dependence",
                        "geometry",
                    )
                }
            )
            row.update(label, vdp_off_d=fit["vdp_off"] / d, kl_d=label["kl"] / d)
            for k in batches:
                row[k + "_d"] = est["mean"][k] / d
                row[k + "_se_d"] = est["se"][k] / d
            for k in ("a", "b"):
                for stat in ("mean", "se"):
                    vector = np.asarray(est[stat][k])
                    assert vector.shape == (d,) and np.isfinite(vector).all()
            if "exact" in fit:
                exact = fit["exact"]
                assert_allclose(exact["F_std"], exact["T"] + exact["R"])
                for k in ("T", "R", "F_std", "optimum_R"):
                    row["exact_" + k + "_d"] = exact[k] / d
                for k in ("gap", "floor"):
                    row[k + "_d"] = label[k] / d
                for k in ("T", "vdp_T"):
                    row[k + "_mae256_d"] = np.abs(batches[k] - exact["T"]).mean() / d
                for k in ("a", "b"):
                    row[k + "_rmse"] = np.sqrt(
                        np.mean((np.array(est["mean"][k]) - exact[k]) ** 2)
                    )
            rows.append(row)
    assert len(rows) == 188 and used == 1540096
    return pd.DataFrame(rows), dict(
        fits=len(rows),
        original_teu=original,
        fisher_teu=used,
        combined_teu=original + used,
        f=used // 2,
        g=used // 2,
        h=0,
        failed=0,
        denied=0,
    )


def plot(standard, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, target in zip(axes, ["independent", "correlated", "ill_conditioned"]):
        group = standard[(standard.d == 100) & (standard.target == target)]
        for col, label, color, marker in [
            ("F_std_d", "Total Fisher", "#b14e23", "o"),
            ("T_d", "Gradient energy", "#116580", "+"),
        ]:
            ax.scatter(
                group.gap_d,
                group[col],
                s=48,
                facecolors="none" if marker == "o" else color,
                color=color,
                marker=marker,
                label=label,
                linewidth=1.6,
            )
        ax.set_title(target.replace("_", "-").capitalize(), loc="left")
        if target == "ill_conditioned":
            ax.set_xscale("log")
        ax.set_yscale("log" if target != "independent" else "linear")
        if target != "ill_conditioned":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4f}"))
            ax.locator_params(axis="x", nbins=4)
        ax.set_xlabel("Reverse KL gap per dimension")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Estimated energy per dimension")
    axes[1].legend(loc="center", frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def analyze(root, output):
    df, costs = audit(root)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", costs)
    df.to_csv(output / "per_fit.csv", index=False)
    standard = df[(df.arm == "standard") & df.gap.notna()]
    plot(standard, output / "gaussian.png")
    ranks = []
    for (target, d), group in standard.groupby(["target", "d"]):
        assert len(group) == 16
        columns = ["grad", "F_std_d", "T_d", "exact_T_d", "R_d", "gap_d"]
        ranks.append(
            dict(
                target=target,
                d=d,
                **group[columns]
                .corr(method="spearman")["gap_d"]
                .drop("gap_d")
                .to_dict(),
            )
        )
    pd.DataFrame(ranks).to_csv(output / "gap_ranks.csv", index=False)
    df.groupby(["target", "d", "arm", "steps"])[
        [
            "kl",
            "gap_d",
            "floor_d",
            "grad",
            "noise",
            "F_std_d",
            "T_d",
            "R_d",
            "exact_R_d",
            "exact_optimum_R_d",
            "vdp_off_d",
        ]
    ].median().to_csv(output / "medians.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.results, args.output)
