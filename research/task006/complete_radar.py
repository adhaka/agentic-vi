"""Presentation-only complete-case radar, with all excluded rows retained in source CSV."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AXES = ("R-hat", "Dependence", "Pareto k", "Geometry", "Pair KL/d")
KEYS = ("rhat_max", "dependence_median", "pareto_k_median",
        "geometry_median", "max_pair_kl_per_d")
COLORS = {250: "#277da1", 1000: "#c45c31"}
NAMES = {"kilpisjarvi_mod-kilpisjarvi": "Kilpisjärvi temperature",
         "earnings-logearn_interaction": "Earnings interaction",
         "mesquite-logmesquite": "Mesquite biomass",
         "nes2000-nes": "NES 2000",
         "nes1996-nes": "NES 1996",
         "wells_data-wells_dist": "Bangladesh wells",
         "radon_mn-radon_pooled": "Minnesota radon",
         "seeds_data-seeds_stanified_model": "Seed germination"}


def eligible(row):
    if row["status"] != "complete" or int(row["complete_fits"]) != 4:
        return False
    try:
        return all(math.isfinite(float(row[k])) for k in KEYS)
    except (ValueError, TypeError, KeyError):
        return False


def transform(row):
    out = []
    for i, key in enumerate(KEYS):
        u = max(0.0, float(row[key]) - (1 if i == 0 else 0))
        out.append(u / (1 + u))
    return out


def render(source, dest, title="MFVI · Complete VDP profiles only"):
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    valid = [r for r in rows if eligible(r)]
    by_target = defaultdict(list)
    for r in valid:
        by_target[r["id"]].append(r)
    if not valid:
        print(f"No eligible profiles (0/{len(rows)}); no plot written.")
        return
    n = len(by_target)
    cols = min(n, 2)
    fig, axs = plt.subplots(math.ceil(n / cols), cols,
                            figsize=(5.4 * cols, 4.5 * math.ceil(n / cols) + 2),
                            subplot_kw={"projection": "polar"}, squeeze=False)
    angles = np.linspace(0, 2 * np.pi, len(KEYS), endpoint=False)
    closed = np.r_[angles, angles[0]]
    for ax, (target, checkpoints) in zip(axs.flat, by_target.items()):
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles, AXES, fontsize=11)
        ax.tick_params(pad=13)
        ax.set_ylim(0, 1)
        ax.set_yticks([.25, .5, .75, 1], ["", "", "", ""])
        ax.set_title(NAMES.get(target, target.replace("-", " / ", 1)),
                     fontsize=13, pad=19)
        for row in checkpoints:
            h = int(row["horizon"])
            y = transform(row)
            ax.plot(closed, [*y, y[0]], color=COLORS[h], lw=2,
                    marker="o", ms=5)
            ax.fill(closed, [*y, y[0]], color=COLORS[h], alpha=.07)
    for ax in list(axs.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(title, y=.98, fontsize=18,
                 fontweight="semibold")
    fig.text(.5, .90 if n <= cols else .935, f"{len(valid)} of {len(rows)} planned checkpoints eligible; "
             "all other rows remain in the full results table.",
             ha="center", fontsize=11)
    handles = [plt.Line2D([0], [0], color=c, lw=2, marker="o",
                          label=f"{h:,} updates") for h, c in COLORS.items()
               if any(int(r["horizon"]) == h for r in valid)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .035),
               ncol=len(handles), frameon=False, fontsize=11)
    fig.text(.5, .015, "Illustrative monotone transforms — not calibrated severity; "
             "completeness does not establish convergence.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.1, right=.9, bottom=.13, top=.73 if n <= cols else .78, wspace=.52, hspace=.57)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    print(f"Rendered {len(valid)}/{len(rows)} eligible checkpoints in {n} panels.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(a.profiles, a.output)
