"""Plain-language diagnostic report, separate from the decision logic."""


def _number(value):
    return "n/a" if value is None else f"{value:.4g}"


def markdown(result):
    lines = [
        f"# PDP | {result['target']}",
        "",
        f"**{result['outcome']}** — {result['stop_reason']}",
        "",
        f"Used {result['used']:,} of {result['budget']:,} target-evaluation units.",
        "Gates are exploratory. Agreement does not establish posterior accuracy.",
    ]
    if result["fit"] is not None:
        fit = result["fit"]
        lines += [
            "",
            f"Provisional fit from run {fit['seed']} in {fit['target']} coordinates. "
            "See report.json for location and standard deviation.",
        ]
    lines += [
        "",
        "Drift is the largest absolute standardized shift. ELBO change compares fresh endpoint and midpoint estimates. "
        "Screened statistics use only stable runs. Raw measurements are retained in each round's diagnostics.json.",
    ]
    for entry in result["rounds"]:
        s, decision = entry["summary"], entry["decision"]
        lines += [
            "",
            f"## {entry['index'] + 1}. {entry['action']} ({entry['family']}, {entry['target']})",
            "",
            f"{entry['horizon']} updates per planned start, learning rate {entry['lr']:.4g}. "
            f"Cost {entry['used']:,} units.",
            "",
            "| Run | Status | Within R-hat max | Drift | Gradient RMS | Noise RMS | ELBO change | Pareto k | Issues |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for i, a in enumerate(s["runs"]):
            nums = [
                _number(a.get(k))
                for k in (
                    "within_max",
                    "drift",
                    "gradient_rms",
                    "noise_rms",
                    "elbo_change",
                    "k_hat",
                )
            ]
            lines.append(
                "| "
                + " | ".join([str(i), a["status"], *nums, ", ".join(a["issues"]) or "—"])
                + " |"
            )
        lines += [
            "",
            f"Retained {len(s['retained'])}/4. Diverged {s['divergence_fraction']:.0%}. "
            f"Unknown {s['unknown']}/4. Screened pooled R-hat max {_number(s['across_max'])}. "
            f"Maximum symmetric KL per dimension {_number(s['separation'])}.",
            "",
            "Stable-run medians — "
            + ", ".join(k + " " + _number(v) for k, v in s["medians"].items())
            + ".",
            "",
            "Profile warnings — " + (", ".join(s["flags"]) or "none") + ".",
            "",
            f"**Decision** {decision['action']}. {decision['reason']}.",
            f"**Prediction** {decision['prediction']}.",
        ]
        if "observed" in decision:
            lines += ["", "**Follow-up** " + decision["observed"]]
            if "prediction_check" in decision:
                lines += ["", "Directional check — " + decision["prediction_check"] + "."]
    return "\n".join(lines) + "\n"


def observed(before, after):
    def describe(s):
        def worst(key):
            values = [r.get(key) for r in s["runs"]]
            return _number(max(map(abs, values))) if None not in values else "n/a"

        return (
            f"{len(s['retained'])}/4 stable, max drift {worst('drift')}, "
            f"max |ELBO change| {worst('elbo_change')}, max gradient RMS {worst('gradient_rms')}, pooled R-hat {_number(s['across_max'])}, "
            f"pair max/d {_number(s['separation'])}, median k {_number(s['medians']['k_hat'])}, "
            f"relative ESS {_number(s['medians']['relative_ess'])}, "
            f"dependence {_number(s['medians']['dependence'])}, geometry {_number(s['medians']['geometry'])}"
        )

    return f"Before — {describe(before)}. After — {describe(after)}."
