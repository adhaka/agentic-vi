"""Exploratory screening and a fixed policy. No target, evaluator or optimizer access."""

import math
from dataclasses import dataclass, fields

import numpy as np

from ..vdp.diagnostics import pooled_rhat
from .probe import pairs


@dataclass(frozen=True)
class Gates:
    """Example tolerances only. Freeze application-specific values before evaluation."""

    within: float = 1.20
    drift: float = 0.20
    gradient: float = 0.15
    noise_multiplier: float = 2.0
    elbo_per_dimension: float = 0.02
    across: float = 1.25
    separation: float = 0.10
    min_relative_ess: float = 0.10
    dependence: float = 0.50
    geometry: float = 0.50

    def __post_init__(self):
        if (
            any(
                not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0
                for f in fields(self)
            )
            or self.min_relative_ess > 1
        ):
            raise ValueError("Expected finite positive tolerances and relative ESS <= 1")


def _max_rhat(metric):
    if metric["status"] == "ok":
        return metric["value"]["maximum"]["quantiles"][-1]


def _screen(run, gates):
    if run["status"] != "ok":
        # Backend exceptions and domain errors do not establish numerical divergence.
        status = "diverged" if run["reason"] == "nonfinite optimizer update" else "unknown"
        return dict(status=status, issues=[run["reason"] or run["status"]])
    rh = _max_rhat(run["within_run_rhat"])
    drift = run["drift"]["value"]
    grad = run["gradient"]
    start, end = run["midpoint"], run["importance"]
    data = {}
    for key, metric in [("midpoint", start), ("end", end)]:
        data[key] = (metric["value"] or {}).get("elbo")
        data[key + "_se"] = (metric["uncertainty"] or {}).get("elbo_se")
    summary = dict(within_max=rh, elbo=data["end"])
    if (
        rh is None
        or not drift
        or grad["status"] != "ok"
        or any(v is None or not math.isfinite(v) for v in data.values())
    ):
        return dict(summary, status="unknown", issues=["missing stability evidence"])
    movement = max(drift[k]["max_abs"] for k in ("mu", "lambda"))
    residual = grad["value"]["rms"]
    noise = grad["uncertainty"]["noise_rms"]
    change = data["end"] - data["midpoint"]
    error = math.hypot(data["end_se"], data["midpoint_se"])
    if not np.isfinite([rh, movement, residual, noise, change, error]).all():
        return dict(summary, status="unknown", issues=["nonfinite diagnostic"])
    issues = []
    if np.any(run["end"]["clamp_flags"]):
        issues.append("clamped scale")
    if rh > gates.within:
        issues.append("within-run R-hat")
    if movement > gates.drift:
        issues.append("drift")
    if residual > max(gates.gradient, gates.noise_multiplier * noise):
        issues.append("residual gradient")
    if abs(change) > max(
        gates.elbo_per_dimension * len(run["end"]["mu"]), gates.noise_multiplier * error
    ):
        issues.append("rising ELBO" if change > 0 else "falling ELBO")
    return dict(
        summary,
        status="unconverged" if issues else "stable",
        issues=issues,
        drift=movement,
        gradient_rms=residual,
        noise_rms=noise,
        elbo_change=change,
        elbo_change_se=error,
    )


def summarize(runs, windows, student, gates):
    """Retain the raw record. All approximation summaries condition on eligibility."""
    assessments = [_screen(run, gates) for run in runs]
    status = [a["status"] for a in assessments]
    ids = [i for i, s in enumerate(status) if s == "stable"]
    kept = [runs[i] for i in ids]
    pooled = pooled_rhat([windows[i] for i in ids])
    distances = pairs(kept, student)
    peak = max(distances.values()) if distances and None not in distances.values() else None
    rh = _max_rhat(pooled)
    issues = []
    if len(kept) < 2:
        issues.append("insufficient stable starts")
    elif peak is None or rh is None:
        issues.append("agreement unavailable")
    elif peak > gates.separation or rh > gates.across:
        issues.append("stable disagreement")
    for run in runs:
        a = assessments[run["id"]]
        for group, key in [
            ("importance", "k_hat"),
            ("importance", "relative_ess"),
            ("curvature", "dependence"),
            ("curvature", "geometry"),
        ]:
            a[key] = (run.get(group, {}).get("value") or {}).get(key)
        if run["id"] not in ids:
            continue
        imp = run["importance"]["value"]
        if any(
            a[k] is None or not math.isfinite(a[k])
            for k in ("k_hat", "relative_ess", "dependence", "geometry")
        ):
            issues.append("incomplete profile")
        if (a["k_hat"] is not None and a["k_hat"] > imp["k_ref"]) or (
            a["relative_ess"] is not None and a["relative_ess"] < gates.min_relative_ess
        ):
            issues.append("poor weights")
        for key in ("dependence", "geometry"):
            if a[key] is not None and a[key] > getattr(gates, key):
                issues.append("high " + key)
    medians = {}
    for key in ("elbo", "k_hat", "relative_ess", "dependence", "geometry"):
        values = [assessments[i][key] for i in ids]
        medians[key] = np.median(values) if values and None not in values else None
    return dict(
        runs=assessments,
        retained=ids,
        divergence_fraction=status.count("diverged") / 4,
        unknown=status.count("unknown"),
        unconverged=status.count("unconverged"),
        pooled_rhat=pooled,
        across_max=rh,
        pair_kl_per_d=distances,
        separation=peak,
        medians=medians,
        flags=sorted(set(issues)),
    )


ACTIONS = {
    "extend": ("Training may be incomplete", "Drift falls as the ELBO levels off"),
    "lower_lr": (
        "Updates may be too aggressive",
        "Half the step size reduces residuals and instability",
    ),
    "shared_noise": (
        "Different starts may reach distinct solutions",
        "Separation persists under common training noise",
    ),
    "reparameterize": (
        "Coordinates may amplify curvature or dependence",
        "The supplied alternative reduces geometry or dependence",
    ),
    "student_t": (
        "Gaussian tails may be too light",
        "A product t(6) reduces Pareto k and raises relative ESS",
    ),
    "accept": ("All four starts passed the exploratory checks", "No further action"),
    "abstain": ("Unresolved evidence", "Stop without selecting a fit"),
}


def choices(summary, history, has_alternative=False):
    """Allowed actions in fixed-policy preference order."""
    previous = [entry["action"] for entry in history]
    flags = summary["flags"]
    if "shared_noise" in previous:
        # A controlled repeat cannot establish independent replication.
        return (
            ["shared_noise", "abstain"]
            if previous.count("shared_noise") == 1 and len(summary["retained"]) == 4
            else ["abstain"]
        )
    if len(summary["retained"]) == 4 and not flags:
        return ["accept", "abstain"]
    options = []
    if summary["unknown"]:
        return ["abstain"]
    if summary["divergence_fraction"]:
        options = ["lower_lr"]
    elif summary["unconverged"]:
        problems = {issue for r in summary["runs"] for issue in r["issues"]}
        options = ["extend", "lower_lr"]
        if "falling ELBO" in problems or (
            "residual gradient" in problems and "rising ELBO" not in problems
        ):
            options.reverse()
    elif "stable disagreement" in flags:
        options = ["shared_noise"]
    else:
        if has_alternative and ("high geometry" in flags or "high dependence" in flags):
            options.append("reparameterize")
        if "poor weights" in flags:
            options.append("student_t")
    return [action for action in options if action not in previous] + ["abstain"]


def prediction_check(action, before, after):
    """Directional comparisons only. Do not equate the result with posterior accuracy."""

    def worst(s, name):
        return max(abs(r[name]) for r in s["runs"])

    def decreased(key):
        return after["medians"][key] < before["medians"][key]

    if after["unknown"] or after["divergence_fraction"]:
        return "inconclusive after a failed or unassessed start"
    if action == "extend":
        matched = worst(after, "drift") < worst(before, "drift") and (
            worst(after, "elbo_change") <= worst(before, "elbo_change")
        )
    elif action == "lower_lr":
        if before["divergence_fraction"]:
            return "no repeated divergence, residual comparison unavailable"
        matched = (
            worst(after, "gradient_rms") < worst(before, "gradient_rms")
            and after["unconverged"] <= before["unconverged"]
        )
    elif len(after["retained"]) < 4 or any(
        flag in after["flags"] for flag in ("incomplete profile", "agreement unavailable")
    ):
        return "inconclusive with incomplete follow-up evidence"
    elif action == "shared_noise":
        matched = "stable disagreement" in after["flags"]
    elif "incomplete profile" in before["flags"]:
        return "inconclusive with incomplete baseline evidence"
    elif action == "student_t":
        matched = (
            decreased("k_hat")
            and after["medians"]["relative_ess"] > before["medians"]["relative_ess"]
        )
    elif action == "reparameterize":
        matched = any(
            "high " + key in before["flags"] and decreased(key)
            for key in ("dependence", "geometry")
        )
    else:
        return "unassessed"
    return "consistent with prediction" if matched else "prediction not supported"
