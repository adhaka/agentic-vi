"""Bounded execution of the PDP decision loop. All costs in target-evaluation units."""

import json
import platform
import resource
import subprocess
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import arviz
import numpy as np
import scipy

from ..vdp.budget import Budget
from ..vdp.diagnostics import pooled_rhat
from ..vdp.probe import Config
from .policy import ACTIONS, Gates, choices, summarize, prediction_check
from .report import markdown, observed
from .probe import Chain, allocations, measure, pairs


def checkpoint_cost(target, config):
    return sum(allocations(config, target.hvp_cost).values())


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return _plain(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_plain(obj), allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def _revision():
    try:
        root = Path(__file__).resolve().parents[2]
        if not (root / ".git").exists():
            return "unversioned"
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def _select(summary, runs):
    # Medoid under symmetric KL. Never rank by the training objective.
    def distance(i):
        return sum(v for pair, v in summary["pair_kl_per_d"].items() if str(i) in pair.split("-"))

    i = min(summary["retained"], key=distance)
    return dict(
        seed=i, location=runs[i]["end"]["mu"], scale=np.exp(runs[i]["end"]["effective_lambda"])
    )


def _decide(history, policy, gates, target, config, remaining, can_act, has_alternative):
    """Filter proposals by diagnostics and cost before accepting a policy response."""
    s = history[-1]["summary"]
    horizon = history[-1]["horizon"]
    available = choices(s, history, has_alternative)

    prices = {
        a: (
            0
            if a in ("accept", "abstain")
            else checkpoint_cost(
                target, config if a == "extend" else replace(config, steps=horizon)
            )
        )
        for a in available
    }
    allowed = [a for a in available if prices[a] == 0 or (can_act and prices[a] <= remaining)]
    if policy is None or allowed == ["abstain"]:
        choice = allowed[0]
        reason, prediction = ACTIONS[choice]
        if choice == "abstain":
            if s["unknown"]:
                reason = "Check model failures or missing stability measurements"
            elif "high geometry" in s["flags"] or "high dependence" in s["flags"]:
                reason = "Review the model coordinates or supply an equivalent reparameterization"
            elif "incomplete profile" in s["flags"]:
                reason = "Missing approximation checks prevent selection"
        if choice == "abstain" and "shared_noise" in [h["action"] for h in history]:
            reason = "Shared-noise controls do not establish independent agreement"
        if choice == "abstain" and len(available) > 1:
            reason = (
                "Action limit reached" if not can_act else "Insufficient budget for reassessment"
            )
    else:
        context = dict(
            history=deepcopy(history),
            remaining=remaining,
            gates=asdict(gates),
            actions={
                a: dict(cost=prices[a], hypothesis=ACTIONS[a][0], prediction=ACTIONS[a][1])
                for a in allowed
            },
        )
        try:
            proposal = policy(context)
            choice, reason, prediction = (proposal[k] for k in ("action", "reason", "prediction"))
            if (
                not all(isinstance(v, str) and v.strip() for v in (choice, reason, prediction))
                or choice not in allowed
            ):
                raise ValueError("Action unavailable or missing rationale/prediction")
        except Exception as exc:
            choice, reason, prediction = (
                "abstain",
                f"Policy rejected ({type(exc).__name__})",
                "No further action",
            )
    return dict(
        action=choice,
        reason=reason,
        prediction=prediction,
        allowed=allowed,
        costs=prices,
        remaining=remaining,
    )


def run(
    target,
    *,
    budget,
    output,
    config=Config(250),
    seed=1,
    gates=Gates(),
    policy=None,
    max_actions=2,
    center=None,
    scale=None,
    revision=None,
    alternative=None,
):
    """Run a bounded four-start analysis into a new directory. See WORKFLOW.md."""
    if not isinstance(config, Config) or not isinstance(gates, Gates):
        raise TypeError("Expected Config and Gates")
    if any(
        type(size) is not int
        for size in (
            config.steps,
            config.batch,
            config.G,
            config.S,
            config.J,
            config.R,
            config.bootstrap,
        )
    ):
        raise TypeError("Sample and iteration counts must be integers")
    if type(seed) is not int or seed < 0 or type(max_actions) is not int or max_actions < 0:
        raise ValueError("Invalid seed or action limit")
    if type(budget) is not int or budget < checkpoint_cost(target, config):
        raise ValueError(f"Initial checkpoint needs {checkpoint_cost(target, config)} units")
    if config.common_start or config.steps < 80 or config.S < 32:
        raise ValueError("Need dispersed starts, at least 80 updates and 32 importance draws")
    if alternative is not None and (
        alternative.backend != target.backend
        or alternative.dimension != target.dimension
        or alternative.name == target.name
    ):
        raise ValueError(
            "An alternative requires the same backend and dimension and a distinct name"
        )
    d = target.dimension
    center = np.broadcast_to(
        np.asarray(0.0 if center is None else center, dtype=float), (d,)
    ).copy()
    scale = np.broadcast_to(np.asarray(1.0 if scale is None else scale, dtype=float), (d,)).copy()
    if not np.isfinite([center, scale]).all() or np.any(scale <= 0):
        raise ValueError("Invalid initialization")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    tic = time.perf_counter()
    history = []
    result = dict(
        schema="pdp-workflow/1",
        target=target.name,
        dimension=d,
        backend=target.backend,
        metadata=target.metadata,
        revision=revision or _revision(),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            arviz=arviz.__version__,
        ),
        seed=seed,
        center=center,
        scale=scale,
        config=asdict(config),
        gates=asdict(gates),
        policy="fixed" if policy is None else getattr(policy, "__qualname__", "custom"),
        budget=budget,
        used=0,
        max_actions=max_actions,
        rounds=history,
    )
    if alternative is not None:
        result["alternative"] = dict(name=alternative.name, metadata=alternative.metadata)
    _write(folder / "plan.json", result)
    action, student, horizon = "initial", False, config.steps
    for index in range(max_actions + 1):
        if action == "reparameterize":
            target = alternative
        if action == "lower_lr":
            config = replace(config, lr=config.lr / 2)
        if action == "student_t":
            student = True
        if action == "extend":
            horizon += config.steps
        else:
            shared = index if action == "shared_noise" else None
            chains = [Chain.start(i, seed, center, scale, shared) for i in range(4)]
        current = config if action == "extend" else replace(config, steps=horizon)
        quotas = allocations(current, target.hvp_cost)
        reserved = sum(quotas.values())
        if reserved > budget - result["used"]:
            raise RuntimeError("Checkpoint exceeds remaining budget")
        meter = Budget(
            reserved, d, target.primitive, quotas, extra_hvp_density=target.hvp_cost == 4
        )
        part = folder / f"round-{index:02}"
        part.mkdir()
        _write(
            part / "reservation.json",
            dict(
                action=action,
                reserved=reserved,
                used_before=result["used"],
                settings=asdict(current),
                horizon=horizon,
            ),
        )
        start = time.perf_counter()
        runs, windows = [], []
        for i, chain in enumerate(chains):
            record, window, trace = measure(i, chain, current, meter, seed, index, student)
            runs.append(record)
            windows.append(window)
            np.savez_compressed(part / f"trace-{i}.npz", **trace)
        ledger = meter.report()
        result["used"] += ledger["used"]
        complete = [r for r in runs if r["status"] == "ok"]
        raw = dict(
            runs=runs,
            budget=ledger,
            pair_kl_per_d=pairs(complete, student),
            pooled_rhat=pooled_rhat(windows) if len(complete) == 4 else None,
        )
        _write(part / "diagnostics.json", raw)
        s = _plain(summarize(runs, windows, student, gates))
        if history:
            previous = history[-1]
            previous["decision"]["observed"] = observed(previous["summary"], s)
            previous["decision"]["actual_cost"] = ledger["used"]
            if policy is None:
                previous["decision"]["prediction_check"] = prediction_check(
                    action, previous["summary"], s
                )
        history.append(
            dict(
                index=index,
                action=action,
                target=target.name,
                horizon=horizon,
                lr=config.lr,
                family="product_t6" if student else "diagonal_gaussian",
                used=ledger["used"],
                seconds=time.perf_counter() - start,
                summary=s,
            )
        )
        remaining = budget - result["used"]
        decision = _decide(
            history,
            policy,
            gates,
            target,
            config,
            remaining,
            index < max_actions,
            alternative is not None,
        )
        choice, reason = decision["action"], decision["reason"]
        history[-1]["decision"] = decision
        _write(part / "decision.json", decision)
        _write(folder / "report.json", result)
        if choice in ("accept", "abstain"):
            result.update(
                outcome=choice,
                stop_reason=reason,
                remaining=remaining,
                fit=_select(s, runs) if choice == "accept" else None,
            )
            if result["fit"] is not None:
                result["fit"].update(family=history[-1]["family"], target=target.name)
            break
        action = choice
    result.update(
        seconds=time.perf_counter() - tic,
        peak_process_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    result = _plain(result)
    _write(folder / "report.json", result)
    (folder / "report.md").write_text(markdown(result))
    return result
