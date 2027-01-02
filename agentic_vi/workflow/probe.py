"""One fixed-cost checkpoint of the four-start optimizer workflow."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import roots_jacobi
from scipy.stats import t

from ..vdp import diagnostics as diag
from ..vdp.probe import AdamState, diagnostic, endpoint, fit


class Student:
    """Independent t_6 coordinates rescaled to unit variance."""

    scale = np.sqrt(4 / 6)
    entropy = float(t.entropy(6) + np.log(scale))

    @classmethod
    def draw(cls, rng, shape):
        return rng.standard_t(6, size=shape) * cls.scale

    @classmethod
    def logpdf(cls, x):
        return t.logpdf(x, 6, scale=cls.scale)


def _distance(a, b, student):
    x = (np.asarray(a["mu"]), np.asarray(a["effective_lambda"]))
    y = (np.asarray(b["mu"]), np.asarray(b["effective_lambda"]))
    if not student:
        return diag.agreement(x, y)["per_dimension"]

    # For U ~ unit-variance t6, U / sqrt(4 + U^2) has density
    # proportional to (1-s^2)^2 on [-1,1]. Product KL adds over dimensions.
    def quadrature(n):
        nodes, weights = roots_jacobi(n, 2, 2)
        u = (2 * nodes / np.sqrt(1 - nodes**2))[:, None]

        def cross(p, q):
            z = (p[0] - q[0] + np.exp(p[1]) * u) / np.exp(q[1])
            return np.log1p(z**2 / 4).mean(axis=1)

        # Scale log determinants cancel in the symmetric average.
        delta = cross(x, y) + cross(y, x) - 2 * np.log1p(u[:, 0] ** 2 / 4)
        return 1.75 * np.average(delta, weights=weights)

    low, high = quadrature(64), quadrature(128)
    if not np.isclose(low, high, atol=1e-6, rtol=1e-4) or high < -1e-8:
        return None
    return max(0.0, high)


def pairs(runs, student):
    distances = {}
    for a, b in combinations(runs, 2):
        value = _distance(a["end"], b["end"], student)
        distances[f"{a['id']}-{b['id']}"] = (
            value if value is not None and np.isfinite(value) else None
        )
    return distances


def allocations(config, hvp_cost):
    costs = dict(
        train=2 * config.steps * config.batch,
        gradient=2 * config.G,
        midpoint=config.S,
        importance=config.S,
        curvature=hvp_cost * config.J * config.R,
    )
    return {f"{i}/{stage}": cost for i in range(4) for stage, cost in costs.items()}


@dataclass
class Chain:
    initial: np.ndarray
    params: np.ndarray
    adam: AdamState
    training: np.random.Generator
    seeds: dict
    history: list

    @classmethod
    def start(cls, i, seed, center, scale, shared=None):
        def key(tag, index):
            return int(
                np.random.SeedSequence([seed, index, tag, 0]).generate_state(1, dtype=np.uint64)[0]
            )

        init = key(0, i)
        train = key(1, i if shared is None else 4 + shared)
        rng = np.random.default_rng(init)
        p = np.stack(
            [
                center + scale * rng.standard_normal(len(center)),
                np.log(scale) + 0.25 * rng.standard_normal(len(center)),
            ]
        )
        return cls(
            p,
            p,
            AdamState(np.zeros_like(p), np.zeros_like(p)),
            np.random.default_rng(train),
            dict(init=init, train=train),
            [],
        )


def _proposal(p, rng, size, student):
    shape = (size, p.shape[-1])
    eps = Student.draw(rng, shape) if student else rng.standard_normal(shape)
    log_base = Student.logpdf(eps) if student else -0.5 * (eps**2 + np.log(2 * np.pi))
    lam = p[1].clip(-12, 8)
    return p[0] + np.exp(lam) * eps, log_base.sum(axis=1) - lam.sum()


def measure(i, chain, config, meter, seed, round_id, student):
    """Continue the same Adam moments, bias correction and RNG when extending."""

    def api(stage):
        return meter.scope(f"{i}/{stage}")

    seeds = dict(chain.seeds)

    def rng(tag, label):
        seeds[label] = int(
            np.random.SeedSequence([seed, i, tag, round_id + 1]).generate_state(1, dtype=np.uint64)[
                0
            ]
        )
        return np.random.default_rng(seeds[label])

    p, trace, status, reason = fit(
        api("train"),
        chain.params,
        config,
        chain.training,
        state=chain.adam,
        noise=Student if student else None,
    )
    chain.params = p
    chain.history.append(trace["raw_states"][1:])
    states = np.concatenate(chain.history)
    run = dict(
        id=i,
        steps=len(states),
        seeds=seeds,
        start=endpoint(chain.initial),
        end=endpoint(p),
        status=status,
        reason=reason,
    )
    if status != "ok":
        return run, None, trace
    n = len(states) // 2
    late = states[-n:]
    window = np.concatenate([late[:, 0], late[:, 1].clip(-12, 8)], axis=1)
    run.update(within_run_rhat=diag.within_run_rhat(window), drift=diag.drift(window))
    sigma = np.exp(run["end"]["effective_lambda"])
    g_rng = rng(2, "gradient")
    shape = (config.G, p.shape[-1])
    eps = Student.draw(g_rng, shape) if student else g_rng.standard_normal(shape)
    run["gradient"] = diagnostic(
        lambda: diag.gradient(api("gradient").value_grad(p[0] + sigma * eps)[1], eps, sigma),
        config.G,
        "standardized",
    )

    # Two independent estimates at frozen states, outside the training stream.
    def check_weights(stage, state, tag):
        x, logq = _proposal(state, rng(tag, stage), config.S, student)
        run[stage] = diagnostic(
            lambda: diag.importance(api(stage).value(x) - logq), config.S, "weights and nats"
        )
        return x

    check_weights("midpoint", states[len(states) - n - 1], 6)
    points = check_weights("importance", p, 3)

    def curvature():
        z = rng(4, "curvature").choice([-1.0, 1.0], size=(config.R, len(sigma)))
        x = np.repeat(points[: config.J], config.R, axis=0)
        v = np.tile(z * sigma, (config.J, 1))
        hz = api("curvature").value_grad_hvp(x, v)[2]
        return diag.curvature(
            (hz * sigma).reshape(config.J, config.R, -1), z, rng(5, "bootstrap"), config.bootstrap
        )

    run["curvature"] = diagnostic(curvature, config.J * config.R, "standardized curvature")
    return run, window, trace
