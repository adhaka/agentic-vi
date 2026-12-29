"""Post-fit score diagnostics. No dependence on target internals or VDP outputs."""

import numpy as np


def squared_mean(samples):
    """Unbiased sum of squared expectations over columns (iid rows)."""
    return np.sum(
        samples.mean(axis=0) ** 2 - samples.var(axis=0, ddof=1) / len(samples)
    )


def moments(epsilon, scaled_score):
    """One batch. Energy estimates are totals, before division by dimension."""
    e, g = (np.asarray(x, dtype=np.float64) for x in (epsilon, scaled_score))
    if e.ndim != 2 or e.shape != g.shape or len(e) < 2 or not e.shape[1]:
        raise ValueError("need matching n by d matrices with n >= 2 and d >= 1")
    if not (np.isfinite(e).all() and np.isfinite(g).all()):
        raise ValueError("nonfinite draws or scores")
    with np.errstate(over="raise", invalid="raise"):
        r = g + e
        er = e * r
        total = (r * r).sum(axis=1).mean()
        location = squared_mean(r)
        scale = squared_mean(er)
        tangent = location + scale
        vdp = squared_mean(g) + squared_mean(1 + e * g)
        return dict(
            a=r.mean(axis=0),
            b=er.mean(axis=0),
            F_std=total,
            A=location,
            B=scale,
            T=tangent,
            R=total - tangent,
            vdp_T=vdp,
            delta_T=tangent - vdp,
        )


def diagnose(mu, sigma, primitive, rng, *, batches, size):
    """Independent replicate estimates and conditional Monte Carlo SEs."""
    mu, sigma = (np.asarray(x, dtype=np.float64) for x in (mu, sigma))
    if mu.ndim != 1 or not mu.size or sigma.shape != mu.shape:
        raise ValueError("expected matching vectors of means and standard deviations")
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError(
            "expected finite means and finite positive standard deviations"
        )
    if batches < 2 or size < 2:
        raise ValueError("need at least two batches of at least two samples")
    reps = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(batches):
            e = rng.standard_normal((size, mu.size))
            _, score = primitive.value_grad(mu + sigma * e)
            reps.append(moments(e, sigma * score))
        values = {k: np.stack([r[k] for r in reps]) for k in reps[0]}
        return {
            "mean": {k: x.mean(axis=0) for k, x in values.items()},
            "se": {
                k: x.std(axis=0, ddof=1) / np.sqrt(batches) for k, x in values.items()
            },
            "batches": {k: x for k, x in values.items() if x.ndim == 1},
        }
