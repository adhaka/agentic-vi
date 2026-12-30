"""Frozen proposed Task 007 design; no external data access."""
from agentic_vi.vdp.probe import Config

TARGETS = (
    ("radon_mn-radon_hierarchical_intercept_centered", 90, False),
    ("radon_mn-radon_hierarchical_intercept_noncentered", 90, False),
)
ARMS = (("adam_1e-3", 1e-3), ("adam_1e-4", 1e-4))
ROOTS = (0, 1, 2, 3)
HORIZONS = (250, 1000, 5000, 10000)
WALL_SECONDS = 1800
PREFLIGHT_LIMIT = 2112


def allocations(c: Config):
    result = {f"initial/{i}": c.S for i in ROOTS}
    last = 0
    for h in HORIZONS:
        for i in ROOTS:
            for stage, cost in (
                ("train", 2*c.batch*(h-last)),
                ("gradient", 2*c.G),
                ("importance", c.S),
                ("curvature", 4*c.J*c.R),
            ):
                result[f"{h}/{i}/{stage}"] = cost
        last = h
    return result


def cumulative(c: Config, horizon: int) -> int:
    if horizon not in HORIZONS:
        raise ValueError("unplanned checkpoint")
    return sum(v for k, v in allocations(c).items()
               if k.startswith("initial/") or int(k.split("/")[0]) <= horizon)


ARM_LIMIT = cumulative(Config(HORIZONS[-1]), HORIZONS[-1])
TOTAL_LIMIT = len(TARGETS)*len(ARMS)*ARM_LIMIT
