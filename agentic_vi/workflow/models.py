"""Model adapters. Only the executor receives the target callable."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..vdp.budget import autodiff_backend


@dataclass(frozen=True)
class Target:
    name: str
    dimension: int
    primitive: Callable
    backend: str
    metadata: dict

    def __post_init__(self):
        if not self.name or type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("Provide a target ID and a positive unconstrained dimension")

    @property
    def hvp_cost(self):
        return 4 if self.backend == "bridgestan" else 3


def torch_target(log_density, dimension, *, name, batched=True):
    """CPU double log joint over unconstrained points. Include any Jacobian."""
    import torch

    if not callable(log_density):
        raise TypeError("log_density must be callable")
    logp = log_density if batched else torch.vmap(log_density)

    def checked(points):
        values = logp(points)
        if not torch.is_tensor(values) or values.shape != points.shape[:-1]:
            raise ValueError("Torch log density must return one scalar per point")
        if values.dtype != torch.float64:
            raise ValueError("Torch log density must return float64 values")
        if points.requires_grad and not values.requires_grad:
            raise ValueError("Torch log density is detached from its input")
        return values

    return Target(
        name,
        dimension,
        autodiff_backend(checked),
        "torch",
        dict(version=str(torch.__version__), batched=batched),
    )


def stan_target(model, data=None, *, name=None, seed=1234):
    """Load a trusted .stan file, compiled library, or live BridgeStan model."""
    import bridgestan as bs

    info = dict(version=bs.__version__, jacobian=True, propto=True)
    if isinstance(model, (str, Path)):
        path = Path(model).resolve(strict=True)
        if isinstance(data, (str, Path)):
            data = Path(data).read_text()
        if data is not None and not isinstance(data, str):
            from stanio import dump_stan_json

            data = dump_stan_json(data)
        info.update(
            model_sha256=sha256(path.read_bytes()).hexdigest(),
            data_sha256=sha256((data or "").encode()).hexdigest(),
            seed=seed,
        )
        model = bs.StanModel(path, data, seed=seed, make_args=["BRIDGESTAN_AD_HESSIAN=true", "-j1"])
    elif data is not None:
        raise ValueError("A live Stan model already has its data")
    info.update(model_info=model.model_info(), parameters=model.param_unc_names())
    if "BRIDGESTAN_AD_HESSIAN=true" not in info["model_info"]:
        raise ValueError("Recompile with BRIDGESTAN_AD_HESSIAN=true for exact, metered HVPs")
    d = model.param_unc_num()

    def primitive(order, x, direction):
        points = np.ascontiguousarray(x.reshape(-1, d))
        dirs = None if direction is None else np.ascontiguousarray(direction.reshape(-1, d))
        options = dict(propto=True, jacobian=True)
        vals = np.empty(len(points))
        grads = np.empty_like(points) if order > 1 else None
        hvps = np.empty_like(points) if order == 3 else None
        for i, point in enumerate(points):
            if order == 1:
                vals[i] = model.log_density(point, **options)
                continue
            vals[i], grads[i] = model.log_density_gradient(point, **options)
            if order == 3:
                value, hv = model.log_density_hessian_vector_product(point, dirs[i], **options)
                if not np.isclose(value, vals[i], rtol=1e-8, atol=1e-7):
                    raise FloatingPointError("BridgeStan density disagreement")
                hvps[i] = -hv
        return (vals.reshape(x.shape[:-1]),) + tuple(
            a.reshape(x.shape) for a in (grads, hvps) if a is not None
        )

    return Target(name or model.name(), d, primitive, "bridgestan", info)
