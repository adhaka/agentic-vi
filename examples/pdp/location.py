"""Log density matching location.stan and location.json up to a constant."""


def log_density(theta):
    y = theta.new_tensor([2.0, -1.0])
    return -0.5 * (theta.square() + (theta - y).square()).sum(dim=-1)
