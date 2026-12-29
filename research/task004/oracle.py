"""Evaluation-only population quantities for Gaussian controls."""

import numpy as np


def gaussian(mu, sigma, mean, cov):
    precision = np.linalg.solve(cov, np.eye(len(mean)))
    h = sigma[:, None] * precision * sigma
    a = sigma * (precision @ (mean - mu))
    b = 1 - np.diag(h)
    A, B = a @ a, b @ b
    off = h.copy()
    np.fill_diagonal(off, 0)
    R = np.sum(off**2)
    optimum_sd = np.diag(precision) ** -0.5
    standardized = optimum_sd[:, None] * precision * optimum_sd
    np.fill_diagonal(standardized, 0)
    return dict(
        a=a,
        b=b,
        A=A,
        B=B,
        T=A + B,
        R=R,
        F_std=A + B + R,
        optimum_R=np.sum(standardized**2),
    )
