"""
Simple projection for the edge-based solver.
This implementation uses Numba. Given that np.argsort is
technically just single-threaded sort, this implementation
out-performs pure Numpy.
"""


import numpy as np
import te.constants
from numba import njit, prange
from array_utils.cpu.types import *


@njit(parallel=True, cache=True)
def project_weighted_simplex_batch(
    V: CPUArray, X0: CPUArray, bias: CPUArray
) -> CPUArray:
    """
    Given 2D matrices `V` and `X0` with `K` columns, this solves 
    exact Euclidean projection of K columns simultaneously onto:

        C_k = { lam >= 0 : X0[:, k]^T lam = bias[k] }  for k = 0, ..., K-1.

    This is a generalized case of Simplex projection (although not
    at all a full polyhedral projection which would be too difficult).

    The convex form of the problem being solved is:

        minimize || V - lam ||_F^2
            s.t. lam >= 0
                 X0^T lam = bias
    """
    n, K = V.shape
    Lam = np.zeros((n, K), dtype=np.float64)

    for k in prange(K):
        r_k = bias[k]

        # Count non-zero entries in X0[:, k] and build breakpoints
        nz_count = 0
        for i in range(n):
            if abs(X0[i, k]) > te.constants.MINIMUM_NORM:
                nz_count += 1
            else:
                v_ik = V[i, k]
                Lam[i, k] = v_ik if v_ik > 0.0 else 0.0

        if nz_count == 0:
            continue

        b = np.empty(nz_count, dtype=np.float64)
        x_nz = np.empty(nz_count, dtype=np.float64)
        v_nz = np.empty(nz_count, dtype=np.float64)

        idx = 0
        for i in range(n):
            x_ik = X0[i, k]
            if abs(x_ik) > te.constants.MINIMUM_NORM:
                v_ik = V[i, k]
                b[idx] = v_ik / x_ik
                x_nz[idx] = x_ik
                v_nz[idx] = v_ik
                idx += 1

        order = np.argsort(b)

        # Initial state as mu -> -inf: only x_i > 0 entries are active
        A = 0.0
        B = 0.0
        for j in range(nz_count):
            xj = x_nz[j]
            if xj > 0.0:
                A += xj * v_nz[j]
                B += xj * xj

        # Walk sorted breakpoints until phi(mu) crosses r_k
        mu_star = 0.0
        found = False
        for step in range(nz_count):
            j = order[step]
            bj = b[j]
            phi_bj = A - B * bj
            if phi_bj <= r_k:
                if B > te.constants.MINIMUM_NORM:
                    mu_star = (A - r_k) / B
                else:
                    mu_star = bj - 1.0 if step == 0 else 0.5 * (b[order[step - 1]] + bj)
                found = True
                break

            xj = x_nz[j]
            vj = v_nz[j]
            sgn = 1.0 if xj > 0.0 else -1.0
            A -= sgn * xj * vj
            B -= sgn * xj * xj

        if not found:
            if B > te.constants.MINIMUM_NORM:
                mu_star = (A - r_k) / B
            else:
                mu_star = b[order[nz_count - 1]] + 1.0

        # Write projected column
        for i in range(n):
            if abs(X0[i, k]) > te.constants.MINIMUM_NORM:
                val = V[i, k] - mu_star * X0[i, k]
                Lam[i, k] = val if val > 0.0 else 0.0

    return Lam