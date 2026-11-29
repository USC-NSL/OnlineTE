"""
Different Projected Gradient Descent (PGD) algorithms for
handling non-negativity constraints.
"""

import numpy as np
from typing import Union, Optional, Callable
from numba.typed import List as NumbaList
from array_utils.cpu.types import *
from utils.logging import as_warning
from te.algorithms.sub_algorithms.simplex_projection import (
    project_onto_probability_simplex, project_onto_probability_orthant
)
from te.path_providers.sparse_ops import (
    path_based_projection_nnz, path_based_transpose_vector_product_nnz
)


def do_memory_efficient_pgd(
    lambda_block: CPUArray, x_block: CPUArray, nnt: CPUArray,
    bias: CPUArray, x_block_0: CPUArray,
    step_size: float, mask: CPUArray, *, max_iter: int = 1000,
    optimality_tolerance: float = 1e-5, feasibility_tolerance: float = 1e-5
) -> CPUArray:
    """Accelerate the dense dual with a mean gap and primal feasibility check.

    Keep the incoming assignment and bias fixed throughout this subproblem.
    Reuse its primal reconstruction as the gradient so accumulated roundoff in
    ``P @ X + X_0 == X`` cannot make the update disagree with the stopping test.
    """
    t = 1
    momentum = 0
    z_block = np.copy(lambda_block)
    previous_gradient = None
    for iteration in range(max_iter + 1):
        candidate = x_block + nnt @ (lambda_block - bias[:, None])
        min_assignment = float(np.min(candidate))
        gap = abs(float(np.sum(lambda_block * candidate, dtype=np.float64))) / x_block.shape[1]
        if gap <= optimality_tolerance and min_assignment >= -feasibility_tolerance:
            return lambda_block
        if iteration == max_iter:
            return lambda_block
        momentum_gradient = candidate if previous_gradient is None else \
            candidate + momentum * (candidate - previous_gradient)
        next_lambda = np.maximum(0, z_block - step_size * momentum_gradient)
        t_acc = cpu_cast_float(0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t)))
        momentum = cpu_cast_float((t - 1.0) / t_acc)
        z_block = next_lambda + momentum * (next_lambda - lambda_block)
        previous_gradient = candidate
        lambda_block[:] = next_lambda
        t = t_acc


def do_dual_pgd(
    lambda_block: CPUArray, lambda_sum_block: CPUArray,
    nnt: CPUArray, bias: CPUArray, x_block_0: CPUArray,
    step_size: float, n_iter: int, mask: CPUArray
) -> CPUArray:
    """
    A variant of our plain PGD algorithm that only uses dual variables.
    This gets away with one giant matrix multiplication for updating the primal
    solution, which can basically cut the runtime in half.
    On the other hand, it increases memory usage by one-third, since we must keep
    the old dual solution instead of the old primal solution.

    Note
    ----
    The solver that calls this _MUST_ use `PSEUDO_INVERSE` solution for the
    initial feasible assignment.
    """
    for _ in range(n_iter):
        lambda_block -= step_size * (
            nnt @ (lambda_block + lambda_sum_block - np.expand_dims(bias, axis=1)) +
            x_block_0
        )
        np.maximum(lambda_block, 0, out=lambda_block, where=~mask)
    return lambda_block


def _path_frank_wolfe_gap(
    y: CPUArray, gradient: CPUArray, valid: BooleanCPUArray, allow_zero: bool
) -> float:
    """
    The Frank-Wolfe gap of a path-split block, averaged over commodities.

    For column `k`, the feasible set is the probability simplex over the valid
    paths `t < beta_k` (or, when `allow_zero` is set, its convex hull with the
    origin, as used by Max-Flow). Its linear minimization oracle picks the
    single cheapest valid path (or the zero vertex when every path has a
    positive gradient), so the gap is:

        G_k = <g_k, y_k> - min_{t valid} g_tk               (simplex)
        G_k = <g_k, y_k> - min(0, min_{t valid} g_tk)       (orthant)

    Since the objective is convex, `G_k` upper-bounds the suboptimality of
    `y_k`. Padding rows are ignored and columns without a valid path
    contribute zero.
    """
    inner = np.sum(np.where(valid, gradient * y, 0), axis=0, dtype=np.float64)
    vertex = np.min(np.where(valid, gradient, np.inf), axis=0).astype(np.float64)
    vertex = np.where(np.any(valid, axis=0), vertex, 0.0)
    if allow_zero:
        vertex = np.minimum(vertex, 0.0)
    return float(np.mean(inner - vertex))


def _path_gap_noise_floor(
    y: CPUArray, gradient: CPUArray, valid: BooleanCPUArray, allow_zero: bool
) -> float:
    """
    The roundoff level of `_path_frank_wolfe_gap` at this point: a small
    multiple of machine epsilon times the size of the two terms it subtracts.
    A gap below this is indistinguishable from zero, so it is never worth
    iterating on.
    """
    inner = np.sum(np.where(valid, gradient * y, 0), axis=0, dtype=np.float64)
    vertex = np.min(np.where(valid, gradient, np.inf), axis=0).astype(np.float64)
    vertex = np.where(np.any(valid, axis=0), vertex, 0.0)
    if allow_zero:
        vertex = np.minimum(vertex, 0.0)
    eps = float(np.finfo(np.asarray(y).dtype).eps)
    return 64 * eps * float(np.mean(np.abs(inner) + np.abs(vertex)))


def _path_based_accelerated_pgd(
    y_block: CPUArray, y_block_old: CPUArray,
    alpha_rows: NumbaList, alpha_cols: NumbaList, sharing_bias: CPUArray,
    beta_block: CPUArray, demand_block: CPUArray, num_edges: int,
    num_paths: int, step_sizes: Union[float, np.ndarray],
    max_iter: int, optimality_tolerance: float,
    capacities: Optional[CPUArray],
    projection: Callable[[CPUArray, CPUArray], CPUArray],
    linear: Optional[CPUArray], accelerate: bool, allow_zero: bool,
    relative_tolerance: float = 0.0
) -> CPUArray:
    """
    Shared (optionally FISTA-accelerated) projected gradient core for the
    per-commodity path QPs:

        minimize 1/2 || A_k (y_k - y_k^old) + b ||^2 + <linear_k, y_k>

    The objective gradient is affine, `P (y - y_old) + c`, so the gradient at
    the momentum point is recovered from the two most recent sparse products:

        P (z - y_old) = (1 + beta) P (y_new - y_old) - beta P (y - y_old)

    That way each iteration needs exactly one `path_based_projection_nnz`
    call, and the Frank-Wolfe gap is always evaluated at the feasible,
    accepted iterate with a freshly computed gradient. The loop-invariant
    `A^T b` term is computed once.
    `y_block_old` is never written to.

    The iteration stops once the mean Frank-Wolfe gap is at most

        max(optimality_tolerance, relative_tolerance * G_0, roundoff)

    where `G_0` is the gap at the incoming `y_block` (the last two terms only
    apply when `relative_tolerance > 0`). The relative criterion
    is scale-free: the gap scales with the ADMM bias (and `D / rho` for
    Max-Flow), so an absolute threshold eventually lets the X-step return
    without moving, which stalls ADMM and makes residual balancing grow `rho`
    without bound.
    """
    valid = np.arange(num_paths)[:, None] < np.asarray(beta_block)[None, :]
    constant = path_based_transpose_vector_product_nnz(
        sharing_bias, alpha_rows, alpha_cols,
        num_paths, demand_block, capacities
    )
    if linear is not None:
        constant = constant + linear

    y = y_block
    product = path_based_projection_nnz(
        y - y_block_old, alpha_rows, alpha_cols,
        num_edges, demand_block, capacities
    )
    gradient = product + constant
    gap = _path_frank_wolfe_gap(y, gradient, valid, allow_zero)
    tolerance = optimality_tolerance
    if relative_tolerance > 0:
        # Do not chase a relative target below the roundoff level of the gap.
        tolerance = max(
            tolerance, relative_tolerance * gap,
            _path_gap_noise_floor(y, gradient, valid, allow_zero)
        )
    if gap <= tolerance:
        return y

    t = 1.0
    z = y
    z_gradient = gradient
    for _ in range(max_iter):
        # The projections modify their input, which is a temporary here.
        candidate = projection(z - step_sizes * z_gradient, beta_block)
        next_product = path_based_projection_nnz(
            candidate - y_block_old, alpha_rows, alpha_cols,
            num_edges, demand_block, capacities
        )
        gradient = next_product + constant
        gap = _path_frank_wolfe_gap(candidate, gradient, valid, allow_zero)
        if gap <= tolerance:
            return candidate
        if accelerate:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            momentum = cpu_cast_float((t - 1.0) / t_next)
            t = t_next
            z = candidate + momentum * (candidate - y)
            z_gradient = (1 + momentum) * next_product - momentum * product + constant
        else:
            z = candidate
            z_gradient = gradient
        y = candidate
        product = next_product

    print(as_warning(
        f'Path-based PGD did not converge after {max_iter} iterations '
        f'(gap={gap:.3e}, tolerance={tolerance:.3e})'
    ))
    return y


def do_path_based_pgd(
    y_block: CPUArray, y_block_old: CPUArray, alpha_rows: NumbaList, alpha_cols: NumbaList,
    sharing_bias: CPUArray, beta_block: CPUArray, demand_block: CPUArray, num_edges: int,
    num_paths: int, step_sizes: Union[float, np.ndarray], max_iter: int = 1000,
    optimality_tolerance: float = 1e-5, capacities: Optional[CPUArray] = None,
    relative_tolerance: float = 0.0
) -> CPUArray:
    """Plain projected gradient over the path simplex, stopped on the Frank-Wolfe gap."""
    return _path_based_accelerated_pgd(
        y_block, y_block_old, alpha_rows, alpha_cols, sharing_bias, beta_block,
        demand_block, num_edges, num_paths, step_sizes, max_iter, optimality_tolerance,
        capacities, project_onto_probability_simplex,
        linear=None, accelerate=False, allow_zero=False,
        relative_tolerance=relative_tolerance
    )


def do_path_based_nesterov_pgd(
    y_block: CPUArray, y_block_old: CPUArray,
    alpha_rows: NumbaList, alpha_cols: NumbaList, sharing_bias: CPUArray,
    beta_block: CPUArray, demand_block: CPUArray, num_edges: int,
    num_paths: int, step_sizes: Union[float, np.ndarray], max_iter: int = 1000,
    optimality_tolerance: float = 1e-5, capacities: Optional[CPUArray] = None,
    relative_tolerance: float = 0.0
) -> CPUArray:
    """FISTA over the path simplex (MLU), stopped on the Frank-Wolfe gap."""
    return _path_based_accelerated_pgd(
        y_block, y_block_old, alpha_rows, alpha_cols, sharing_bias, beta_block,
        demand_block, num_edges, num_paths, step_sizes, max_iter, optimality_tolerance,
        capacities, project_onto_probability_simplex,
        linear=None, accelerate=True, allow_zero=False,
        relative_tolerance=relative_tolerance
    )


def do_path_based_maxflow_pgd(
    y_block: CPUArray, y_block_old: CPUArray,
    alpha_rows: NumbaList, alpha_cols: NumbaList, sharing_bias: CPUArray,
    beta_block: CPUArray, demand_block: CPUArray, num_edges: int,
    num_paths: int, step_sizes: Union[float, np.ndarray], eta: float,
    max_iter: int = 1000, optimality_tolerance: float = 1e-5,
    capacities: Optional[CPUArray] = None, relative_tolerance: float = 0.0
) -> CPUArray:
    """
    FISTA over the probability orthant (Max-Flow), stopped on the Frank-Wolfe gap.
    The linear term `-D_k / eta` rewards routed flow, where `eta` is the X-step
    ADMM penalty.
    """
    return _path_based_accelerated_pgd(
        y_block, y_block_old, alpha_rows, alpha_cols, sharing_bias, beta_block,
        demand_block, num_edges, num_paths, step_sizes, max_iter, optimality_tolerance,
        capacities, project_onto_probability_orthant,
        linear=-demand_block / eta, accelerate=True, allow_zero=True,
        relative_tolerance=relative_tolerance
    )
