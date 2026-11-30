import numpy as np
from array_utils.cpu.types import *


def do_memory_efficient_pgd(
    lambda_block: CPUArray, x_block: CPUArray,
    nnt: CPUArray, bias: CPUArray,
    step_size: float, max_iter: int,
    optimality_tolerance: float,
    feasibility_tolerance: float
) -> CPUArray:
    """
    A variant of our plain PGD algorithm that does the bare minimum to handle
    the sharing problem.
    It is more memory efficient, as it gets away with calculating the null-space
    bias (i.e. Y_tk) between iterations.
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



def do_edge_based_pgd(
    lambda_block: CPUArray,
    x_block: CPUArray,
    n: CPUArray,
    nnt: CPUArray,
    bias: CPUArray,
    step_size: float,
    max_iter: int = 1000,
    optimality_tolerance: float = 1e-5,
    feasibility_tolerance: float = 1e-5
) -> CPUArray:
    t = 1
    momentum = 0
    z_block = np.copy(lambda_block)
    previous_gradient = None
    for iteration in range(max_iter + 1):
        candidate = x_block + nnt @ lambda_block - n @ bias[:, None]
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
