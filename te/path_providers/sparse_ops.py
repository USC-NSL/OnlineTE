"""
The following functions implement matrix multiplication with the path mask
array `alpha` in an efficient manner.
Without these, multiplication would be done with `Numpy` which calls generic
`BLAS` backends, and these backends would be extremely inefficient since:
- They would implicitly case `alpha` to a `float` array during multiplication.
- They would not take advantage of `alpha` being sparse.
These implementations can make efficient use of both of these properties. In
particular:
- Knowing `alpha` is Boolean valued, reduces multiplications to a branch statement. These
  branch statements are efficient since miss-predictions are rare because of `alpha` being
  sparse.
- Branch miss-predictions can be removed entirely by just iterating over non-zero elements
  of `alpha`. Since `alpha` is Boolean valued and indices are 32-bit integers at least, doing
  this can increase memory usage as it effectively use 64 bits of data to address 1 bit, but
  on larger topologies, `alpha` is even more sparse (on `Kdl`, less than 1 percent of the
  entries in `alpha` are `True`).


Nomenclature
--------
To understand the meaning of the functions, the following may be worth remembering:
- `nnz`: "Non-zero", just indicates that the function operates on the sparse path
    mask matrix, `alpha`.
- `Gram`: This refers to the Gram matrix of size `K x T x T`, which is defines as
    `alpha_k^T alpha_k` for all `k`. We often use `G` to refer to this matrix (in
    the paper appendix we use `A`, but that comes across as a less meaningful symbol
    in code)
- `edge scale`: When capacity scaling is used, this vector holds the value of
    the inverse of capacity (i.e. for each edge `e` it admits `1 / C_e`).
- `simplex` and `orthant`: Simplex refers to the probability simplex. The set of
    non-negative vectors that sum up to 1. Our use of the term `orthant` is quite
    non-standard, we mean essentially the same as the Simplex _and_ its interior,
    thus allowing vectors to sum to less than or equal to 1.
"""


import os
import te.constants
import numpy as np
from numba import njit, prange, get_num_threads
from typing import List
from array_utils.cpu.types import *
from utils.logging import as_warning

from numba.core.errors import NumbaTypeSafetyWarning

import warnings
warnings.simplefilter('ignore', category=NumbaTypeSafetyWarning)


def set_numba_thread_count_per_local_worker(num_workers: int):
    """
    On newer Python versions, a local run using Numba for each worker can
    oversubscribe the CPU (as one of the fellow SIGCOMM AE reviewers pointed out).
    This function limits the number of threads accordingly.
    """
    thread_count_per_worker = min(max(te.constants.MAX_NUMBER_OF_SINGLE_HOST_WORKERS // num_workers, 1), 4)
    print(as_warning(f'Due to local deployment, Numba threads per worker have been limited to {thread_count_per_worker}'))
    os.environ['OPENBLAS_NUM_THREADS'] = str(thread_count_per_worker)
    os.environ['NUMBA_NUM_THREADS'] = str(thread_count_per_worker)


def get_numba_thread_count_per_local_worker() -> int:
    """
    Get the number of threads available to Numba kernels.
    If a code calls this, it MUST have called `set_numba_thread_count_per_local_worker` prior,
    otherwise, it will get an assertion error.
    """
    count = os.environ['NUMBA_NUM_THREADS']
    assert count is not None, 'Did you call `set_numba_thread_count_per_local_worker`?'
    return int(count)


@njit(parallel=True, cache=True, error_model='numpy')
def initialize_splits_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, T: int, capacities: np.ndarray
) -> np.ndarray:
    """
    Splits each commodity in proportion to the bottleneck capacity of its paths.
    """
    K = len(rows)
    largest = np.finfo(capacities.dtype).max
    output = np.zeros((T, K), dtype=capacities.dtype)
    for k in prange(K):
        b = beta[k]
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        bottleneck = np.full((T,), largest, dtype=capacities.dtype)
        for i in range(nnz):
            t = col[i]
            c = capacities[row[i]]
            if c < bottleneck[t]:
                bottleneck[t] = c
        total = capacities.dtype.type(0)
        for t in range(b):
            total += bottleneck[t]
        for t in range(b):
            output[t, k] = bottleneck[t] / total
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def build_gram_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    T: int, edge_scale: np.ndarray
) -> np.ndarray:
    """
    Builds `G_k = alpha_k^T diag(edge_scale^2) alpha_k` for each `k` by iterating
    over pairs of non-zero entries that share an edge. Blocks are padded to `T x T`.
    """
    K = len(rows)
    output = np.zeros((K, T, T), dtype=edge_scale.dtype)
    for k in prange(K):
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        for a in range(nnz):
            e = row[a]
            t_a = col[a]
            scale = edge_scale[e]
            for b in range(nnz):
                if row[b] == e:
                    output[k, t_a, col[b]] += scale * scale
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def block_gram_matvec_nnz(
    G_ktt: np.ndarray, Y_tk: np.ndarray,
    beta: np.ndarray, D_k: np.ndarray
) -> np.ndarray:
    """Implements `D_k^2 G_k Y_k` for each `k`."""
    T, K = Y_tk.shape
    output = np.zeros((T, K), dtype=Y_tk.dtype)
    for k in prange(K):
        b = beta[k]
        demand_sq = D_k[k] * D_k[k]
        for i in range(b):
            acc = Y_tk.dtype.type(0)
            for j in range(b):
                acc += G_ktt[k, i, j] * Y_tk[j, k]
            output[i, k] = demand_sq * acc
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def linear_term_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, T: int, edge_scale: np.ndarray,
    sharing_bias: np.ndarray, D_k: np.ndarray, maxflow_shift: float
) -> np.ndarray:
    """
    Implements `D_k * (-maxflow_shift + alpha_k^T (edge_scale * sharing_bias))`
    for each `k`.
    """
    K = len(rows)
    shift = D_k.dtype.type(maxflow_shift)
    output = np.zeros((T, K), dtype=D_k.dtype)
    for k in prange(K):
        b = beta[k]
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        tmp = np.zeros((T,), dtype=D_k.dtype)
        for t in range(b):
            tmp[t] = -shift
        for i in range(nnz):
            e = row[i]
            tmp[col[i]] += edge_scale[e] * sharing_bias[e]
        for t in range(b):
            output[t, k] = D_k[k] * tmp[t]
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def estimate_lipschitz_nnz(
    G_ktt: np.ndarray, beta: np.ndarray,
    D_k: np.ndarray, iterations: int
) -> np.ndarray:
    """
    Estimates the dominant eigenvalue of `D_k^2 G_k` with a few power iterations.
    The power vector only spans the `beta[k]` valid paths.
    """
    K = len(D_k)
    output = np.zeros((K,), dtype=D_k.dtype)
    for k in prange(K):
        b = beta[k]
        demand_sq = D_k[k] * D_k[k]
        if demand_sq == 0:
            output[k] = 0
            continue
        v = np.ones((b,), dtype=D_k.dtype)
        result = np.zeros((b,), dtype=D_k.dtype)
        for _ in range(iterations):
            norm_sq = D_k.dtype.type(0)
            for i in range(b):
                norm_sq += v[i] * v[i]
                acc = D_k.dtype.type(0)
                for j in range(b):
                    acc += G_ktt[k, i, j] * v[j]
                result[i] = demand_sq * acc
            norm = np.sqrt(norm_sq)
            for i in range(b):
                v[i] = result[i] / norm
        numerator = D_k.dtype.type(0)
        denominator = D_k.dtype.type(0)
        for i in range(b):
            acc = D_k.dtype.type(0)
            for j in range(b):
                acc += G_ktt[k, i, j] * v[j]
            result[i] = demand_sq * acc
            numerator += result[i] * v[i]
            denominator += v[i] * v[i]
        output[k] = numerator / denominator
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def paths_to_edge_nnz(
    Y_tk: np.ndarray, rows: List[np.ndarray],
    cols: List[np.ndarray], N: int,
    edge_scale: np.ndarray, D_k: np.ndarray
) -> np.ndarray:
    """
    Implements `diag(edge_scale) D_k alpha_k Y_k` for each `k`.
    """
    K = len(rows)
    output = np.zeros((N, K), dtype=Y_tk.dtype)
    for k in prange(K):
        d_val = D_k[k]
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        for i in range(nnz):
            e = row[i]
            flow = d_val * Y_tk[col[i], k]
            output[e, k] += flow * edge_scale[e]
    return output


def paths_to_edge_mean_nnz(
    Y_tk: np.ndarray, rows: List[np.ndarray],
    cols: List[np.ndarray], N: int,
    edge_scale: np.ndarray, D_k: np.ndarray
) -> np.ndarray:
    """
    Implements `diag(edge_scale) D_k alpha_k Y_k` averaged over all `k`.
    Each thread accumulates into its own buffer (one chunk of commodities per
    thread) and the buffers are summed afterwards.
    The thread count is read here, since reading it inside a jitted function
    prevents caching.
    """
    num_chunks = max(1, min(get_num_threads(), len(rows)))
    return _paths_to_edge_mean_chunked_nnz(
        Y_tk, rows, cols, N, edge_scale, D_k,
        num_chunks
    )


@njit(parallel=True, cache=True, error_model='numpy')
def _paths_to_edge_mean_chunked_nnz(
    Y_tk: np.ndarray, rows: List[np.ndarray],
    cols: List[np.ndarray], N: int,
    edge_scale: np.ndarray, D_k: np.ndarray, num_chunks: int
) -> np.ndarray:
    K = len(rows)
    chunk_size = (K + num_chunks - 1) // num_chunks
    commodities = Y_tk.dtype.type(K)
    local = np.zeros((num_chunks, N), dtype=Y_tk.dtype)
    for chunk in prange(num_chunks):
        k_end = min(K, (chunk + 1) * chunk_size)
        for k in range(chunk * chunk_size, k_end):
            d_val = D_k[k]
            row = rows[k]
            col = cols[k]
            nnz = len(row)
            for i in range(nnz):
                e = row[i]
                flow = d_val * Y_tk[col[i], k] / commodities
                local[chunk, e] += flow * edge_scale[e]
    output = np.zeros((N,), dtype=Y_tk.dtype)
    for chunk in range(num_chunks):
        for e in range(N):
            output[e] += local[chunk, e]
    return output


@njit(parallel=True, cache=True, error_model='numpy')
def total_flow_nnz(Y_tk: np.ndarray, beta: np.ndarray, D_k: np.ndarray):
    """Returns `sum_k D_k 1^T Y_k`."""
    _, K = Y_tk.shape
    total = Y_tk.dtype.type(0)
    for k in prange(K):
        split_sum = Y_tk.dtype.type(0)
        for t in range(beta[k]):
            split_sum += Y_tk[t, k]
        total += D_k[k] * split_sum
    return total


@njit(parallel=True, cache=True, error_model='numpy')
def _cheapest_path_per_commodity_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, T: int, edge_scale: np.ndarray,
    edge_duals: np.ndarray
) -> np.ndarray:
    """
    Returns `min_t alpha_{k,t}^T (edge_duals * edge_scale)` for each `k`.
    This is used to calculate dual objective bounds.
    """
    K = len(rows)
    output = np.zeros((K,), dtype=np.float64)
    for k in prange(K):
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        prices = np.zeros((T,), dtype=np.float64)
        for i in range(nnz):
            e = row[i]
            prices[col[i]] += np.float64(edge_scale[e]) * np.float64(edge_duals[e])
        minimum = np.inf
        for t in range(beta[k]):
            if prices[t] < minimum:
                minimum = prices[t]
        output[k] = minimum
    return output

@njit(cache=True, error_model='numpy')
def mlu_dual_objective_term_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, T: int, edge_scale: np.ndarray,
    edge_duals: np.ndarray, D_k: np.ndarray
) -> float:
    """
    Returns `sum_k D_k min_t alpha_{k,t}^T (edge_duals * edge_scale)`.
    This is the MLU dual objective term.
    """
    contributions = _cheapest_path_per_commodity_nnz(rows, cols, beta, T, edge_scale, edge_duals)
    total = 0.0
    for k in range(len(contributions)):
        total += contributions[k] * D_k[k]
    return total


@njit(cache=True, error_model='numpy')
def maxflow_dual_objective_term_nnz(
    rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, T: int, edge_scale: np.ndarray,
    edge_duals: np.ndarray, D_k: np.ndarray,
    total_number_of_commodities: int
) -> float:
    """
    Returns `sum_k D_k max(1/K - min_t alpha_{k,t}^T (edge_duals * edge_scale), 0)`.
    This is the Max-Flow dual objective term.
    """
    contributions = _cheapest_path_per_commodity_nnz(rows, cols, beta, T, edge_scale, edge_duals)
    total = 0.0
    K_recip = 1.0 / total_number_of_commodities
    for k in range(len(contributions)):
        total += max(K_recip - contributions[k], 0.0) * D_k[k]
    return total


@njit(cache=True, error_model='numpy')
def _project_simplex(values: np.ndarray, target, output: np.ndarray):
    """
    Projects `values` onto `{y >= 0 : 1^T y = target}` and writes it into `output`.
    """
    n = len(values)
    if not (target > 0):
        for i in range(n):
            output[i] = 0
        return
    sorted_values = np.sort(values)[::-1]
    cumulative = values.dtype.type(0)
    rho = -1
    rho_sum = values.dtype.type(0)
    for i in range(n):
        cumulative += sorted_values[i]
        if sorted_values[i] * values.dtype.type(i + 1) > cumulative - target:
            rho = i
            rho_sum = cumulative
    theta = (rho_sum - target) / values.dtype.type(rho + 1)
    for i in range(n):
        shifted = values[i] - theta
        output[i] = 0 if shifted < 0 else shifted


@njit(cache=True, error_model='numpy')
def _gradient_trial(
    G_k: np.ndarray, beta_k: int, z: np.ndarray, old: np.ndarray,
    c: np.ndarray, demand_sq, step: float, trial: np.ndarray
):
    """
    Writes `z - step (d^2 G (z - old) + c)` for a single commodity into `trial`.
    This simplifies the PGD loop so that it looks less ugly. Note that this
    function runs **per-commodity**.
    """
    for i in range(beta_k):
        qx = trial.dtype.type(0)
        for j in range(beta_k):
            qx += G_k[i, j] * (z[j] - old[j])
        trial[i] = z[i] - step * (demand_sq * qx + c[i])


@njit(cache=True, error_model='numpy')
def _smooth_gap_terms(
    G_k: np.ndarray, beta_k: int, candidate: np.ndarray,
    old: np.ndarray, c: np.ndarray, demand_sq: float
):
    """
    Evaluates `g = d^2 G (Y - old) + c` at the candidate in double precision.
    This is used for the Frank-Wolfe gap used in the PGD algorithm. This version
    is meant to be slightly easier to understand by splitting the output into
    a tuple.
    """
    quadratic = 0.0
    linear_objective = 0.0
    gradient_dot_candidate = 0.0
    minimum_gradient = np.inf
    candidate_sum = 0.0
    for i in range(beta_k):
        gram_product = 0.0
        for j in range(beta_k):
            delta_j = np.float64(candidate[j]) - np.float64(old[j])
            gram_product += np.float64(G_k[i, j]) * delta_j
        quadratic_gradient = demand_sq * gram_product
        gradient_i = quadratic_gradient + np.float64(c[i])
        candidate_i = np.float64(candidate[i])
        delta_i = candidate_i - np.float64(old[i])
        quadratic += delta_i * quadratic_gradient
        linear_objective += np.float64(c[i]) * candidate_i
        gradient_dot_candidate += gradient_i * candidate_i
        if gradient_i < minimum_gradient:
            minimum_gradient = gradient_i
        candidate_sum += candidate_i
    return quadratic, linear_objective, gradient_dot_candidate, minimum_gradient, candidate_sum


@njit(cache=True, error_model='numpy')
def _relative_gap(
    primal_objective: float, gradient_dot_candidate: float,
    linear_minimum: float, eps: float
) -> float:
    """
    Turns `gradient_dot_candidate - linear_minimum` into a relative gap, or NaN when
    the certificate is invalid.
    """
    gap = gradient_dot_candidate - linear_minimum
    roundoff_tolerance = 64.0 * eps * max(1.0, abs(gradient_dot_candidate), abs(linear_minimum))
    if gap < -roundoff_tolerance or not np.isfinite(primal_objective) or not np.isfinite(gap):
        return np.nan
    gap = max(0.0, gap)
    lower_bound = primal_objective - gap
    if not np.isfinite(lower_bound):
        return np.nan
    return gap / max(1.0, abs(primal_objective), abs(lower_bound))


@njit(parallel=True, cache=True, error_model='numpy')
def projected_qp_step_nnz(
    G_ktt: np.ndarray, Z_tk: np.ndarray, Y_old_tk: np.ndarray,
    L_tk: np.ndarray, beta: np.ndarray, D_k: np.ndarray,
    step_sizes: np.ndarray, orthant: bool,
    unconverged: np.ndarray, output: np.ndarray
) -> np.ndarray:
    """
    For every unconverged commodity `k`, takes the step
    `Z_k - step_k (D_k^2 G_k (Z_k - Y_old_k) + L_k)`, projects it onto the simplex
    (or the probability orthant when `orthant` is set) and writes it into column `k`
    of `output`. Other columns are left untouched.
    Returns the relative Frank-Wolfe gaps at the projected candidates.
    """
    T, K = Z_tk.shape
    relative_gaps = np.empty((K,), dtype=np.float64)
    eps = np.float64(np.finfo(Z_tk.dtype).eps)
    one = Z_tk.dtype.type(1)
    for i in prange(len(unconverged)):
        k = unconverged[i]
        b = beta[k]
        block = G_ktt[k]
        trial = np.empty((b,), dtype=Z_tk.dtype)
        _gradient_trial(
            block, b, Z_tk[:, k], Y_old_tk[:, k], L_tk[:, k],
            D_k[k] * D_k[k], step_sizes[k], trial
        )

        positive_sum = Z_tk.dtype.type(0)
        if orthant:
            for t in range(b):
                if trial[t] < 0:
                    trial[t] = 0
                positive_sum += trial[t]
        if orthant and positive_sum <= one:
            for t in range(b):
                output[t, k] = trial[t]
        else:
            _project_simplex(trial, one, output[:b, k])
        for t in range(b, T):
            output[t, k] = 0

        quadratic, linear_objective, gradient_dot_candidate, minimum_gradient, _ = \
            _smooth_gap_terms(
                block, b, output[:, k], Y_old_tk[:, k], L_tk[:, k],
                np.float64(D_k[k]) * np.float64(D_k[k])
            )
        primal_objective = 0.5 * quadratic + linear_objective
        if orthant:
            linear_minimum = min(0.0, minimum_gradient)
        else:
            linear_minimum = minimum_gradient
        relative_gaps[k] = _relative_gap(primal_objective, gradient_dot_candidate, linear_minimum, eps)
    return relative_gaps


@njit(parallel=True, cache=True, error_model='numpy')
def assignment_delta_norm_squared_nnz(
    G_ktt: np.ndarray, Y_tk: np.ndarray, Y_prev_tk: np.ndarray,
    beta: np.ndarray, D_k: np.ndarray
) -> float:
    """
    Returns `sum_k || D_k diag(edge_scale) alpha_k (Y_k - Y_prev_k) ||^2` using the
    Gram matrices, accumulated in double precision.
    """
    _, K = Y_tk.shape
    contributions = np.zeros((K,), dtype=np.float64)
    for k in prange(K):
        b = beta[k]
        quadratic = 0.0
        for i in range(b):
            delta_i = np.float64(Y_tk[i, k]) - np.float64(Y_prev_tk[i, k])
            row_product = 0.0
            for j in range(b):
                delta_j = np.float64(Y_tk[j, k]) - np.float64(Y_prev_tk[j, k])
                row_product += np.float64(G_ktt[k, i, j]) * delta_j
            quadratic += delta_i * row_product
        demand = np.float64(D_k[k])
        contributions[k] = demand * demand * quadratic
    total = 0.0
    for k in range(K):
        total += contributions[k]
    return total


@njit(parallel=True, cache=True, error_model='numpy')
def capacity_feasible_splits_nnz(
    Y_tk: np.ndarray, rows: List[np.ndarray], cols: List[np.ndarray],
    beta: np.ndarray, edge_factors: np.ndarray
) -> np.ndarray:
    """
    Scales every path split by the minimum edge factor along that path.
    The output is always a fresh array, so the native overlap check is not needed.
    """
    T, K = Y_tk.shape
    output = np.zeros((T, K), dtype=Y_tk.dtype)
    for k in prange(K):
        b = beta[k]
        row = rows[k]
        col = cols[k]
        nnz = len(row)
        factor = np.ones((T,), dtype=Y_tk.dtype)
        for i in range(nnz):
            t = col[i]
            f = edge_factors[row[i]]
            if f < factor[t]:
                factor[t] = f
        for t in range(b):
            output[t, k] = Y_tk[t, k] * factor[t]
    return output


def warm_start_jit():
    """
    A trivial function to warm-start all the Numba functions.
    Call this to prevent the JIT overhead of calling other functions
    when you actually need them.
    Here, we just call them with dummy data to do the JIT.
    """
    from numba.typed import List as NumbaList
    from utils.logging import as_info
    print(as_info("Warm-starting JIT path kernels"))
    rows = NumbaList([np.array([0, 1], dtype=np.int32), np.array([2, 3], dtype=np.int32)])
    cols = NumbaList([np.array([0, 0], dtype=np.int32), np.array([0, 1], dtype=np.int32)])
    beta = np.array([1, 2], dtype=np.int32)
    K, N, T = 2, 4, 2
    ones_e = cpu_zeros((N,)) + 1
    D_k = cpu_zeros((K,)) + 1
    Y_tk = cpu_zeros((T, K))
    Y_tk[0, :] = 1
    G_ktt = build_gram_nnz(rows, cols, T, ones_e)
    block_gram_matvec_nnz(G_ktt, Y_tk, beta, D_k)
    L_tk = linear_term_nnz(rows, cols, beta, T, ones_e, ones_e, D_k, 0.0)
    steps = estimate_lipschitz_nnz(G_ktt, beta, D_k, 2)
    initialize_splits_nnz(rows, cols, beta, T, ones_e)
    paths_to_edge_nnz(Y_tk, rows, cols, N, ones_e, D_k)
    paths_to_edge_mean_nnz(Y_tk, rows, cols, N, ones_e, D_k)
    total_flow_nnz(Y_tk, beta, D_k)
    assignment_delta_norm_squared_nnz(G_ktt, Y_tk, Y_tk, beta, D_k)
    mlu_dual_objective_term_nnz(rows, cols, beta, T, ones_e, ones_e, D_k)
    maxflow_dual_objective_term_nnz(rows, cols, beta, T, ones_e, ones_e, D_k, K)
    capacity_feasible_splits_nnz(Y_tk, rows, cols, beta, ones_e)
    unconverged = np.arange(K, dtype=np.int64)
    output = np.empty_like(Y_tk)
    for orthant in (False, True):
        projected_qp_step_nnz(G_ktt, Y_tk, Y_tk, L_tk, beta, D_k, 1 / steps, orthant, unconverged, output)



__all__ = [
    'build_gram_nnz',
    'block_gram_matvec_nnz',
    'linear_term_nnz',
    'estimate_lipschitz_nnz',
    'initialize_splits_nnz',
    'paths_to_edge_nnz',
    'paths_to_edge_mean_nnz',
    'total_flow_nnz',
    'assignment_delta_norm_squared_nnz',
    'mlu_dual_objective_term_nnz',
    'maxflow_dual_objective_term_nnz',
    'projected_qp_step_nnz',
    'capacity_feasible_splits_nnz',
    'warm_start_jit',
    'set_numba_thread_count_per_local_worker',
    'get_numba_thread_count_per_local_worker'
]