import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from numba.typed import List as NumbaList
from array_utils.cpu.types import *
from te.algorithms.base import TEObjective
from te.path_providers.sparse_ops import *
from te.path_providers import PathProvider


@dataclass(frozen=True)
class PaddedPathBatch:
    """
    Zero-padded `(T, K)` representation of a worker's assigned paths.
    We use this to simplify the worker code so it looks less ugly. It
    also provides the welcome benefit of hiding the sparse operation calls
    (i.e. the `*_nnz` calls from `sparse_ops`) from the worker node so that
    if at some point we want to use a different backend other than Numba, we
    don't have to rewrite every worker!

    Note To SIGCOMM AE
    ------------------
    This addition is new, and it did not exist in the original OnlineTE submission
    as it was used for SIGCOMM. The changes to the code here are purely in terms
    of refactoring and readability and this unit provides no extra functionalities,
    nor does it optimize anything from the backends inherited from `sparse_ops`.
    """

    num_edges: int
    T: int
    rows: List[np.ndarray]
    cols: List[np.ndarray]
    beta: np.ndarray
    gram: np.ndarray
    edge_scale: np.ndarray
    kernel_threads: int

    @property
    def dtype(self) -> np.dtype:
        return self.gram.dtype

    @property
    def num_commodities(self) -> int:
        return len(self.beta)

    @property
    def num_paths(self) -> int:
        return int(np.sum(self.beta, dtype=np.int64))

    @property
    def path_counts(self) -> np.ndarray:
        return self.beta

    @property
    def split_shape(self) -> Tuple[int, int]:
        """Shape of padded path splits, `(T, K)`."""
        return (self.T, self.num_commodities)

    @classmethod
    def from_path_provider(
        cls,
        provider: PathProvider,
        capacities: np.ndarray,
        scale_with_capacity: bool
    ) -> "PaddedPathBatch":
        """Build a padded path batch (and its padded Gram) from a `PathProvider`."""
        commodity_count, num_edges, T = provider.shape
        betas = np.ascontiguousarray(provider.beta, dtype=np.int32)
        rows = NumbaList()
        cols = NumbaList()
        for k in range(commodity_count):
            commodity_rows = np.ascontiguousarray(provider.rows[k], dtype=np.int32)
            commodity_cols = np.ascontiguousarray(provider.cols[k], dtype=np.int32)
            rows.append(commodity_rows)
            cols.append(commodity_cols)

        if scale_with_capacity:
            edge_scale = np.reciprocal(capacities)
        else:
            edge_scale = np.ones(num_edges, dtype=capacities.dtype)
        edge_scale = np.ascontiguousarray(edge_scale)
        gram = build_gram_nnz(rows, cols, T, edge_scale)
        return cls(
            num_edges=num_edges,
            T=T,
            rows=rows,
            cols=cols,
            beta=betas,
            gram=gram,
            edge_scale=edge_scale,
            kernel_threads=get_numba_thread_count_per_local_worker(),
        )

    def linear_term(
        self,
        sharing_bias: np.ndarray,
        demands: np.ndarray,
        maxflow_shift: float = 0.0,
    ) -> np.ndarray:
        """
        Generate a linear term, a vector for each commodity that
        is defined as
        ```
        -maxflow_shift + d_k . (alpha^{(k)}^T sharing_bias) .* edge_scale
        ```
        """
        return linear_term_nnz(
            self.rows, self.cols, self.beta, self.T, self.edge_scale,
            sharing_bias, demands, maxflow_shift,
        )

    def block_gram_matvec(self, values: np.ndarray, demands: np.ndarray) -> np.ndarray:
        return block_gram_matvec_nnz(self.gram, values, self.beta, demands)

    def projected_qp_step(
        self,
        z: np.ndarray,
        y_old: np.ndarray,
        linear: np.ndarray,
        demands: np.ndarray,
        step_sizes: np.ndarray,
        orthant: bool,
        unconverged: np.ndarray,
        output: np.ndarray,
    ) -> np.ndarray:
        """
        A full projected QP step with a Frank-Wolfe gap certificate. If there are
        numerical problems, it will just raise an error.
        See `do_path_based_nesterov_pgd` for a full description of the arguments.
        """
        relative_gaps = projected_qp_step_nnz(
            self.gram, z, y_old, linear, self.beta, demands, step_sizes,
            orthant, unconverged, output,
        )
        if not np.all(np.isfinite(relative_gaps[unconverged])):
            raise FloatingPointError("Projected QP step produced a non-finite Wolfe gap")
        return relative_gaps

    def estimate_lipschitz(
        self, demands: np.ndarray, iterations: int = 20,
    ) -> np.ndarray:
        """Estimate the dominant eigenvalue of the Gram matrix to set the PGD step sizes."""
        return estimate_lipschitz_nnz(self.gram, self.beta, demands, iterations)

    def initialize_splits(self, capacities: np.ndarray, objective: TEObjective) -> np.ndarray:
        """
        Initialize the path-based splits for each objective.

        Schemes
        -------
        - MLU:
            Start with all demands satisfied (i.e. splits sum to one), then handle congestion.
            Currently, the initial solution sets the splits in proportion to the capacity of
            the path.
        - MAX_FLOW:
            Just start from 0.
        """
        match objective:
            case TEObjective.MLU:
                # 
                output = initialize_splits_nnz(self.rows, self.cols, self.beta, self.T, capacities)
            case TEObjective.MAX_FLOW:
                # Just start from 0
                output = np.zeros(self.split_shape, dtype=self.dtype)
            case _: raise NotImplementedError
        return output

    def paths_to_edge(self, splits: np.ndarray, demands: np.ndarray) -> np.ndarray:
        """
        Converts a path-based assignment into an edge-based assignment.
        This call _WILL_ eat your memory! Be careful when you use it.
        """
        return paths_to_edge_nnz(splits, self.rows, self.cols, self.num_edges, self.edge_scale, demands)

    def paths_to_edge_mean(self, splits: np.ndarray, demands: np.ndarray) -> np.ndarray:
        """
        Derive the mean aggregate flow over each edge from the path-based
        assignment only.
        """
        return paths_to_edge_mean_nnz(splits, self.rows, self.cols, self.num_edges, self.edge_scale, demands)

    def total_flow(self, splits: np.ndarray, demands: np.ndarray) -> float:
        """
        Derive the total routed flow from the current path-based assignment.

        Important Note
        --------------
        The total flow reported here is only a valid bound on the primal objective
        of Max-Flow, if and only if `splits` is capacity feasible for the current
        value of `demands`.

        Intermediate ADMM iterates can (and do) violate capacity constraint until
        the objective gap closes significantly (usually below 5 percent). As such,
        it is important to make sure that `splits` is capacity feasible if this
        number is supposed to serve as a primal objective bound.

        If only the capacity constraint is infeasible (which is usually the case
        for us), then a capacity feasible allocation can be created by calling
        `capacity_feasible_splits`.
        """
        return float(total_flow_nnz(splits, self.beta, demands))

    def assignment_delta_norm_squared(
        self,
        current_splits: np.ndarray,
        previous_splits: np.ndarray,
        demands: np.ndarray,
    ) -> float:
        """Return the local squared Frobenius norm of an assignment update."""
        return float(assignment_delta_norm_squared_nnz(
            self.gram, current_splits, previous_splits, self.beta, demands
        ))

    def dual_objective_term(
        self,
        edge_duals: np.ndarray,
        demands: np.ndarray,
        objective: TEObjective,
        total_num_commodities: int
    ) -> float:
        """Return this batch's path-minimization term in the dual objective."""
        match objective:
            case TEObjective.MLU:
                return float(mlu_dual_objective_term_nnz(
                    self.rows, self.cols, self.beta, self.T, self.edge_scale, edge_duals, demands,
                ))
            case TEObjective.MAX_FLOW:
                return float(maxflow_dual_objective_term_nnz(
                    self.rows, self.cols, self.beta, self.T, self.edge_scale, edge_duals, demands,
                    total_num_commodities,
                ))
            case _: raise NotImplementedError

    def capacity_feasible_splits(
        self, values: np.ndarray, edge_factors: np.ndarray,
    ) -> np.ndarray:
        """
        Return a fresh solution scaled by the minimum factor on each path.
        Here, edge_factors is less than one on overloaded edges and one on uncongested
        edges. This creates a feasible solution from the current iterate.
        """
        return capacity_feasible_splits_nnz(values, self.rows, self.cols, self.beta, edge_factors)


def do_path_based_nesterov_pgd(
    y_block: CPUArray,
    y_block_old: CPUArray,
    path_batch: PaddedPathBatch,
    linear_term: CPUArray,
    demand_block: CPUArray,
    step_sizes: CPUArray,
    n_iter: int,
    orthant: bool,
    optimality_tolerance: float,
) -> CPUArray:
    """
    A refactor of the old `do_path_based_nesterov_pgd`, with a bit less of an
    argument clutter.

    Arguments
    ---------
    y_block: np.ndarray
        Current routed ratio of demands for each commodity per-path.
    y_block_old: np.ndarray
        The value of `y_block` in the _previous_ iteration. This is needed for both
        the Nesterov acceleration part _and_ the Sharing formulation of ADMM.
    path_batch: PaddedPathBatch
        Instance of `PaddedPathBatch`. This holds all the information we need about
        how paths interact for the current set of commodities. If paths change, this
        is the only input that we should update.
    linear_term: np.ndarray
        A linear term that appears in the QP formulation. This is the only part that
        is fundamentally different between MLU and Max-Flow iterations, aside from
        the feasibility set.
    demand_block: np.ndarray
        Current demands for each commodity, reported switch-side.
    step_sizes: np.ndarray
        Per-commodity PGD step sizes. The step size depends on the number of available
        paths (roughly speaking, if we have more paths, the step size needs to be smaller
        as any unit of increase in routed demand will cause more congestion).
    n_iter: int
        Maximum number of PGD step sizes.
    orthant: bool
        If `True`, routed ratios for each path can sum up to less than or equal to 1 (the
        case for Max-Flow), otherwise, they must strictly sum to 1 (the MLU case).
    optimality_tolerance: float
        The minimum relative objective gap to stop iterations.
    
    Returns
    -------
    Updated traffic splits per commodity, per path.
    """
    t = cpu_cast_float(1.0)
    current = np.copy(y_block)
    candidate = np.empty_like(current)
    z_block = np.copy(current)
    next_z = np.empty_like(current)
    unconverged = np.arange(path_batch.num_commodities, dtype=np.int64)

    for _ in range(n_iter):
        relative_gaps = path_batch.projected_qp_step(
            z=z_block,
            y_old=y_block_old,
            linear=linear_term,
            demands=demand_block,
            step_sizes=step_sizes,
            orthant=orthant,
            unconverged=unconverged,
            output=candidate,
        )
        still_unconverged = relative_gaps[unconverged] > optimality_tolerance
        converged = unconverged[~still_unconverged]
        unconverged = unconverged[still_unconverged]
        if len(unconverged) == 0:
            return candidate
        current[:, converged] = candidate[:, converged]
        t_acc = cpu_cast_float(0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t)))
        np.subtract(candidate, current, out=next_z)
        next_z *= cpu_cast_float((t - 1.0) / t_acc)
        next_z += candidate

        current, candidate = candidate, current
        z_block, next_z = next_z, z_block
        t = t_acc
    return current
