import time
import numpy as np
import networkx as nx
from typing import Optional, Tuple, Union
from array_utils import set_global_precision
from array_utils.cpu.types import *
from te.algorithms.communication import *
from te.algorithms.base import TEObjective
from topologies.utils import get_adjacency_null_space, get_graph_M_matrix, get_commodity_in_out_mask
from te.algorithms.sub_algorithms.edge_based_pgd import do_memory_efficient_pgd
from te.algorithms.sub_algorithms.lasso import sparse_range_lasso
from te.algorithms.sub_algorithms.feasible_assignment import get_feasible_flow_assignment
from te.algorithms.sub_algorithms.cycle_remover import remove_all_cycles
from .solver_params import EdgeBasedOnlineTEParameters


def remove_cycles_in_flow_units(
    graph: nx.DiGraph,
    assignments: CPUArray,
    capacities: Optional[CPUArray] = None
) -> CPUArray:
    """
    Remove cycles from an assignment given in solver units.

    With `ScaleWithCapacity`, switches work on `x_ek / c_e`. Cancelling a cycle
    subtracts the same amount from every edge on it, which only preserves flow
    conservation in real flow units. So we scale back up first, cancel, and
    scale down again.
    """
    if capacities is None:
        return remove_all_cycles(graph, assignments)
    scale = capacities[:, None]
    return remove_all_cycles(graph, assignments * scale) / scale


class DenseSolver:
    """
    The dense PGD solver for the case where no sparsity is needed. This recovers
    the true optimal solution when all paths can be used.
    The problem being solved here is described in section B.4 of the appendix.
    """
    def __init__(self,
        X_0: CPUArray,
        N: CPUArray,
        NNT: CPUArray,
        mask: BooleanCPUArray, 
        pgd_step: float, pgd_iters: int,
        optimality_tolerance: float,
        feasibility_tolerance: float
    ):
        """
        Create an instance of the dense PGD solver. See sections B.3 and B.4 of the
        appendix for how this solver works mathematically speaking.
        
        Arguments
        ---------
        X_0: np.ndarray
            Initial demand-feasible solution.
            We _expect_ that this is a least-squares solution.
        N: np.ndarray
            Kernel of the topology matrix, provided by the coordinator.
        NNT: np.ndarray
            The product `N @ N.T`, for simplicity given as input.
        mask: np.ndarray
            A boolean valued array that marks which edges flow into a
            source node and flow out of a destination node. These edges
            must be pushed to 0 to prevent demand leaks or loops.
        pgd_step: float
            PGD step size. Since `N` is orthonormal, the Lipschitz constant
            is always 1, thus this step size can always be chosen as 1 without
            any issues.
        pgd_iters: int
            Maximum number of switch-side iterations.
        optimality_tolerance: float
            Switch-side optimality tolerance (must be rather tight, like `1e-6`)
        feasibility_tolerance: float
            Switch-side feasibility tolerance (must also be rather right, like `1e-5`)
        """
        self._X_0: CPUArray = X_0
        self._X_ek: CPUArray = cpu_array(X_0)
        self._N = N
        self._NNT = NNT
        self._mask = mask
        self._lambda_ek = cpu_zeros(mask.shape)
        self._pgd_step = pgd_step
        self._pgd_iters = pgd_iters
        self._optimality_tolerance = optimality_tolerance
        self._feasibility_tolerance = feasibility_tolerance

    @property
    def X_ek(self) -> CPUArray:
        return self._X_ek

    @property
    def X_bar(self) -> CPUArray:
        return np.mean(self._X_ek, axis=1)

    def set_X_0(self, X_0: CPUArray):
        self._X_ek += (X_0 - self._X_0)
        self._X_0 = X_0
    
    def update(self, sharing_bias: CPUArray) -> CPUArray:
        assert self._X_0 is not None
        self._lambda_ek = do_memory_efficient_pgd(
            lambda_block=self._lambda_ek, 
            x_block=self._X_ek,
            nnt=self._NNT,
            bias=sharing_bias,
            step_size=self._pgd_step, 
            max_iter=self._pgd_iters,
            optimality_tolerance=self._optimality_tolerance,
            feasibility_tolerance=self._feasibility_tolerance
        )
        self._X_ek += self._NNT @ (self._lambda_ek - sharing_bias[:, None])
        return np.mean(self._X_ek, axis=1)


class SparseSolver:
    """
    The sparse shrinkage solver for the case where sparsity is needed.
    The problem being solved here is described in section B.5 of the appendix.
    """
    def __init__(
        self, X_0: CPUArray, NNT: CPUArray, mask: BooleanCPUArray, 
        admm_step: float, admm_iters: int, l1_threshold: float,
        optimality_tolerance: float,
        feasibility_tolerance: float
    ):
        """
        Create an instance of the dense PGD solver. See sections B.3 and B.4 of the
        appendix for how this solver works mathematically speaking.
        
        Arguments
        ---------
        X_0: np.ndarray
            Initial demand-feasible solution.
            We _expect_ that this is a least-squares solution.
        N: np.ndarray
            Kernel of the topology matrix, provided by the coordinator.
        NNT: np.ndarray
            The product `N @ N.T`, for simplicity given as input.
        mask: np.ndarray
            A boolean valued array that marks which edges flow into a
            source node and flow out of a destination node. These edges
            must be pushed to 0 to prevent demand leaks or loops.
        admm_step: float
            ADMM step size. This may require tuning, but a value of 1 works
            well enough in many cases.
        admm_step: int
            Maximum number of switch-side iterations.
        l1_threshold: float
            The coefficient of the L1 norm term. The higher this is, the more
            sparse the solution becomes. This requires tuning and too large of
            a value can quickly make the problem infeasible.
        optimality_tolerance: float
            Switch-side optimality tolerance (must be rather tight, like `1e-6`)
        feasibility_tolerance: float
            Switch-side feasibility tolerance (must also be rather right, like `1e-5`)
        """
        self._X_0 = X_0
        self._NNT = NNT
        self._mask = mask
        self._admm_step = admm_step
        self._admm_iters = admm_iters
        self._l1_threshold = l1_threshold
        self._X_ek = cpu_array(X_0)
        self._Z_ek = cpu_array(X_0)
        self._L_ek = cpu_zeros(X_0.shape)
        self._optimality_tolerance = optimality_tolerance
        self._feasibility_tolerance = feasibility_tolerance
    
    @property
    def X_ek(self) -> CPUArray:
        return self._Z_ek

    @property
    def X_bar(self) -> CPUArray:
        return np.mean(self._Z_ek, axis=1)

    def set_X_0(self, X_0: CPUArray):
        self._X_ek += (X_0 - self._X_0)
        self._X_0 = X_0

    def _get_current_C(self, sharing_bias: CPUArray) -> CPUArray:
        return self._X_ek - np.expand_dims(sharing_bias, axis=1)
    
    def update(self, sharing_bias: CPUArray) -> CPUArray:
        self._X_ek, self._Z_ek, self._L_ek = sparse_range_lasso(
            X_block=self._X_ek,
            Z_block=self._Z_ek,
            L_block=self._L_ek,
            X_block_0=self._X_0,
            NNT=self._NNT,
            C_block=self._get_current_C(sharing_bias),
            gamma=self._admm_step,
            epsilon=self._l1_threshold,
            max_iter=self._admm_iters,
            mask=self._mask,
            optimality_tolerance=self._optimality_tolerance
        )
        return np.mean(self._X_ek, axis=1)


class OnlineTEWorkerNode(DistributedSolverNodeBase):
    def __init__(self, params: DistributedSolverNodeParams):
        super().__init__(params)
        self._solver_params: Optional[EdgeBasedOnlineTEParameters] = None
        self._objective: Optional[TEObjective] = None
        self._ready: bool = False

        self._T: Optional[int] = None
        self._graph_M: Optional[CPUArray] = None
        self._NULL_M: Optional[CPUArray] = None
        self._NNT_M: Optional[CPUArray] = None
        self._MASK_M: Optional[BooleanCPUArray] = None
        self._PINV_CACHE: Optional[CPUArray] = None

        self._sharing_bias_cached: Optional[CPUArray] = None

        self._solver: Optional[Union[DenseSolver, SparseSolver]] = None
        self._total_routed_flow: Optional[float] = None
        assert issubclass(
            params.CommunicationBackendCLS, WorkerBackendBase)
        self.backend: WorkerBackendBase =\
            params.CommunicationBackendCLS[EdgeBasedOnlineTEParameters](
                params.RPCParams_, EdgeBasedOnlineTEParameters
            )
        self.backend.start()

    def initialize(self):
        self.backend.set_solver_parameters = self.set_solver_parameters
        self.backend.set_topology = self.set_topology
        self.backend.do_inner_loop_update = self.do_inner_loop_pgd_update
        self.backend.update_cached_values = self.update_cached_values
        self.backend.report_chunk = self.report_chunk
        self.backend.report_aggregate = self.report_aggregate
        self.backend.update_demands = self.update_demands
    
    def run(self):
        self.backend.wait()

    def set_solver_parameters(self,
        new_params: EdgeBasedOnlineTEParameters,
        num_workers: int,
        objective: TEObjective
    ):
        self._solver_params = new_params
        self._objective = objective
        self.number_of_workers = num_workers
        set_global_precision(precision=new_params.Precision)

    def _set_chunk_alignment(self, num_endpoints: int):
        self._K = num_endpoints * (num_endpoints - 1)
        assert self._K % self._backend.number_of_peers == 0
        self._CHUNK_LEN = self._K // self._backend.number_of_peers
        self._K_START = self.worker_id * self._CHUNK_LEN

    @property
    def _flow_scale(self) -> Optional[CPUArray]:
        """Per-edge factor from solver units back to flow units (`None` when unscaled)"""
        return self._capacities if self._solver_params.ScaleWithCapacity else None

    def set_topology(self, graph: nx.DiGraph):
        self.graph = graph
        self._graph_M = get_graph_M_matrix(
            graph,
            self._capacities if self._solver_params.ScaleWithCapacity else None
        )
        self._NULL_M = cpu_array(get_adjacency_null_space(self._graph_M))
        self._NNT_M = self._NULL_M @ self._NULL_M.T
        self._PINV_CACHE = get_feasible_flow_assignment(
            self._graph_M, self.assigned_commodity_start_id, self.assigned_commodity_end_id
        )
        self._PINV_CACHE = remove_cycles_in_flow_units(self._graph, self._PINV_CACHE, self._flow_scale)
        self._MASK_M = get_commodity_in_out_mask(
            graph, self.edge_indexing,
            commodity_id_start=self.assigned_commodity_start_id,
            commodity_id_end_exclusive=self.assigned_commodity_end_id
        )
        self._sharing_bias_cached = cpu_zeros((graph.number_of_edges(),))
        if self._solver_params.Beta is None:
            self._solver = DenseSolver(
                cpu_array(self._PINV_CACHE),
                self._NULL_M, self._NNT_M,
                self._MASK_M, 
                self._solver_params.Gamma,
                self._solver_params.SwitchMaxIterations,
                self._solver_params.SwitchOptimalityTolerance,
                self._solver_params.SwitchFeasibilityTolerance
            )
        else:
            self._solver = SparseSolver(
                cpu_array(self._PINV_CACHE),
                self._NNT_M,
                self._MASK_M,
                self._solver_params.Gamma,
                self._solver_params.SwitchMaxIterations,
                self._solver_params.Beta,
                self._solver_params.SwitchOptimalityTolerance,
                self._solver_params.SwitchFeasibilityTolerance
            )

    def do_inner_loop_pgd_update(self, epoch: int) -> Tuple[int, CPUArray, Optional[float]]:
        start = time.perf_counter_ns()
        means = self._solver.update(self._sharing_bias_cached)
        return (time.perf_counter_ns() - start) // 1000, means, None

    def update_cached_values(self, sharing_bias: CPUArray, sharing_dual: CPUArray):
        # TODO: Sharing dual in this setting is unncessary. Remove it later.
        self._sharing_bias_cached = sharing_bias
    
    def report_chunk(self) -> CPUArray:
        # Cycles are removed from the solver's own iterate (in place), as before
        assignments = self._solver.X_ek
        assignments[:] = remove_cycles_in_flow_units(self._graph, assignments, self._flow_scale)
        return assignments
    
    def report_aggregate(self) -> CPUArray:
        return np.sum(self._solver.X_ek, axis=1)

    def update_demands(self, demands: CPUArray) -> CPUArray:
        X_0 = demands * self._PINV_CACHE
        self._solver.set_X_0(X_0)
        return self._solver.X_bar

    def close(self):
        self.backend.close()