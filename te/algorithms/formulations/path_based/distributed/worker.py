import time
import numpy as np
import networkx as nx
from typing import Optional, Tuple, Dict, Any
from numba.typed import List as NumbaList
from array_utils import set_global_precision
from array_utils.cpu.types import *
from array_utils.cpu.wrapper import cpu_fill
from te.algorithms.communication import *
from te.algorithms.base import TEObjective
from te.algorithms.sub_algorithms.path_based_pgd import PaddedPathBatch, do_path_based_nesterov_pgd
from te.path_providers import *
from te.path_providers.sparse_ops import warm_start_jit
from utils.logging import as_warning
from .solver_params import PathBasedOnlineTEParameters, WorkerUpdateDataKeys


class PathBasedPGDSolver:
    """
    The path-based PGD solver. Uses sparse matrix operations via Numba
    to speed up calculations with the `alpha_k` matrix.
    See section C.1 of the appendix for the mathematical description
    of this solver.
    """
    def __init__(self,
        demands: CPUArray,
        path_batch: PaddedPathBatch,
        pgd_step: float,
        pgd_iters: int,
        capacities: CPUArray,
        objective: TEObjective,
        total_numbar_of_commodities: int,
        optimality_tolerance: float = 1e-4
    ):
        """
        Create an instance of the path-based PGD solver.

        Argumetns
        ---------
        demands: np.ndarray
            The current demands sensed from the network
        path_batch: PaddedPathBatch
            Instance of `PaddedPathBatch` for sparse matrix operations
        pgd_step: float
            PGD step size. When `AdjustGamma` is set to True on the solver
            parameters, we automatically calculate the Lipschitz constants
            for the PGD solve. For this particular setting, this parameter
            can be safely passed as just 1.
        pgd_iters: int
            Maximum number of switch-side iterations.
        capacities: np.ndarray
            The capacity vector of the topology
        objective: TEObjective
            The objective type. The MLU and Max-Flow path-based solvers
            defer significanty in implementation
        total_numbar_of_commodities: int
            Total number of commodities across the whole network. Needed
            for the normalization factor of Max-Flow objective
        optimality_tolerance: float
            Switch-side optimality tolerance (must be rather tight, like `1e-4`)
        """
        self._paths = path_batch
        self._demands: CPUArray = cpu_array(demands)
        self._pgd_iters = pgd_iters
        self._capacities = cpu_array(capacities)
        self._objective = objective
        self._optimality_tolerance = optimality_tolerance

        self._pgd_step_0 = pgd_step
        self._total_numbar_of_commodities = total_numbar_of_commodities
        self._N = path_batch.num_edges
        self._Y_tk = cpu_zeros((path_batch.num_paths,))
        self._Y_tk_feasible: Optional[CPUArray] = None
        self._initialize_splits()
        self._Y_tk_old = cpu_array(self._Y_tk)
        self._update_step_sizes()
    
    def _initialize_splits(self):
        self._Y_tk = self._paths.initialize_splits(self._capacities, self._objective)

    def _update_step_sizes(self):
        self._pgd_steps = cpu_array(
            self._pgd_step_0 / self._paths.estimate_lipschitz(self._demands)
        )

    @property
    def X_ek(self) -> CPUArray:
        return self._paths.paths_to_edge(self.Y_tk, self._demands)

    @property
    def X_bar(self) -> CPUArray:
        return self._paths.paths_to_edge_mean(self._Y_tk, self._demands)

    @property
    def Y_tk(self) -> CPUArray:
        match self._objective:
            case TEObjective.MAX_FLOW:
                if self._Y_tk_feasible is not None:
                    return self._Y_tk_feasible
                return self._Y_tk
            case _: return self._Y_tk

    def total_flow(self, load_factor: Optional[CPUArray]) -> float:
        if load_factor is not None:
            self._Y_tk_feasible = self._paths.capacity_feasible_splits(self._Y_tk_old, load_factor)
            return self._paths.total_flow(
                self._Y_tk_feasible,
                self._demands
            )
        return self._paths.total_flow(self._Y_tk, self._demands)

    @property
    def norm_F_delta_X(self) -> float:
        return self._paths.assignment_delta_norm_squared(
            current_splits=self._Y_tk,
            previous_splits=self._Y_tk_old,
            demands=self._demands
        )

    def dual_objective_term(self, edge_duals: CPUArray) -> float:
        return self._paths.dual_objective_term(
            edge_duals=edge_duals,
            demands=self._demands,
            objective=self._objective,
            total_num_commodities=self._total_numbar_of_commodities
        )

    def set_demands(self, demands: CPUArray):
        self._demands = cpu_array(demands)
        self._update_step_sizes()
    
    def update(self, sharing_bias: CPUArray, sharing_rho: float) -> CPUArray:
        sharing_bias = cpu_array(sharing_bias)
        match self._objective:
            case TEObjective.MLU:
                orthant = False
                linear_term = self._paths.linear_term(sharing_bias, self._demands)
            case TEObjective.MAX_FLOW:
                orthant = True
                linear_term = self._paths.linear_term(
                    sharing_bias,
                    self._demands,
                    maxflow_shift=1 / (sharing_rho*self._total_numbar_of_commodities)
                )
            case _: raise NotImplementedError
        self._Y_tk = do_path_based_nesterov_pgd(
            y_block=self._Y_tk,
            y_block_old=self._Y_tk_old,
            path_batch=self._paths,
            linear_term=linear_term,
            demand_block=self._demands,
            step_sizes=self._pgd_steps,
            n_iter=self._pgd_iters,
            optimality_tolerance=self._optimality_tolerance,
            orthant=orthant
        )
        return self._paths.paths_to_edge_mean(self._Y_tk, self._demands)

    def update_Y_tk_old(self):
        np.copyto(self._Y_tk_old, self._Y_tk)


class OnlineTEWorkerNode(DistributedSolverNodeBase):
    def __init__(self, params: DistributedSolverNodeParams):
        super().__init__(params)
        self._solver_params: Optional[PathBasedOnlineTEParameters] = None
        self._objective: Optional[TEObjective] = None
        self._ready: bool = False

        self._T: Optional[int] = None
        self._alpha_shape: Optional[Tuple[int, int, int]] = None
        self._alpha_rows_chunk: Optional[NumbaList[IntegerCPUArray]] = None
        self._alpha_cols_chunk: Optional[NumbaList[IntegerCPUArray]] = None
        self._beta_k_chunk: Optional[IntegerCPUArray] = None

        self._sharing_bias_cached: Optional[CPUArray] = None
        self._edge_duals_cached: Optional[CPUArray] = None

        self._pgd_solver: Optional[PathBasedPGDSolver] = None

        assert issubclass(
            params.CommunicationBackendCLS, WorkerBackendBase)
        self.backend: WorkerBackendBase =\
            params.CommunicationBackendCLS[PathBasedOnlineTEParameters](
                rpc_params=params.RPCParams_,
                solver_params_cls=PathBasedOnlineTEParameters
            )
        self.backend.start()

    def initialize(self):
        self.backend.set_solver_parameters = self.set_solver_parameters
        self.backend.set_topology = self.set_topology
        self.backend.do_inner_loop_update = self.do_inner_loop_pgd_update
        self.backend.update_cached_values = self.update_cached_values
        self.backend.report_chunk = self.report_chunk
        self.backend.report_splits = self.report_splits
        self.backend.update_demands = self.update_demands
        self.backend.do_nested_update = self.do_nested_update
    
    def run(self):
        self.backend.wait()

    def set_solver_parameters(self,
        new_params: PathBasedOnlineTEParameters,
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

    def _get_local_path_file_name(self) -> Optional[str]:
        """
        An annoying thing with this setting is that we may have to
        regenerate path files for different number of worker nodes.
        We have to do this since the number of commodities assigned
        to a worker (and hence available paths) change depending on
        the number of workers.
        To make subsequent runs easier, the path file name used shall
        be:
        ```
        <Coordinator Path File Name Without Extension>_<worker_id>_<_CHUNK_LEN>.pkl
        ```
        """
        coordinator_path_file = self._solver_params.PathFile
        if coordinator_path_file is not None:
            name, ext = coordinator_path_file.split('.', maxsplit=1)
            return f'{name}_{self.worker_id}_{self.assigned_commodity_count}.{ext}'

    def _create_local_path_object(self):
        self._path_object = build_provider(
            T=self._solver_params.NumberOfPathsPerCommodity,
            graph=self._graph,
            # TODO: The scheme may have to be a solver parameter ...
            per_commodity_provider=get_scheme(),
            edge_indexing=self._indexing,
            commodity_id_start=self.assigned_commodity_start_id,
            commodity_id_end=self.assigned_commodity_end_id
        )

    def set_topology(self, graph: nx.DiGraph):
        self.graph = graph
        path = self._get_local_path_file_name()
        if path is None:
            # We were not given any path file, just build it
            self._create_local_path_object()
        else:
            # We have a path file, try to load it
            try:
                self._path_object = PathProvider.load(path)
                K, N, _ = self._path_object.shape
                assert K == self.assigned_commodity_count,\
                    'Commodity count does not match! This is the wrong path file!'
                assert N == self._graph.number_of_edges(),\
                    'Number of edges do not match! This is the wrong path file!'
            except FileNotFoundError:
                # This path file does not exist. For now, our policy is to
                # build and store it locally, as it makes experiments easy.
                print(as_warning(f'Path file {path} does not exist. Will make one.'))
                self._create_local_path_object()
                # Save it for future use!
                self._path_object.save(path)
        
        # Precision is known by now; keep JIT/cache loading out of the first solve
        warm_start_jit()
        # Build the path object
        path_batch = PaddedPathBatch.from_path_provider(
            provider=self._path_object,
            capacities=self._capacities,
            scale_with_capacity=True
        )
        # Initialize the bias and edge prices to 0
        self._sharing_bias_cached = cpu_zeros((graph.number_of_edges(),))
        self._edge_duals_cached = cpu_zeros((graph.number_of_edges(),))
        # Create the PGD solver object
        self._pgd_solver = PathBasedPGDSolver(
            demands=cpu_fill((self.assigned_commodity_count,), 1),
            path_batch=path_batch,
            pgd_step=self._solver_params.Gamma,
            pgd_iters=self._solver_params.SwitchMaxIterations,
            capacities=self._capacities,
            objective=self._objective,
            optimality_tolerance=self._solver_params.SwitchOptimalityTolerance,
            total_numbar_of_commodities=self.total_commodity_count,
        )

    def do_inner_loop_pgd_update(self, epoch: int) -> Tuple[int, CPUArray, Dict[str, Any]]:
        start = time.perf_counter_ns()
        mean = self._pgd_solver.update(self._sharing_bias_cached)
        data = {
            WorkerUpdateDataKeys.TOTAL_FLOW:
                self._pgd_solver.total_flow,
            WorkerUpdateDataKeys.DUAL_OBJECTIVE_TERM:
                self._pgd_solver.dual_objective_term(self._edge_duals_cached)
        }
        return (time.perf_counter_ns() - start) // 1000, mean, data

    def do_nested_update(
        self,
        sharing_bias: CPUArray,
        edge_dual: CPUArray,
        sharing_rho: float,
        load_factor: Optional[CPUArray]
    ) -> Tuple[int, CPUArray, Dict[str, Any]]:
        start = time.perf_counter_ns()
        # X-step
        PGD = self._pgd_solver
        mean = PGD.update(sharing_bias, sharing_rho)
        norm_F_delta_X = PGD.norm_F_delta_X
        dual_objective = PGD.dual_objective_term(edge_dual)
        PGD.update_Y_tk_old()
        data = {
            WorkerUpdateDataKeys.NORM_F_DELTA_X: norm_F_delta_X,
            WorkerUpdateDataKeys.DUAL_OBJECTIVE_TERM: dual_objective
        }
        if self._objective == TEObjective.MAX_FLOW:
            data[WorkerUpdateDataKeys.TOTAL_FLOW] = PGD.total_flow(load_factor)
        return (time.perf_counter_ns() - start) // 1000, mean, data
    
    def update_cached_values(self, sharing_bias: CPUArray, edge_duals: CPUArray):
        self._sharing_bias_cached = sharing_bias
        self._edge_duals_cached = edge_duals
    
    def report_chunk(self) -> CPUArray:
        return self._pgd_solver.X_ek

    def report_splits(self) -> CPUArray:
        return self._pgd_solver.Y_tk
    
    def report_aggregate(self) -> CPUArray:
        raise ValueError("This should NOT be used!")

    def update_demands(self, demands: CPUArray) -> CPUArray:
        self._pgd_solver.set_demands(demands)
        return self._pgd_solver.X_bar

    def close(self):
        self.backend.close()
