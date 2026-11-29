import time
import numpy as np
import asyncio.exceptions
from typing import Optional, Tuple
from te.algorithms.base import *
from te.traffic_models.base import traffic_to_demands
from utils.exceptions import SolutionInterrupted
from utils.logging import as_info, as_success, as_warning, as_fail, TQDMTimer, TQDMSpinner
from array_utils import set_global_precision
from array_utils.cpu.types import *
from te.algorithms.sub_algorithms.admm import DistributedSharingWrapper, AdaptiveStepSizeParams
from te.algorithms.communication import *
from te.algorithms.sub_algorithms.capacity_qp import CapacityQP, CapacityQPMode
from .solver_params import PathBasedOnlineTEParameters, WorkerUpdateDataKeys
from te.algorithms.formulations.path_based.solutions import PathBasedSolution


class OnlineTECoordinator(TELP[PathBasedOnlineTEParameters], DistributedSolverNodeBase):
    def __init__(
        self, 
        problem_description: TEProblemDescription,
        solver_params: PathBasedOnlineTEParameters,
        node_params: DistributedSolverNodeParams
    ) -> None:
        super().__init__(
            problem_description=problem_description,
            solver_params=solver_params,
            node_params=node_params
        )
        # MLU backend solver
        self._mlu_solver = CapacityQP(
            mode=CapacityQPMode.SHARING,
            rho=solver_params.Rho,
            num_edges=self.num_edges,
            num_commodities=self.number_of_commodities,
            feasibility_tolerance=self.feasibility_tolerance,
            objective=self.objective,
            beta=0
        )
        # Outer ADMM
        self._sharing_wrapper: Optional[DistributedSharingWrapper] = None
        # Splits for solution reporting
        self._splits: Optional[CPUArray] = None
        self._solution_cls = PathBasedSolution
        # Communication backend
        self.backend: CoordinatorBackendBase = \
            node_params.CommunicationBackendCLS[PathBasedOnlineTEParameters](
                rpc_params=node_params.RPCParams_,
                solver_params_cls=PathBasedOnlineTEParameters
            )
        # self.backend.register_signal_handler()
        self.backend.start()
        # These we call right now, as opposed to doing them under `initialize`
        set_global_precision(self._solver_params.Precision)
        # Housekeeping
        self._total_flow = 0
        self._primal_objective = 0
        self._dual_objective = 0
        self._load_factor = cpu_zeros((self.num_edges,))
        # Since this a path-based solver
        self._skip_loop_check = True
        # Wait for workers then initialize your state
        self.initialize()
    
    def initialize(self):
        print(as_info("Waiting for workers to become reachable"))
        counter = 0
        while self.backend.is_alive and len(unreachables := self.are_all_workers_reachable()) > 0:
            time.sleep(1)
            counter += 1
            if counter >= 5:
                print(as_warning(f"Unreachable Nodes: {unreachables}"))
                counter = 0
        if not self.backend.is_alive:
            raise SolutionInterrupted
        print(as_success("All worker nodes are reachable"))

        # Initialize the algorithm
        self.backend.initialize_worker_nodes(
            self._solver_params,
            self._graph,
            self.objective
        )
        # Finalize all controller states
        self._initialize_variables_and_residuals()

    @property
    def alg_name(self) -> str:
        return 'Path Based OnlineTE'

    @property
    def current_objective(self) -> float:
        return self._primal_objective

    @property
    def splits(self) -> CPUArray:
        return self._splits

    def _make_variables(self):
        pass    
    def _add_constraints(self):
        pass
    def _add_objective(self):
        pass

    def _initialize_variables_and_residuals(self):
        # Build the capacity QP
        self._mlu_solver.build()
        # Initialize the consensus wrapper
        self._sharing_wrapper = DistributedSharingWrapper(
            (self.number_of_edges, self.number_of_commodities),
            self._solver_params.Rho,
            AdaptiveStepSizeParams(
                infeasibility_bound=5,
                multiplicative_factor=2,
                strike_count=3
            )
        )

    def _get_Z_value(self) -> CPUArray:
        return self._mlu_solver.current_Z
    
    def _set_X_ek(self):
        self._X_ek = self.backend.get_X_ek() * self._capacities[:, None]
        if self.problem_description.eval_params.solution_dir is not None:
            self._splits = self.backend.get_Y_tk()

    def _set_load_factor(self, total_flow: CPUArray):
        self._load_factor.fill(0)
        np.divide(1, total_flow, where=total_flow > 0, out=self._load_factor)
        np.clip(self._load_factor, a_min=0, a_max=1, out=self._load_factor)
    
    def _do_coordinator_update(self):
        MLU = self._mlu_solver
        SHARING = self._sharing_wrapper
        # Update `Z_bar`
        MLU.update_F_m(
            SHARING.get_Z_step_bias(),
            SHARING.step_size
        )
        # Z-step and its update
        MLU.solve()
        SHARING.record_mean_Z_update(next_Z_mean=MLU.current_Z)
        # Dual update and round finalization
        SHARING.update_dual_var()
        SHARING.finalize_round()
        # Set primal objective
        match self.objective:
            case TEObjective.MLU:
                total_assignment = self.number_of_commodities * SHARING.X_mean
                self._primal_objective = float(np.max(total_assignment))
            case TEObjective.MAX_FLOW:
                self._primal_objective = -self._total_flow / self.number_of_commodities
            case _: raise NotImplementedError

    def _do_network_update(self):
        SHARING = self._sharing_wrapper
        _, X_bar, data = self.backend.do_nested_network_update(
            sharing_bias=SHARING.get_X_step_bias(),
            edge_dual=SHARING.unscaled_dual_var,
            sharing_rho=SHARING.step_size,
            load_factor=self._load_factor
        )
        self._total_flow = data[WorkerUpdateDataKeys.TOTAL_FLOW]
        SHARING.record_mean_X_update(
            next_X_mean=X_bar,
            delta_X_frobenius=data[WorkerUpdateDataKeys.NORM_F_DELTA_X]
        )
        self._set_load_factor(X_bar * self.number_of_commodities)
        match self.objective:
            case TEObjective.MLU:
                self._dual_objective = data[WorkerUpdateDataKeys.DUAL_OBJECTIVE_TERM]
            case TEObjective.MAX_FLOW:
                self._dual_objective = - data[WorkerUpdateDataKeys.DUAL_OBJECTIVE_TERM] - np.sum(SHARING.unscaled_dual_var)
            case _: raise NotImplementedError

    def _is_converged(self, gap: float) -> bool:
        """
        For MLU, every split is feasible, so the gap alone certifies the
        objective. For Max-Flow, the routed flow comes from the X iterate,
        which may exceed capacity, so the (relative) ADMM residuals must
        also be small.
        """
        if not gap < self.optimality_tolerance:
            return False
        if self.objective == TEObjective.MAX_FLOW:
            SHARING = self._sharing_wrapper
            return SHARING.is_primal_feasible(0, self.feasibility_tolerance) and \
                SHARING.is_dual_feasible(0, self.optimality_tolerance)
        return True

    def _get_progress_postfix(self, val: float, gap: float, step: float) -> dict:
        return {
            'Obj. Val.': f'{val:.4f}',
            'Obj. Gap': f'{gap*100:.2f}%',
            'ADMM Penalty.': f'{step:.2f}'
        }

    def close(self):
        self.backend.close()

    def _single_solve_step(self) -> Tuple[float, float, float]:
        # X-step
        self._do_network_update()
        # Z-step
        self._do_coordinator_update()
        # Check objective gap
        p = self._primal_objective
        d = self._dual_objective
        if p != 0:
            gap = abs(d - p) / abs(p)
        else:
            gap = np.inf
        return p, gap, self._sharing_wrapper.step_size

    def _cold_start(self) -> bool:
        with TQDMSpinner('Cold Start.') as progress_bar:
            while self.backend.is_alive:
                val, gap, step = self._single_solve_step()
                progress_bar.set_postfix(self._get_progress_postfix(val, gap, step))
                self._tracer.execute_callbacks(self, SolverCallbackType.PostIteration)
                if (self._is_converged(gap) and progress_bar._pbar.n > 1):
                    return True
                progress_bar.update()
        return False

    def _warm_start(self) -> bool:
        with TQDMTimer(timeout=self._solver_params.Timeout, desc="Warm Start.") as progress_bar:
            # self._sharing_wrapper.reset()
            while self.backend.is_alive and progress_bar.update():
                val, gap, step = self._single_solve_step()
                progress_bar.set_postfix(self._get_progress_postfix(val, gap, step))
                self._tracer.execute_callbacks(self, SolverCallbackType.PostIteration)
                if (self._is_converged(gap) and progress_bar.counter > 1):
                    return True
        return not progress_bar.timed_out

    def _solve_for_tm(self, tm: np.ndarray):
        try:
            if self.first_solve:
                if self._cold_start():
                    print(as_success('Cold start finished!'))
                else:
                    print((as_fail('Cold start failed or interrupted!')))
            else:
                if self._warm_start():
                    print(as_success('Warm start finished!'))
                else:
                    print((as_warning('Timeout on warm start!')))
            if not self._problem_description.eval_params.skip_checks:
                self._set_X_ek()
        except SolutionInterrupted:
            if not self._problem_description.eval_params.skip_checks:
                self._set_X_ek()
        except asyncio.exceptions.CancelledError:
            pass

    def run(self):
        self.solve()

    def _update_constraits(self, tm: np.ndarray):
        demands = cpu_array(traffic_to_demands(tm))
        # First, update demands so that nodes can set X_0
        # Nodes will return `X_bar` which is `sharing_mean_1`
        X_bar = self.backend.update_demands(demands)

        if self._first_solve:
            # On initialization, we are seeing all of this for the first
            # time, so we should initialize the outer ADMM wrapper
            self._sharing_wrapper.initialize(X_bar)
        else:
            # On subsequent iterations, only record an X-update
            self._sharing_wrapper.refresh_mean_X(X_bar)

        # Reset the barrier
        self.backend.reset_barrier()

    def _update_objective(self, tm: np.ndarray):
        pass
