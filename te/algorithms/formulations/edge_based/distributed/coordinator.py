import time
import numpy as np
import asyncio.exceptions
from typing import Optional
from te.algorithms.base import *
from te.traffic_models.base import traffic_to_demands
from topologies.utils import get_graph_null_space_basis
from utils.exceptions import SolutionInterrupted
from utils.logging import as_info, as_success, as_warning, ShortTQDM, TQDMSpinner
from array_utils import set_global_precision
from array_utils.cpu.types import *
from te.algorithms.sub_algorithms.admm import VectorConsensusWrapper, AdaptiveStepSizeParams
from te.algorithms.communication import *
from .solver_params import EdgeBasedOnlineTEParameters
from te.algorithms.sub_algorithms.capacity_qp import CapacityQP, CapacityQPMode
from te.algorithms.formulations.edge_based.solutions import EdgeBasedSolution


class OnlineTECoordinator(TELP[EdgeBasedOnlineTEParameters], DistributedSolverNodeBase):
    def __init__(
        self, 
        problem_description: TEProblemDescription,
        solver_params: EdgeBasedOnlineTEParameters,
        node_params: DistributedSolverNodeParams
    ) -> None:
        super().__init__(
            problem_description=problem_description,
            solver_params=solver_params,
            node_params=node_params
        )
        self._NULL_M: Optional[CPUArray] = None
        "Orthogonal kernel of the topology matrix"
        self._T: Optional[int] = None
        "Kernel size of the topology matrix"
        self._mlu_solver = CapacityQP(
            mode=CapacityQPMode.CONSENSUS,
            rho=solver_params.Rho,
            num_edges=self.num_edges,
            num_commodities=self.number_of_commodities,
            feasibility_tolerance=self.feasibility_tolerance,
            optimality_tolerance=min(1e-4, 1e-2 * self.optimality_tolerance),
            objective=self.objective,
            capacities=
                None if solver_params.ScaleWithCapacity
                else self.capacities,
            alpha=
                1 if self._solver_params.ScaleWithCapacity
                else np.linalg.norm(self._capacities)**2 / np.sqrt(self.num_edges),
            beta=0
        )
        "The coordinator-side MLU solver which implements the `Z`-step update of ADMM"
        self._X_ek_sum_e: Optional[CPUArray] = None
        "Total flow over each edge"
        self._outer_admm_wrapper: Optional[VectorConsensusWrapper] = None
        "Outer ADMM consensus wrapper"
        self._sharing_mean_1: Optional[CPUArray] = None
        "This is the mean of `X` as defined in the appendix"
        self._sharing_mean_2: Optional[CPUArray] = None
        "This is the mean of `P` as defined in the appendix"
        self._sharing_dual: Optional[CPUArray] = None
        "This is the sharing dual `u` as defined in the appendix"
        self._solution_cls = EdgeBasedSolution
        "The class of solution object for writing the final output as CSV"
        self.backend: CoordinatorBackendBase = \
            node_params.CommunicationBackendCLS[EdgeBasedOnlineTEParameters](
                node_params.RPCParams_, EdgeBasedOnlineTEParameters
            )
        "The communication backend object (currently, a gRPC backend)"
        self.backend.start()
        # These we call right now, as opposed to doing them under `initialize`
        set_global_precision(self._solver_params.Precision)

        self.initialize()
    
    def initialize(self):
        """
        Initialize the communication backend and wait for all worker nodes
        to become reachable. Then:
        - Broadcast the topology info and solver parameters
        - Initialize local variables and ADMM states
        """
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
        # First, set the null space basis
        self._set_graph_matrices()
        # Reveal the topology to the worker nodes
        self.backend.initialize_worker_nodes(
            self._solver_params,
            self._graph,
            self.objective
        )
        # Finalize all controller states
        self._initialize_variables_and_residuals()

    @property
    def alg_name(self) -> str:
        return 'Edge Based OnlineTE'
    
    @property
    def current_objective(self) -> float:
        return self._mlu_solver.current_u
    
    def _set_graph_matrices(self):
        self._NULL_M = cpu_array(get_graph_null_space_basis(
            self._graph,
            self._capacities if self._solver_params.ScaleWithCapacity else None
        ))
        self._T = self._NULL_M.shape[1]

    def _initialize_variables_and_residuals(self):
        N = self.number_of_edges
        self._mlu_solver.build()
        # Initialize the consensus wrapper
        self._outer_admm_wrapper = VectorConsensusWrapper(
            N, self._solver_params.Rho,
            AdaptiveStepSizeParams(
                infeasibility_bound=5,
                multiplicative_factor=2,
                strike_count=2
            )
        )
        # Initialize the sharing wrapper
        self._sharing_dual = cpu_zeros((N,))

    def _get_Z_value(self) -> CPUArray:
        return self._mlu_solver.current_Z
        
    def _make_variables(self):
        pass
    def _add_constraints(self):
        pass
    def _add_objective(self):
        pass
        
    def _get_F(self) -> np.ndarray:
        """
        The inner loop bias vector as it appears in the Sharing formulation
        See Eq.7 in the appendix.
        """
        return -self._outer_admm_wrapper.get_X_step_bias()
    
    def _set_X_ek(self):
        """
        Pull the edge-based assignment from the network into a single array after
        removing capacity scaling.

        Warning
        -------
        On a distributed solver, this may have to move multiple GB of data, so it
        can take very long and eat a lot of memory. Note that anytime the evaluation
        parameters have `skip_check=false`, we will be forced to pull this from the
        network as that is the only way to verify that all checks can pass.
        """
        self.set_current_TM_solve()
        self._X_ek = self.backend.get_X_ek() * self._capacities[:, None]
    
    def _update_controller_objective(self):
        """
        Update the outer `Z`-step with information from all
        prior inner loops.

        The vector `F^{(m)}` is defined as:

            Z^{(m)} - r^{(m)}
        
        As it appears in Eq.3 of the appendix.
        """
        assert self._mlu_solver is not None
        self._mlu_solver.update_F_m(
            self._outer_admm_wrapper.get_Z_step_bias(),
            self._outer_admm_wrapper.step_size
        )

    def _do_network_update(self, epoch: int):
        """
        Do one inner loop update on the switch side. This essentially runs
        the optimization for Eq.6 of the appendix and returns the runtime
        of the slowest switch in micro-seconds.

        This updates the coordinator side sharing mean (that is, `X_bar^{m+1}`)
        as it appears in Eq.7 of the appendix (which follows after this).
        """
        max_run, self._sharing_mean_1, _ = self.backend.do_network_update(epoch)
        return max_run * 1000

    def _update_sharing_mean(self):
        """Implements Eq.7 of the appendix"""
        assert self._mlu_solver is not None

        K = self.number_of_commodities
        ETA = self._solver_params.Eta
        RHO = self._outer_admm_wrapper.step_size
        U_E = self._sharing_dual
        X_BAR_E = self._sharing_mean_1
        F_E = self._get_F()
        self._sharing_mean_2 = (F_E / K + (ETA/RHO) * (U_E + X_BAR_E)) / (1 + (ETA/RHO))

    def _update_sharing_dual(self):
        """Implements Eq.8 of the appendix"""
        assert self._mlu_solver is not None

        self._sharing_dual += (self._sharing_mean_1 - self._sharing_mean_2)

    def _reconvene_network_updates(self) -> bool:
        """
        Updates using Eq.7 and Eq.8 and broadcasts the new inner-loop
        mean and duals back into the network.
        - In a synchronous case, this broadcasts to _all_ switches.
        - In an asynchronous setting, this only broadcasts to the switches
          actively waiting for an update. Unarrived switches are ignored.
        """
        self._update_sharing_mean()
        self._update_sharing_dual()
        self.backend.reconvene_network_updates(
            sharing_mean_1=self._sharing_mean_1,
            sharing_mean_2=self._sharing_mean_2,
            sharing_dual=self._sharing_dual,
            edge_dual=self._sharing_dual * self._solver_params.Eta
        )
        return False
    
    def _update_X_ek_sum(self):
        """
        Update the total flow as solved from Eq.3 of the appendix. This
        requires no new worker requests as the mean gathered from the last
        inner loop already provides all the information we need.
        """
        self._X_ek_sum_e = self.number_of_commodities * self._sharing_mean_1
        self._outer_admm_wrapper.record_X_update(self._X_ek_sum_e)
    
    def _update_r_e(self):
        "Implements Eq.5 of the appendix and advances to the next outer loop iteration"
        assert self._mlu_solver is not None
        CONSENSUS = self._outer_admm_wrapper
        CONSENSUS.record_Z_update(self._get_Z_value())
        CONSENSUS.update_dual_var()
        CONSENSUS.finalize_round()

    def _set_effective_capacity(self):
        match self.objective:
            case TEObjective.MLU:
                if self._solver_params.ScaleWithCapacity:
                    max_util = float(np.max(self.number_of_commodities * self._sharing_mean_1))
                else:
                    max_util = float(np.max(self.number_of_commodities * self._sharing_mean_1 / self._capacities))
                self._effective_capacity = self._capacities * max_util
            case TEObjective.MAX_FLOW: self._effective_capacity = self._capacities

    def close(self):
        self.backend.close()

    def _outer_inf_bound(self) -> float:
        if self._solver_params.ScaleWithCapacity:
            return self._problem_description.eval_params.optimality_tolerance
        return self.unscaled_outer_inf_bound

    def _solve_for_tm(self, tm: np.ndarray):
        MODEL_CONTROLLER = self._mlu_solver
        PARAMS = self._solver_params

        try:
            self._update_controller_objective()
            MODEL_CONTROLLER.solve()
            self._update_r_e()
            progress_bar = ShortTQDM(range(PARAMS.OuterLoopRounds))\
                if not self.first_solve else TQDMSpinner('Cold Start.')
            for epoch in progress_bar:
                for i in reversed(range(PARAMS.InnerLoopRounds)):
                    self._do_network_update(epoch)
                    if i > 0 and self._reconvene_network_updates():
                        break
                self._reconvene_network_updates()
                self._update_X_ek_sum()
                self._update_controller_objective()
                MODEL_CONTROLLER.solve()
                self._update_r_e()
                if self._solver_params.ScaleWithCapacity:
                    max_util = float(np.max(self.number_of_commodities * self._sharing_mean_1))
                else:
                    max_util = float(np.max(self.number_of_commodities * self._sharing_mean_1 / self._capacities))
                # Inner loop infeasibility is usually very small, no need to bother with it!
                err = self._outer_admm_wrapper.infeasibility
                progress_bar.set_postfix({
                    'Cont. Util.': f'{self._mlu_solver.current_u:.4f}',
                    'Net. Util.': f'{max_util:.4f}',
                    'Outer Inf.': f'{err:.4f}',
                    'Outer Step.': f'{self._outer_admm_wrapper.step_size:.2f}'
                })
                if 2*err < self._outer_inf_bound():
                    print(as_success("Crossed the convergance bound. Breaking early ..."))
                    progress_bar._pbar.close()
                    break
            if not self._problem_description.eval_params.skip_checks:
                self._set_X_ek()
                self._set_effective_capacity()
        except SolutionInterrupted:
            if not self._problem_description.eval_params.skip_checks:
                self._set_X_ek()
                self._set_effective_capacity()
        except asyncio.exceptions.CancelledError:
            pass

    def run(self):
        self.solve()

    def _update_constraits(self, tm: np.ndarray):
        demands = cpu_array(traffic_to_demands(tm))
        # First, update demands so that nodes can set X_0
        # Nodes will return `X_bar` which is `sharing_mean_1`
        X_bar = self.backend.update_demands(demands)

        if self._X_ek_sum_e is None:
            # On initialization, we are seeing all of this for the first
            # time, so we should initialize the outer ADMM wrapper
            self._X_ek_sum_e = X_bar * self.number_of_commodities
            self._outer_admm_wrapper.initialize(self._X_ek_sum_e)
        else:
            # On subsequent iterations, only record an X-update
            self._X_ek_sum_e = X_bar * self.number_of_commodities
            self._outer_admm_wrapper.record_X_update(self._X_ek_sum_e)

        # Update _LOCAL_  sharing mean. The switches will report
        # the other one after an update.
        self._sharing_mean_2 = cpu_array(X_bar)

    def _update_objective(self, tm: np.ndarray):
        pass