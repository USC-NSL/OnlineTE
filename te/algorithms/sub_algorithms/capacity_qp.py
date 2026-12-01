"""
The Gurobi based and "Relaxed MLU" solver backends were leftovers from prior
implementations. They have been moved to `old_impl` to simplify the configuration.
The final OnlineTE version used on KDL for the SIGCOMM submission only used the
PDLP backend (as we mention in the paper as well), which we have renamed to
`CapacityQP` here.
"""

import numpy as np
from enum import StrEnum
from typing import Optional
from ortools.pdlp import solve_log_pb2
from ortools.pdlp import solvers_pb2
from ortools.pdlp.python import pdlp
from te.algorithms.base import TEObjective
from array_utils.cpu.types import *
from utils.pdlp_utils import *


class CapacityQPMode(StrEnum):
    CONSENSUS = "Consensus"
    SHARING = "Sharing"


class CapacityQP:
    """
    A simple QP that allocates total flows within a given capacity.
    """
    def __init__(self,
        mode: CapacityQPMode,
        rho: float,
        num_edges: int,
        num_commodities: int,
        feasibility_tolerance: float,
        optimality_tolerance: float = 1e-6,
        objective: TEObjective = TEObjective.MLU,
        capacities: Optional[CPUArray] = None,
        capacity_constraint_matrix: Optional[CPUArray] = None,
        capacity_constraint_upper: Optional[CPUArray] = None,
        alpha: float = 1,
        beta: float = 0
    ):
        self._mode: float = mode
        self._rho: float = rho
        self._num_edges: int = num_edges
        self._num_commodities: int = num_commodities
        self._objective = objective
        self._feasibility_tolerance = feasibility_tolerance
        self._optimality_tolerance = optimality_tolerance
        self._capacities = np.array(capacities, dtype=np.float64)\
            if capacities is not None else np.ones((num_edges,))
        self._alpha = alpha
        self._beta = beta

        self._capacity_constraint_matrix = np.array(capacity_constraint_matrix)\
            if capacity_constraint_matrix is not None else np.eye(num_edges)
        self._capacity_constraint_upper = np.array(capacity_constraint_upper)\
            if capacity_constraint_upper is not None else np.zeros((num_edges,))

        self._current_F: np.ndarray = None
        self._reserved: Optional[CPUArray] = None
        self._current_J: np.ndarray = None
        self._solved: bool = False

        self._lp: Optional[pdlp.QuadraticProgram] = None
        self._pdlp_params: Optional[solvers_pb2.PrimalDualHybridGradientParams] = \
            get_pdhg_params(
                PDLPSolverParams(Threads=1, Presolve=False),
                feasibility_tolerance=feasibility_tolerance,
                optimality_tolerance=optimality_tolerance,
                verbose=False
            )

        # `Z` has length `N * d` and we need one more variable for `u`
        self._NUM_VARIABLES: int = num_edges + 1
        # `N` capacity constraints are needed
        self._NUM_CONSTRAINTS: int = num_edges

        self._last_result: Optional[pdlp.SolverResult] = None

    @property
    def num_edges(self) -> int:
        return self._num_edges
    @property
    def objective_type(self) -> TEObjective:
        return self._objective
    @property
    def capacities(self) -> CPUArray:
        return self._capacities
    @property
    def current_u(self) -> float:
        return cpu_cast_float(self._last_result.primal_solution[-1])
    @property
    def current_Z(self) -> CPUArray:
        return cpu_array(self._last_result.primal_solution[:-1])
    @property
    def current_lambda(self) -> CPUArray:
        return cpu_array(self._last_result.dual_solution)

    @property
    def is_solved(self) -> bool:
        return self._solved
    @property
    def is_mlu(self) -> bool:
        return self._objective == TEObjective.MLU
    
    def _get_variable_lower_bound_vector(self) -> np.ndarray:
        out = np.full((self._NUM_VARIABLES,), -np.inf)
        if self.is_mlu:
            out[-1] = 0
        else:
            out[-1] = 1.0
        return out

    def _get_variable_upper_bound_vector(self) -> np.ndarray:
        out = np.full((self._NUM_VARIABLES,), np.inf)
        if not self.is_mlu:
            # Fix MLU to 1 for Max-Flow
            out[-1] = 1.0
        return out

    def _get_capacity_constraint(self) -> ConstraintVector:
        constraints = ConstraintVector.allocate(self._NUM_VARIABLES, self._NUM_CONSTRAINTS)

        N = self.num_edges
        R = self._reserved
        C = self._capacities

        match self._mode:
            case CapacityQPMode.SHARING: coeff = self._num_commodities
            case CapacityQPMode.CONSENSUS: coeff = 1.0
            case _: raise ValueError
        constraints.coeffs[:N, :N] = self._capacity_constraint_matrix * coeff
        for e in range(N):
            constraints.coeffs[e, -1] = -C[e]
        constraints.lowers.fill(-np.inf)
        constraints.uppers = -R - self._capacity_constraint_upper
        return constraints
    
    def _get_objective_matrix_diagonal(self) -> np.ndarray:
        match self._mode:
            case CapacityQPMode.SHARING: coeff = self._rho * self._num_commodities + self._beta
            case CapacityQPMode.CONSENSUS: coeff = self._rho + self._beta
            case _: raise ValueError

        d = np.full((self._NUM_VARIABLES,), fill_value=coeff)
        d[-1] = self._beta
        return d
    
    def _get_objective_vector(self) -> np.ndarray:
        out = np.zeros((self._NUM_VARIABLES,))

        match self._mode:
            case CapacityQPMode.SHARING: coeff = self._rho * self._num_commodities
            case CapacityQPMode.CONSENSUS: coeff = self._rho
            case _: raise ValueError

        out[:-1] = -self._current_F * coeff
        if self.is_mlu:
            out[-1] = self._alpha
        out += -self._current_J * self._beta
        return out

    def update_F_m(self, new_F: CPUArray, rho: Optional[float] = None):
        if rho is not None:
            self._rho = rho
        self._current_F = np.array(new_F, dtype=np.float64).flatten()
        self._solved = False
        self._lp.set_objective_matrix_diagonal(self._get_objective_matrix_diagonal())
        self._lp.objective_vector = self._get_objective_vector()

    def update_J_n(self, J_n: CPUArray):
        self._current_J = np.array(J_n, dtype=np.float64).flatten()
        self._solved = False
        self._lp.set_objective_matrix_diagonal(self._get_objective_matrix_diagonal())
        self._lp.objective_vector = self._get_objective_vector()

    def update_R_n(self, R_n: CPUArray):
        self._reserved = np.array(R_n, dtype=np.float64).flatten()
        self._solved = False
        self._lp.constraint_upper_bounds = -self._reserved

    def build(self):
        assert self._lp is None
        self._reserved = np.zeros((self._num_edges,), dtype=np.float64)
        self._current_J = np.zeros((self._NUM_VARIABLES,), dtype=np.float64)
        LP = pdlp.QuadraticProgram()
        LP.variable_lower_bounds = self._get_variable_lower_bound_vector()
        LP.variable_upper_bounds = self._get_variable_upper_bound_vector()
        constraints = self._get_capacity_constraint()
        constraints.attach_to_program(LP)
        LP.set_objective_matrix_diagonal(self._get_objective_matrix_diagonal())
        LP.objective_offset = 0
        self._lp = LP

    def solve(self):
        assert not self._solved
        result: pdlp.SolverResult = pdlp.primal_dual_hybrid_gradient(self._lp, self._pdlp_params)
        if result.solve_log.termination_reason != solve_log_pb2.TERMINATION_REASON_OPTIMAL:
            raise RuntimeError(
                f"Solution did not terminate optimally.\n"
                f"Reason: {solve_log_pb2.TerminationReason.Name(result.solve_log.termination_reason)}"
            )
        self._last_result = result
        self._solved = True
