import numpy as np
from dataclasses import dataclass
from typing import Optional
from ortools.pdlp import solve_log_pb2
from ortools.pdlp import solvers_pb2
from ortools.pdlp.python import pdlp
from te.algorithms.base import TEObjective
from utils.logging import as_info
from array_utils.cpu.types import *
from utils.pdlp_utils import PDLPSolverParams
from te.algorithms.formulations.edge_based.centralized.pdlp import ConstraintVector
from te.algorithms.statistics.helpers import record_cpu_runtime
from .base import ControllerMLUSolver, ControllerMLUException


@dataclass(frozen=True)
class PDLPMLUParams(PDLPSolverParams):
    pass

"""
Just like Gurobi, PDLP expects double-precision arrays ...
"""


class PDLPMLU(ControllerMLUSolver):
    def __init__(self,
        num_edges: int,
        capacities: CPUArray,
        solver_params: PDLPMLUParams,
        feasibility_tolerance: float,
        optimality_tolerance: float,
        objective: TEObjective = TEObjective.MLU
    ):
        self._num_edges: int = num_edges
        self._capacities: np.ndarray = np.array(capacities, dtype=np.float64)
        self._solver_params = solver_params
        self._objective = objective
        self._feasibility_tolerance = feasibility_tolerance
        self._optimality_tolerance = optimality_tolerance

        self._beta = 0
        self._current_F: np.ndarray = None
        self._reserved: Optional[CPUArray] = None
        self._current_J: np.ndarray = None
        self._solved: bool = False
        self._lp: Optional[pdlp.QuadraticProgram] = None
        self._pdlp_params: Optional[solvers_pb2.PrimalDualHybridGradientParams] = None

        # `Z` has length `N * d` and we need one more variable for `u`
        self._NUM_VARIABLES: int = num_edges + 1
        # `N` capacity constraints are needed
        self._NUM_CONSTRAINTS: int = num_edges

        self._last_result: Optional[pdlp.SolverResult] = None

    @classmethod
    def name(self) -> str:
        return "PDLP"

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
    def solver_params(self) -> PDLPMLUParams:
        return self._solver_params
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
        for e in range(N):
            constraints.coeffs[e, e] = 1.0
            constraints.coeffs[e, -1] = -self.capacities[e]
        constraints.lowers.fill(-np.inf)
        constraints.uppers = -R
        return constraints
    
    def _get_objective_matrix_diagonal(self) -> np.ndarray:
        d = np.full((self._NUM_VARIABLES,), fill_value=(self.rho + self.beta))
        d[-1] -= self.rho
        return d
    
    def _get_objective_vector(self) -> np.ndarray:
        out = np.zeros((self._NUM_VARIABLES,))
        out[:-1] = -self._current_F * self.rho
        if self.is_mlu:
            out[-1] = self.alpha
        out += -self._current_J * self.beta
        return out

    def update_F_m(self, new_F: CPUArray, rho: Optional[float] = None):
        if rho is not None:
            self.rho = rho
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
    
    def _make_variables(self):
        assert self._lp is None

        LP = pdlp.QuadraticProgram()
        SOLVER_PARAMS: PDLPMLUParams = self._solver_params
        PDHG_PARAMS = solvers_pb2.PrimalDualHybridGradientParams()

        PDHG_PARAMS.termination_criteria\
            .simple_optimality_criteria\
            .eps_optimal_relative = self._optimality_tolerance
        PDHG_PARAMS.termination_criteria\
            .eps_primal_infeasible = self._feasibility_tolerance
        PDHG_PARAMS.termination_criteria\
            .eps_dual_infeasible = self._feasibility_tolerance
        PDHG_PARAMS.termination_criteria.time_sec_limit = np.inf
        PDHG_PARAMS.num_threads = 1
        PDHG_PARAMS.presolve_options.use_glop = SOLVER_PARAMS.Presolve
        PDHG_PARAMS.verbosity_level = 0

        self._lp = LP
        print(as_info(f"PDLP objective convergence tolerance: {self._optimality_tolerance}"))
        print(as_info(f"PDLP constraint feasibility tolerance: {self._feasibility_tolerance}"))
        self._pdlp_params = PDHG_PARAMS

        # Initiate reserved flows to 0
        self._reserved = np.zeros((self._num_edges,), dtype=np.float64)
        self._current_J = np.zeros((self._NUM_VARIABLES,), dtype=np.float64)
    
    def _add_constraints(self):
        assert self._lp is not None
        LP = self._lp
        # Lower and upper variable bounds
        LP.variable_lower_bounds = self._get_variable_lower_bound_vector()
        LP.variable_upper_bounds = self._get_variable_upper_bound_vector()
        # Capacity constraints
        constraints = self._get_capacity_constraint()
        constraints.attach_to_program(LP)
    
    def _add_objective(self):
        assert self._lp is not None
        LP = self._lp
        LP.set_objective_matrix_diagonal(self._get_objective_matrix_diagonal())
        LP.objective_offset = 0

    @property
    def current_u(self) -> float:
        return cpu_cast_float(self._last_result.primal_solution[-1])
    @property
    def current_Z(self) -> CPUArray:
        return cpu_array(self._last_result.primal_solution[:-1])
    @property
    def current_lambda(self) -> CPUArray:
        return cpu_array(self._last_result.dual_solution)
    
    def close(self):
        pass

    def reset(self, with_params):
        self._lp = None
        if with_params:
            self._pdlp_params = None
    
    @record_cpu_runtime('PDLP-MLU')
    def solve(self):
        assert not self._solved
        result: pdlp.SolverResult = pdlp.primal_dual_hybrid_gradient(self._lp, self._pdlp_params)
        if result.solve_log.termination_reason != solve_log_pb2.TERMINATION_REASON_OPTIMAL:
            raise ControllerMLUException(
                'PDLP', 
                RuntimeError(f"Solution did not terminate optimally. Reason: {solve_log_pb2.TerminationReason.Name(result.solve_log.termination_reason)}")
            )
        self._last_result = result
        self._solved = True


import jsonargparse

def add_pdlp_mlu_solver_params_parser(parser: jsonargparse.ArgumentParser):
    parser.add_class_arguments(PDLPMLUParams, nested_key='PDLPMLUParams', help='PDLP MLU Backend Parameters')
    return parser


def parse_pdlp_mlu_solver_params(args: jsonargparse.Namespace) -> PDLPMLUParams:
    return PDLPMLUParams.make_from_args(args.PDLPMLUParams)
