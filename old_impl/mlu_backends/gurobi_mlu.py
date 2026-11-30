import gurobipy
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from gurobipy import GRB
from te.algorithms.base import TEObjective
from array_utils.cpu.types import *
from utils.logging import as_info
from .base import ControllerMLUSolver, ControllerMLUException
from te.algorithms.statistics.helpers import record_cpu_runtime
from utils.gurobi_utils import *


# TODO: Get rid of these!
@dataclass(frozen=True)
class GurobiMLUParams(GurobiSolverParams):
    pass


class GurobiMLU(ControllerMLUSolver):
    def __init__(self,
        num_edges: int,
        capacities: CPUArray,
        solver_params: GurobiMLUParams,
        feasibility_tolerance: float,
        optimality_tolerance: float,
        objective: TEObjective = TEObjective.MLU
    ):
        self._num_edges: int = num_edges
        self._capacities: CPUArray = capacities
        self._solver_params = solver_params
        self._objective = objective
        self._feasibility_tolerance = feasibility_tolerance
        self._optimality_tolerance = optimality_tolerance

        self._env: gurobipy.Env = None
        self._double_precision_capacities: np.ndarray = np.array(capacities, dtype=np.float64)
        self._model_controller: Optional[gurobipy.Model] = None
        self._objective_controller: Optional[gurobipy.QuadExpr] = None
        self._Z_e: Optional[gurobipy.tupledict] = None
        self._utility: Optional[gurobipy.Var] = None
        """Gives the dual variables `v_neg` and `v_pos`"""
        self._capacity_constraints: List[gurobipy.Constr] = None
        """Gives the dual variables `tau_e`, a vector of length `n`"""

        self._current_F: np.ndarray = None
        self._solved: bool = False
        self._current_u: Optional[float] = None
        self._current_Z: Optional[CPUArray] = None
        self._reserved: Optional[CPUArray] = None
        self._current_J: np.ndarray = None
        self._beta = 0

        # TODO: Finish Max-Flow/Max-Concurrent-Flow additions
        assert self.is_mlu

    @classmethod
    def name(self) -> str:
        return "Gurobi"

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
    def solver_params(self) -> GurobiSolverParams:
        return self._solver_params
    @property
    def is_solved(self) -> bool:
        return self._solved
    @property
    def is_mlu(self) -> bool:
        return self._objective == TEObjective.MLU

    def _make_variables(self):
        assert self._model_controller is None
        
        NUM_EDGES = self.num_edges

        ENV = gurobipy.Env()
        ENV.setParam('OutputFlag', 0)
        ENV.start()
        self._env = ENV

        PARAMS = self._solver_params
        MODEL_CONTROLLER: gurobipy.Model = make_model(
            name='EdgeBasedDistributedTE_Controller',
            params=PARAMS,
            feasibility_tolerance=self._feasibility_tolerance,
            optimality_tolerance=self._optimality_tolerance,
            env=ENV
        )
        
        self._Z_e = MODEL_CONTROLLER.addVars(NUM_EDGES, lb=float('-inf'), vtype=GRB.CONTINUOUS, name='Z_E')
        self._utility = MODEL_CONTROLLER.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name='U')

        print(as_info(f"Gurobi objective convergence tolerance: {self._optimality_tolerance}"))
        print(as_info(f"Gurobi constraint feasibility tolerance: {self._feasibility_tolerance}"))
        self._model_controller = MODEL_CONTROLLER

        # Initiate reserved flows to 0
        self._reserved = np.zeros((NUM_EDGES,), dtype=np.float64)
        self._current_J = np.zeros((NUM_EDGES+1,), dtype=np.float64)

    def _add_constraints(self):
        assert self._model_controller is not None

        C = self._capacities
        R = self._reserved
        Z_E = self._Z_e
        UTILITY = self._utility
        MODEL_CONTROLLER = self._model_controller
        NUM_EDGES = self.num_edges

        capacity_constraints: List[gurobipy.Constr] = []
        for e in range(NUM_EDGES):
            expr = gurobipy.LinExpr()
            expr.addTerms(C[e], UTILITY)
            expr.addTerms(-1, Z_E[e])
            capacity_constraints.append(MODEL_CONTROLLER.addConstr(expr >= R[e]))
        self._capacity_constraints = capacity_constraints
    
    def _add_objective(self):
        """
        Gurobi doesn't allow the objective to be changed bit by bit ...
        We have no choice to build it from scratch in `_update_controller_objective`.
        """
        pass

    def _update_controller_objective(self):
        NUM_EDGES = self._num_edges
        UTILITY = self._utility
        Z_E = self._Z_e
        F_M_E = self._current_F
        J_N_E = self._current_J
        RHO = self.rho
        BETA = self.beta
        MODEL_CONTROLLER = self._model_controller
        ALPHA = self.alpha
        
        OBJECTIVE_CONTROLLER = gurobipy.QuadExpr()
        OBJECTIVE_CONTROLLER.addTerms(ALPHA, UTILITY)
        for i in range(NUM_EDGES):
            OBJECTIVE_CONTROLLER += (RHO/2) * (F_M_E[i] - Z_E[i]) ** 2
        OBJECTIVE_CONTROLLER += (BETA/2) * UTILITY**2
        for i in range(NUM_EDGES):
            OBJECTIVE_CONTROLLER += (BETA/2) * (J_N_E[i] - Z_E[i]) ** 2
        MODEL_CONTROLLER.setObjective(OBJECTIVE_CONTROLLER, GRB.MINIMIZE)
        self._objective_controller = OBJECTIVE_CONTROLLER

    def _update_controller_constraints(self):
        R_E = self._reserved
        for e, const in enumerate(self._capacity_constraints):
            const.RHS = R_E[e]

    @property
    def current_u(self) -> float:
        return self._current_u
    @property
    def current_Z(self) -> CPUArray:
        return self._current_Z
    
    def close(self):
        if self._model_controller:
            self._model_controller.close()
        if self._env:
            self._env.close()
    
    def reset(self, with_params: False):
        self._model_controller.reset()
        if with_params:
            self._model_controller.resetParams()
    
    def update_F_m(self, new_F: CPUArray):
        self._current_F = np.array(new_F, dtype=np.float64).flatten()
        self._solved = False
        self._update_controller_objective()

    def update_J_n(self, J_n: CPUArray):
        self._current_J = np.array(J_n, dtype=np.float64).flatten()
        self._solved = False
        self._update_controller_objective()

    def update_R_n(self, R_n: CPUArray):
        self._reserved = R_n
        self._solved = False
        self._update_controller_constraints()

    @record_cpu_runtime('Gurobi-MLU')
    def solve(self):
        assert self._solved is False
        try:
            optimize_or_scream(self._model_controller)
        except RuntimeError as e:
            raise ControllerMLUException('Gurobi', e)
        U = self._utility
        Z_E = self._Z_e
        N = self.num_edges
        self._current_u = cpu_cast_float(U.X)
        self._current_Z = cpu_array([Z_E[e].X for e in range(N)])
        self._solved = True


import jsonargparse

def add_gurobi_mlu_solver_params_parser(parser: jsonargparse.ArgumentParser):
    parser.add_class_arguments(GurobiSolverParams, nested_key='GurobiMLUParams', help='Gurobi MLU Backend Parameters')
    return parser


def parse_gurobi_mlu_solver_params(args: jsonargparse.Namespace) -> GurobiSolverParams:
    return GurobiSolverParams.make_from_args(args.GurobiMLUParams)
