from __future__ import annotations

import os
import csv
import enum
import time
import json
import numpy as np
import networkx as nx
import te.constants
import dataclasses
from collections import defaultdict
from typing import List, Optional, Tuple, Dict, Callable, Any, Iterator
from abc import ABC, abstractmethod
from dataclasses import dataclass
from utils.logging import (
    as_fail, as_warning, as_info, JSONEncoder,log_subsection_title,
    str_round, TQDMSpinner)
from utils.table_dataclass import TableDataclass
from topologies.utils import get_edge_indexing
from te.traffic_models.base import *
from te.algorithms.objective_evaluators import *
from te.algorithms.sub_algorithms.constraint_sanity_checks import *


class TEObjective(str, enum.Enum):
    """Describes the objective that we want to solve for"""
    MLU = "MLU"
    MAX_FLOW = "Max-Flow"
    MAX_CONCURRENT_FLOW = "Max-Concurrent-Flow"


@dataclass(frozen=True)
class SolverParams(TableDataclass):
    """Generic container for solver parameters"""
    pass


@dataclass(frozen=True)
class TEEvaluationParams(SolverParams):
    """
    All generic evaluation parameters go into this class.

    Attributes
    ---------
    float_resolution: float
        A pair of floating point numbers that are less than this 
        value apart are treated as the same. May also be used as
        an `epsilon` tolerance when numerical problems may arise
        (e.g. when a divide by zero is likely).
    feasibility_tolerance: float
        Absolute contraint violation tolerance.
    optimality_tolerance: float
        Relative objective gap on the final solution.
    loop_tolerance: float
        An absolute tolerance value that is used when checking for
        loops in order to decide if traffic is flowing in some
        direction.
        Set **Notes**.
    verbose: bool = False
        Print any constraint violation in full detail.
    skip_checks: bool = False
        Skip all per-TM checks.
    scale_factor: float = 1.0
        TM scale factor.
    sequence_length: int = 1
        Number of TMs in sequence to evaluate.
    trace_out: Optional[str] = None
        Path to save the `TETracer` object once done.
    trace_reference: Optional[str] = None
        Path to an existing `TETracer` object to validate the
        solution against.
        Currently, it only checks the final objective.
    solution_dir: Optional[str] = None
        The directory to save the final solution in. Skipped if
        `None`.
    solution_can_rewrite: bool = True
        Whether or not to overwrite the solution directory if it
        already exists.
    solution_round: Optional[int] = 6
        Round each numerical entry in the solution output to given
        number of digits. Skipped if `None`.
    plot_regret: bool = False
        Compute and plot objective and capacity regret. Only applies when
        the solver has a timeout (`TELP.timeout`) and `trace_reference`
        is given.
    regret_plot_path: Optional[str] = None
        Where to save the regret plot. Shown interactively if `None`.

    Notes
    -----
    With a perfect solver, we could just afford to let `loop_tolerance`
    be `feasibility_tolerance`. In practice, that doesn't work well as
    even solvers like Gurobi don't hit their feasibility tolerance 
    _exactly_ in the end and solver like Barrier can be flagged as producing
    loops due to numerical noise. The key is to make sure that `feasibility_tolerance`
    is tighter than `loop_tolerance` so that it becomes very improbable that
    we violate `loop_tolerance` in the end.
    """
    float_resolution: float = te.constants.FLOAT_RES
    feasibility_tolerance: float = 1e-4
    optimality_tolerance: float = 1e-2
    loop_tolerance: float = 1e-3
    verbose: bool = False
    skip_checks: bool = False
    scale_factor: float = 1.0
    sequence_length: int = 1
    trace_out: Optional[str] = None
    trace_reference: Optional[str] = None
    solution_dir: Optional[str] = None
    solution_can_rewrite: bool = True
    solution_round: Optional[int] = 6
    plot_regret: bool = False
    regret_plot_path: Optional[str] = None

    def __post_init__(self):
        assert self.optimality_tolerance < 1 and self.optimality_tolerance > 0
        assert self.loop_tolerance > self.feasibility_tolerance
        if self.loop_tolerance < 2 * self.feasibility_tolerance:
            print(as_warning(f'`loop_tolerance` is too tight relative to `feasibility_tolerance`, numerical noise'
                             'may be reported as loops!'))
        if self.trace_reference is not None:
            assert os.path.exists(self.trace_reference),\
                f'The reference trace {self.trace_reference} does not exist!'
        if self.solution_dir is not None and not self.solution_can_rewrite:
            assert not os.path.exists(self.solution_dir),\
                f'The solution directory {self.solution_dir} exists and we are not allowed to rewrite!'
    
    def __call__(self, **kwargs):
        copy = dataclasses.replace(self)
        for k, v in kwargs.items:
            setattr(copy, k, v)


@dataclass
class TECheckResult:
    """
    A simple class for reporting the quality of a TE solution after it was
    checked for violations.

    Attributes
    ----------
    loop_witness: Optional[Tuple[int, int, int]]
        A commodity that has a loop. If we have one of these, then
        we messed up!
    congestions: Tuple[float, List[Tuple[int, int, int, float, float]]]
        First element is the worst over-subscription percentage in
        the current solution. Second element is a list of 5-tuples,
        containing edge index, edge source and edge destination,
        followed by the amount of routed flow over it and capacity.
    leaks: Tuple[float, List[Tuple[int, int, int, float]]]
        First element is the ratio of leaking commodities. Second
        is a list of 4-tuples, containing commodity index, source
        and destination followed by the leaking demand value from
        the destination.
    satisfaction: Tuple[float, List[Tuple[int, int, int, float, float]]]
        A list of 5-tuples, containing commodity index, source and
        destination followed by the routed demand and declared demand
        value.
    density: float
        Number of non-zero entries in the edge-based assignment.
    """
    loop_witness: Optional[Tuple[int, int, int]]
    congestions: Tuple[float, List[Tuple[int, int, int, float, float]]]
    leaks: Tuple[float, List[Tuple[int, int, int, float]]]
    satisfaction: Tuple[float, List[Tuple[int, int, int, float, float]]]
    density: float


@dataclass(frozen=True)
class TECcheckSummary(TableDataclass):
    max_link_congestion_ratio: str
    demand_leak_ratio: str
    solution_density: str
    flow_satisfaction: str
    loop_witness: str

    @classmethod
    def from_check_result(cls, res: TECheckResult) -> TECcheckSummary:
        return TECcheckSummary(
            max_link_congestion_ratio=f'{res.congestions[0]*100:.2f} %',
            demand_leak_ratio=f'{res.leaks[0]*100:.2f} %',
            solution_density=f'{res.density*100:.2f} %',
            flow_satisfaction=f'{res.satisfaction[0]*100:.2f} %',
            loop_witness=f'{res.loop_witness[1] is not None}'\
                if res.loop_witness[0] else '<SKIPPED>'
        )


class SolverCallbackType(str, enum.Enum):
    PreMake = "Pre-Make"
    "Called at the top of the body of `make_lp`"
    PostMake = "Post-Make"
    "Called at the end of the body of `make_lp`"
    PreSolve = "Pre-Solve"
    "Called at the head of the body of `solve`"
    PostSolve = "Post-Solve"
    "Called at the end of the body of `solve`"
    PreTMSolve = "Pre-TM-Solve"
    "Called at the head of the body of `solve_for_tm`"
    PostTMSolve = "Post-TM-Solve"
    "Called at the end of the body of `solve_for_tm`"
    PreIteration = "Pre-Iteration"
    "Called at the beginning of a single algorithm iteration"
    PostIteration = "Post-Iteration"
    "Called at the end of a single algorithm iteration"


class TETracer:
    """
    A container for collecting relevant data when running a TE algorithm.
    This will receive different callbacks that are configured to be called at
    different points of the solver runtime.

    Callbacks are arbitrary functions that receive the complete solver state and
    return a string key and a result. The key is used to keep the output in the
    tracer.
    """
    def __init__(self, data: Optional[Dict] = None):
        self._traces: Dict[str, List] = defaultdict(list)
        if data is not None:
            self._traces.update(data)
        self._callbacks: Dict[
            SolverCallbackType,
            List[
                Callable[
                    [TELP],
                    Optional[Tuple[str, Any]]
                ]
            ]
        ] = {
            tpe: [] for tpe in SolverCallbackType
        }
    
    @property
    def traces(self) -> Dict:
        return self._traces

    def add_callback(self, tpe: SolverCallbackType, cb: Callable):
        """Add a new callback of a given type"""
        self._callbacks[tpe].append(cb)
    
    def execute_callbacks(self, te: TELP, tpe: SolverCallbackType):
        """Execute all callbacks of a particular type on a given TE LP"""
        for cb in self._callbacks[tpe]:
            result = cb(te)
            if result is not None:
                key, output = result
                self._traces[key].append(output)

    def add_result(self, key: str, output: Any):
        """Add a particular result to a given key for writing to the output"""
        self._traces[key].append(output)

    def save(self, path: str):
        """Save the current trace a JSON file"""
        with open(path, 'w') as f:
            f.write(json.dumps(self._traces, indent=4, cls=JSONEncoder))

    @classmethod
    def load(cls, path: str) -> TETracer:
        """Load a trace from a JSON file"""
        with open(path, 'r') as f:
            return cls(json.loads(f.read()))

    def get_objective_gap(self, obj: float, index: int) -> float:
        """Relative objective gap `|obj - ref| / |ref|` in percents."""
        return self.get_relative_objective_gap(obj, index) * 100

    def get_relative_objective_gap(self, obj: float, index: int) -> float:
        """Relative objective gap `|obj - ref| / |ref|` as a fraction."""
        ref = self._traces['objective_trace'][index][0]
        return abs((obj - ref) / ref)


@dataclass
class TEProblemDescription:
    """
    A full description of a TE problem and its required outputs.
    This can be passed to any TE solver to get the full description of the 
    problem; other parameters need only describe the solver properties.

    Attributes
    ----------
    objective: TEObjective
        The TE objective to solve for.
    eval_params: TEEvaluationParams
        Evaluation parameters, instructing the LP class about how optimal
        the solution need be and how much infeasibility are we willing to
        tolerate.
    graph: nx.DiGraph
        The topology as a directed graph. Each edge must have a `capacity`
        attribute as a floating point number.'
    tm_generator: TMGenerator
        The traffic matrix generator.
    """
    objective: TEObjective
    eval_params: TEEvaluationParams
    graph: nx.DiGraph
    tm_generator: TMGenerator


class TELP[P: SolverParams](ABC):
    """
    Base class for all TE solvers.
    This receives a problem description and a set of solver
    parameters, then iteratively solves for every TM in the
    generator.
    """

    @abstractmethod
    def __init__(self, problem_description: TEProblemDescription, 
                 solver_params: P, **kwargs):
        super().__init__(**kwargs)
        self._problem_description = problem_description
        "The full input description of a TE problem and its evaluation requirements"
        self._solver_params = solver_params
        "The parameters to pass to the TE solver"
        self._graph = problem_description.graph
        "The topology graph as `nx.DiGraph` instance with capacities noted on edges"
        self._tm_generator = problem_description.tm_generator
        "The TM generator instance (whether synthetic or real)"
        self._check_results: List[TECheckResult] = []
        "The results of checking each solved TM until now"
        self._tracer = TETracer()
        """
        The TE tracer object keeps information about the runtime performance
        of an algorithm by executing a series of callabcks and logging the results
        in given keys. This is very handy for evaluating the hierarchical solver
        and checking what happens when a link fails.
        """
        self._current_TM: Optional[np.ndarray] = None
        """
        The traffic matrix being solved right now. In practice, the coordinator
        can never know this. We have it here for logging purposes.
        """
        self._X_ek: Optional[np.ndarray] = None
        """
        The current edge-based assignment. Revealed to the coordinator after the
        current TM is fully solved and used only for final checks and logging.
        """
        self._edge_indexing: Dict[Tuple[int, int], int] = \
            get_edge_indexing(self.graph)
        "Maps the source and destination pair into the index of the edge that connects them"
        self._capacities = np.array([
            c_e for _, _, c_e in self.graph.edges(data='capacity')
        ])
        "The topology capacity vector"
        self._effective_capacity: Optional[np.ndarray] = None
        """
        "Effective Capacity" is the capacity that the current solution is
        _expected_ to be bounded by.
        This changes depending on the problem:
        - For MLU, it is `u * self._capacities` where `u` is the MLU of the
        final solution.
        - For MAX_FLOW it is just `self._capacities`.
        We use this while checking the final solution.
        """
        self._c_norm = np.linalg.norm(self._capacities) / len(self._capacities)
        "The normalized L2 norm of the capacity vector"
        self._skip_loop_check: bool = False
        """
        In the path-based setting, we may want to skip our loop check.
        This is because paths overlayed on top of each-other may appear
        to have loops, for example take a rhombus network with a short
        digaonal. Paths `s -> a -> b -> t` and `s -> b -> a -> t` are
        both valid and loop-free, but if used at the same time will be
        flagged as looped since it appears that we use `a -> b` and 
        `b -> a` at the same time.
        We _trust_ that individual paths are loop-free for path-based
        solvers, and thus, skip loop checking for this reason.
        """
        self._first_solve = True
        "We use this to track if we are doing the first cold-start or not"
        ref_trace = self._problem_description.eval_params.trace_reference
        self._reference_trace: Optional[TETracer] = \
            None if ref_trace is None else TETracer.load(ref_trace)
        """
        For evaluation purposes and for finding the regret, we need a trace
        as a reference that shows what the optimal objective is. This attribute
        holds that trace (which can come from Gurobi or PDLP).
        """
        self._solution_cls: Optional[type[TESolutionEncoder]] = None
        "The solution class for the current problem"
        self._solution_object: Optional[TESolutionEncoder] = None
        "The instantiated solution object, called only when the solver is done"
        # Regret bookkeeping
        self._tm_index: int = 0
        "Current TM index for regret book-keeping"
        self._regret_enabled: bool = False
        "Whether or not to output regret plots"
        self._regret_callback_registered: bool = False
        "Check if a callback has been registered for calculating regret"
        self._regret_start: Optional[Tuple[float, float]] = None
        """
        The objective gap and capacity over-subscription at the beginning of
        a solve. See section A of the appendix.
        """
        self._last_tm_solve: Optional[float] = None
        """
        Timestamp for last TM solve. We use this to separate the overhead of
        collecting and checking the final solution from solving it.
        """

    @property
    def objective(self) -> TEObjective:
        """The TE objective type (MLU/Max-Flow)"""
        return self._problem_description.objective

    @property
    def number_of_edges(self) -> int:
        """Number of edges in the topology (regardless of whether they work)"""
        return self._graph.number_of_edges()

    @property
    def number_of_nodes(self) -> int:
        """Number of nodes in the topology"""
        return self._graph.number_of_nodes()

    @property
    def number_of_commodities(self) -> int:
        """Total number of commodities in the network"""
        m = self.number_of_nodes
        return m * (m - 1)

    @property
    def problem_description(self) -> TEProblemDescription:
        """TE problem description object"""
        return self._problem_description

    @property
    def graph(self) -> nx.DiGraph:
        """The graph of the network"""
        return self._graph

    @property
    def tracer(self) -> TETracer:
        """Return the runtime tracer object"""
        return self._tracer

    @property
    def feasibility_tolerance(self) -> float:
        """Constraint feasibility tolerance"""
        return self._problem_description.eval_params.feasibility_tolerance
    @property
    def optimality_tolerance(self) -> float:
        """Objective optimality tolerance"""
        return self._problem_description.eval_params.optimality_tolerance

    @property
    def unscaled_outer_inf_bound(self) -> float:
        """Maximum outer infeasibility when capacity scaling is disabled"""
        return self._c_norm**2 / np.sqrt(self.number_of_edges)

    @property
    def first_solve(self) -> bool:
        """If `True`, this is cold-start, else it is a warm-start"""
        return self._first_solve

    @property
    def solution_dir(self) -> Optional[str]:
        return self._problem_description.eval_params.solution_dir
    @property
    def solution_cls(self) -> type[TESolutionEncoder]:
        assert self._solution_cls is not None
        return self._solution_cls
    @property
    def solution_object(self) -> TESolutionEncoder:
        assert self._solution_object is not None
        return self._solution_object

    def report_problem_size(self):
        print(as_info(f"Graph Size: {self.number_of_nodes} nodes |"
                      f" {self.number_of_edges} edges"))
        print(as_info(f"Number of commodities: {self.number_of_commodities}"))
        print(as_info(f"Capacity:\n\tmin: {str_round(np.min(self._capacities), 2)}"
                      f"\tmed: {str_round(np.median(self._capacities), 2)}"
                      f"\tmax: {str_round(np.max(self._capacities), 2)}"))

    @property
    def solver_params(self) -> P:
        """Solver parameters"""
        return self._solver_params

    @property
    def check_results(self) -> List[TECheckResult]:
        """
        List of check results for each solved TM so far.
        """
        return self._check_results

    @property
    @abstractmethod
    def alg_name(cls) -> str:
        """Name of this algorithm"""

    @property
    def current_assignment(self) -> np.ndarray:
        """Return **current** edge-based assignments."""
        assert self._X_ek is not None
        return self._X_ek

    @property
    def current_traffic_matrix(self) -> np.ndarray:
        return self._current_TM

    @property
    def current_commodities(self) -> List[Commodity]:
        return traffic_to_commodity(self._current_TM)

    @property
    @abstractmethod
    def current_objective(self) -> float:
        """Return **current** objective."""

    @property
    def timeout(self) -> Optional[float]:
        """Per-TM solve timeout in seconds, `None` if the solver has none."""
        return None

    @property
    def current_capacity_infeasibility(self) -> Optional[float]:
        """
        Normalized capacity infeasibility of the **current** iterate:
        `max_e max(0, F_e / C_e - u) / u`, where `u` is the MLU (fixed to 1 for
        Max-Flow). `None` if the solver does not support it.
        """
        return None

    def set_current_TM_solve(self):
        self._last_tm_solve = time.perf_counter()

    def _regret_objective_gap(self) -> float:
        assert self._reference_trace is not None
        return self._reference_trace.get_relative_objective_gap(
            self.current_objective, self._tm_index
        )

    def _regret_capacity_infeasibility(self) -> float:
        val = self.current_capacity_infeasibility
        return 0.0 if val is None else float(val)

    def _record_regret_start(self, _: TELP) -> None:
        """`PostIteration` callback: record `(G_0, C_0)` on a TM's first iteration."""
        if self._regret_enabled and not self._first_solve and self._regret_start is None:
            self._regret_start = (
                self._regret_objective_gap(),
                self._regret_capacity_infeasibility()
            )
        return None

    def _setup_regret(self):
        eval_params = self._problem_description.eval_params
        self._regret_enabled = False
        if not eval_params.plot_regret:
            return
        missing = []
        if self.timeout is None:
            missing.append('solver has no timeout')
        if self._reference_trace is None:
            missing.append('no `trace_reference` given')
        if missing:
            print(as_warning(f'`plot_regret` ignored: {", ".join(missing)}.'))
            return
        self._regret_enabled = True
        if not self._regret_callback_registered:
            self.add_callback(SolverCallbackType.PostIteration, self._record_regret_start)
            self._regret_callback_registered = True

    def _record_regret_segment(self, runtime: float):
        T = self.timeout
        assert T is not None
        G = self._regret_objective_gap()
        C = self._regret_capacity_infeasibility()
        G_0, C_0 = self._regret_start if self._regret_start is not None else (G, C)
        tau = min(runtime, T)
        self._tracer.add_result("regret_trace", (tau, G_0, G, C_0, C))
        self._regret_start = None

    def add_callback(self, tpe: SolverCallbackType, cb: Callable[[TELP], Tuple[str, Any]]):
        self._tracer.add_callback(tpe, cb)
    
    @abstractmethod
    def _make_variables(self, *args, **kwargs):
        """Add required variables to the problem model"""

    @abstractmethod
    def _add_constraints(self, *args, **kwargs):
        """Add all constraints needed to the problem model"""

    @abstractmethod
    def _add_objective(self, *args, **kwargs):
        """Add the objective function to the problem model"""

    @abstractmethod
    def _update_constraits(self, tm: np.ndarray):
        """Update constraints given a new traffic matrix"""

    @abstractmethod
    def _update_objective(self, tm: np.ndarray):
        """Update the objective given a new traffic matrix"""

    def make_lp(self):
        self._tracer.execute_callbacks(self, SolverCallbackType.PreMake)
        self.report_problem_size()
        t_start = time.perf_counter()
        self._make_variables()
        self._add_constraints()
        self._add_objective()
        self._tracer.add_result("model_build_time", time.perf_counter() - t_start)
        self._tracer.execute_callbacks(self, SolverCallbackType.PostMake)
        if self.solution_dir is not None:
            eval_params = self.problem_description.eval_params
            self._solution_object = self.solution_cls(
                self.solution_dir,
                can_overwrite=eval_params.solution_can_rewrite,
                round=eval_params.solution_round
            )

    @abstractmethod
    def close(self):
        """Free and cleanup environment"""

    @abstractmethod
    def _solve_for_tm(self, tm: np.ndarray):
        """Solve for a given TM."""
    
    def solve_for_tm(self, tm: np.ndarray):
        """Solve for a given TM."""
        self._tracer.execute_callbacks(self, SolverCallbackType.PreTMSolve)
        self._update_constraits(tm)
        self._update_objective(tm)
        print(as_info(f"Total demand: {str_round(np.sum(tm), 1)}"))
        t_start = time.perf_counter()
        self._solve_for_tm(tm)
        runtime = self._last_tm_solve - t_start
        self._tracer.add_result("objective_trace", (self.current_objective, runtime))
        print(as_info(f"Solved in {str_round(runtime, 3)} seconds. Objective Value: {str_round(self.current_objective, 4)}"))
        if self._regret_enabled:
            # The first (cold-start) TM is excluded from regret
            if not self._first_solve:
                self._record_regret_segment(runtime)
            self._regret_start = None
        if not self._problem_description.eval_params.skip_checks:
            res = self.check()
            print(as_info(TECcheckSummary.from_check_result(res)))
            self._check_results.append(res)
        self._first_solve = False
        self._tracer.execute_callbacks(self, SolverCallbackType.PostTMSolve)

    def solve(self):
        """Solve for each matrix in sequence."""
        self._tracer.execute_callbacks(self, SolverCallbackType.PreSolve)
        self._setup_regret()
        t_start = time.perf_counter()
        for i, tm in enumerate(self._tm_generator):
            print(as_info(log_subsection_title(
                f"TM {i+1}/{self._problem_description.eval_params.sequence_length}"
            )))
            self._tm_index = i
            self._current_TM = tm
            self.solve_for_tm(tm)
            if self._reference_trace is not None:
                gap = self._reference_trace.get_objective_gap(
                    self.current_objective, i
                )
                print(as_info(f'Objective gap to reference: {gap:.2f}%'))
            if self.solution_dir is not None:
                self._solution_object.dump(self, tm, i)
        self._tracer.add_result("total_solve_time", time.perf_counter() - t_start)
        self._tracer.execute_callbacks(self, SolverCallbackType.PostSolve)
        if self._regret_enabled:
            segments = self._tracer.traces.get("regret_trace", [])
            if len(segments) == 0:
                print(as_warning('No regret segments recorded (only the cold-start TM was solved).'))
            else:
                from te.algorithms.regret import plot_regret
                plot_regret(
                    segments, self.timeout, title=self.alg_name,
                    path=self._problem_description.eval_params.regret_plot_path
                )
        if self._problem_description.eval_params.trace_out is not None:
            self._tracer.save(self._problem_description.eval_params.trace_out)

    def check(self) -> TECheckResult:
        """Performs sanity checks on the **current** solution."""
        assignments = self.current_assignment
        graph = self.graph
        commodity_list = self.current_commodities
        eval_params = self.problem_description.eval_params
        feasibility_tolerance = eval_params.feasibility_tolerance
        loop_tolerance = eval_params.loop_tolerance
        indexing = self._edge_indexing
        capacity = self._capacities
        effective_capacity = self._effective_capacity
        assert effective_capacity is not None
        is_non_neg, worst_offender = check_non_negativity(assignments, capacity, feasibility_tolerance)
        if not is_non_neg:
            print(as_fail(f"Solution has negative assignments. Worst offender is {worst_offender}!"))
        if not self._skip_loop_check:
            witness = (True, check_loop_free_assignment(
                assignments, graph, loop_tolerance
            ))
        else:
            witness = (False, None)
        if witness[1] is not None:
            print(as_fail(f"Solution contains a loop for commodity {witness[1]}!"))
        leaks = check_flow_leaks(
            assignments, graph, commodity_list,
            feasibility_tolerance, indexing
        )
        satisfaction = check_flow_satisfaction(
            assignments, graph, commodity_list,
            feasibility_tolerance, indexing
        )
        # Use effective capacity for the capacity constraint check ...
        congestions = check_capacity_constraint(
            assignments, graph, effective_capacity, feasibility_tolerance
        )
        return TECheckResult(
            loop_witness=witness,
            congestions=congestions,
            leaks=leaks,
            satisfaction=satisfaction,
            density=np.count_nonzero(
                np.clip(assignments, a_min=0, a_max=None)
            ) / assignments.size
        )


class TESolutionEncoder(ABC):
    """
    This class takes edge/path-based assignments and encodes them into a CSV
    file for each TM, in a lazy manner.
    """
    def __init__(self, solution_directory: str, can_overwrite: bool = True, round: Optional[int] = 8):
        """
        Initialize the solution object

        Arguments
        ---------
        solution_directory: str
            Path to the directory to write solution objects in
        can_overwrite: bool = True
            If `True`, will clear the solution directory if it exists and is non-empty
        round: Optional[int] = 8
            To make the output more readable (and smaller), rounds solutions
            values to 8 digits. If it rounds to 0, slightly negative values
            will be shown as `-0.0`
        """
        self._solution_directory = solution_directory
        if os.path.exists(solution_directory) and can_overwrite:
            import shutil
            print(as_warning(f'Deleting existing solution directory at {solution_directory}'))
            shutil.rmtree(solution_directory)
        os.makedirs(self._solution_directory)
        self._round = round

    @abstractmethod
    def encode_it(self, lp: TELP, tm: np.ndarray) -> Iterator[List[str]]:
        """Encode the solution into a string one line at a time"""

    def _numeric_to_str(self, num: float) -> str:
        if self._round is not None:
            return str_round(num, self._round)
        return str(num)

    def dump(self, lp: TELP, tm: np.ndarray, tm_iter: int):
        """
        Dump the solution of the current TM as it exists in a given `TELP`
        instance into the solution directory. Note that this can take time,
        so a TQDM spinner tracks progress.
        """
        path = os.path.join(self._solution_directory, f'solution_{tm_iter}.csv')
        spinner = TQDMSpinner('Writing Solution')
        with open(path, 'w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out)
            for line in self.encode_it(lp, tm):
                writer.writerow(line)
                spinner.update()


__all__ = [
    'SolverParams', 'TEEvaluationParams', 'TEObjective',
    'TECheckResult', 'TEProblemDescription', 'TELP',
    'TETracer', 'SolverCallbackType'
]