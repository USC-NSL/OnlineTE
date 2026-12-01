import heapq
import time
import numpy as np
import networkx as nx
import scipy.sparse as sp
from dataclasses import dataclass
from typing import Optional, Tuple, List, Literal, Dict, Any
from ortools.pdlp import solve_log_pb2
from ortools.pdlp.python import pdlp
from te.algorithms.formulations.helper import *
from te.algorithms.base import *
from te.traffic_models.base import traffic_to_demands
from te.path_providers import PathProvider, build_provider, get_scheme
from te.path_providers.sparse_ops import warm_start_jit, set_numba_thread_count_per_local_worker
from te.algorithms.sub_algorithms.path_based_pgd import PaddedPathBatch
from te.algorithms.sub_algorithms.admm import DistributedSharingWrapper, AdaptiveStepSizeParams
from te.algorithms.formulations.path_based.distributed.worker import PathBasedPGDSolver
from te.algorithms.formulations.path_based.solutions import PathBasedSolution
from utils.pdlp_utils import PDLPSolverParams, get_pdhg_params
from array_utils import set_global_precision, DOUBLE_PRECISION
from array_utils.cpu.types import *
from utils.logging import as_info, as_success, as_warning, TQDMSpinner
from topologies.utils import load_zoo_topology, set_random_capacities
from te.traffic_models.generators import attach_TM_class_parser, parse_and_get_TM


REGION_NAMES = ('Americas', 'Europe')


@dataclass(frozen=True)
class HierarchicalEvalParams(SolverParams):
    sequence_length: int = 20
    scale_factor: float = 1.0
    trace_reference: Optional[str] = None
    trace_out: Optional[str] = None
    solution_dir: Optional[str] = None


@dataclass(frozen=True)
class HierarchicalParams(SolverParams):
    PathFile: Optional[str] = 'paths_Cogentco.pkl'
    """Path to a `PathProvider` object for the *whole* topology"""
    NumberOfPathsPerCommodity: int = 16
    """Max number of available paths for each commodity"""
    Precision: Literal['double', 'single', 'half'] = DOUBLE_PRECISION
    """Floating point operation precision"""
    Rho: float = 1.0
    """Regional (sharing) ADMM step size"""
    Gamma: float = 1.0
    """Step size for solving the switch-level problems"""
    SwitchMaxIterations: int = 1000
    """Maximum gradient steps per switch update"""
    SwitchOptimalityTolerance: float = 1e-5
    """Relative Frank-Wolfe gap reduction per switch update"""
    # Hierarchy
    GlobalRho: float = 100.0
    """Global ADMM step size `beta`; region `i` uses `beta / K_i` (aggregate units)"""
    InnerMinRounds: int = 5
    """Minimum synchronous regional ADMM rounds per message to the global coordinator"""
    InnerMaxRounds: int = 25
    """Maximum synchronous regional ADMM rounds per message to the global coordinator"""
    GapTolerance: Optional[float] = None
    """
    Relative primal-dual gap each region must close, both to end an epoch and
    to stop; `None` uses the evaluation `optimality_tolerance`
    """
    ConsensusTolerance: Optional[float] = None
    """
    Normalized L1 infeasibility of the consensus constraints required to stop;
    `None` uses the evaluation `optimality_tolerance`
    """
    RegionalRhoMode: Literal['adaptive', 'reset', 'fixed'] = 'fixed'
    """
    Regional step size: residual balancing as in OnlineTE (`adaptive`), the
    same but reset to `Rho` at every epoch (`reset`), or constant (`fixed`)
    """
    MaxGlobalUpdates: int = 1000
    """Maximum number of global coordinator updates per TM"""
    # Asynchrony simulation (simulated clock in seconds)
    RegionSlowdown: Tuple[float, float] = (1.0, 1.0)
    """Per-region multiplier on the measured epoch compute time (Americas, Europe)"""
    Latency: Tuple[float, float] = (0.005, 0.040)
    """
    One-way network delay in seconds between each region and the global
    coordinator, which sits in the Americas (Americas, Europe). It applies to
    both the uplink (message) and the downlink (snapshot)
    """
    Jitter: float = 0.1
    """Relative uniform random jitter on each message's latency"""
    Synchronous: bool = False
    """
    Barrier mode: both regions start from the same snapshot and the
    coordinator waits for both messages before broadcasting; ignores `MaxLag`
    """
    MaxLag: int = 5
    """
    Maximum number of consecutive messages the global coordinator accepts from
    one region without hearing from the other; the fast region then blocks
    """
    AsyncSeed: int = 0
    """RNG seed for the latency jitter"""
    MLUWeight: Literal['proportional', 'equal'] = 'proportional'
    """MLU only: weight `alpha_i` of `u_i` in region `i`'s objective, `K_i / K` or `1 / 2`"""
    # Partition
    SplitLongitude: float = -30.0
    """Nodes west of this longitude belong to the Americas"""


def americas_europe_partition(graph: nx.DiGraph, split_longitude: float) -> np.ndarray:
    """
    Return the region (0 = Americas, 1 = Europe) of every node, indexed by its
    position in `graph.nodes()`. Nodes without coordinates take the majority
    region of their already-assigned neighbours, repeated until all are set.

    Note
    ----
    Deciding on _how_ topologies should be partitioned was out of scope and was
    left for future work. One of the reasons we picked Cogentco was because the
    partitioning is "trivial" in the sense that it naturally separates over two
    continents (Europe and America). This is the clustering we used for all the
    evaluations on this topology (see Fig.A.4 in the appendix).
    """
    nodes = list(graph.nodes())
    position = {n: i for i, n in enumerate(nodes)}
    region = np.full((len(nodes),), -1, dtype=np.int64)
    for n, data in graph.nodes(data=True):
        lon = data.get('Longitude')
        if lon is not None:
            region[position[n]] = 0 if float(lon) < split_longitude else 1
    while np.any(region < 0):
        progressed = False
        for n in nodes:
            if region[position[n]] >= 0:
                continue
            votes = [region[position[m]] for m in graph.successors(n) if region[position[m]] >= 0]
            if votes:
                region[position[n]] = int(np.round(np.mean(votes)))
                progressed = True
        if not progressed:
            raise RuntimeError('Could not assign a region to some uncoordinated nodes')
    cut = sum(1 for u, v in graph.edges() if region[position[u]] != region[position[v]])
    print(as_info(
        f'Partition: {REGION_NAMES[0]} = {int(np.sum(region == 0))} nodes | '
        f'{REGION_NAMES[1]} = {int(np.sum(region == 1))} nodes | '
        f'{cut} directed edges cross regions'
    ))
    return region


def slice_provider(provider: PathProvider, indices: np.ndarray) -> PathProvider:
    """A `PathProvider` holding only the given commodities, in that order."""
    _, N, T = provider.shape
    return PathProvider(
        shape=(len(indices), N, T),
        rows=[provider.rows[k] for k in indices],
        cols=[provider.cols[k] for k in indices],
        beta=np.ascontiguousarray(provider.beta[indices])
    )


def _flush_tiny(x: CPUArray, rel: float = 1e-12) -> np.ndarray:
    """
    Copy of `x` with entries below `rel * max(1, ||x||_inf)` set to exactly 0.
    ADMM quantities on edges a region never uses decay geometrically towards 0
    (down to ~1e-250), and opposing terms cancel to ~1e-23; handed to PDLP they
    only trigger its dynamic-range ("performance may suffer") warnings. This
    only exists to suppress these distracting warnings and provides no other
    benefits.
    """
    out = np.array(x, dtype=np.float64)
    out[np.abs(out) < rel * max(1.0, float(np.max(np.abs(out), initial=0.0)))] = 0.0
    return out


class ReserveQP:
    """
    Regional Z-step with the other region's reserve as a variable.
    Variables are `[Z_bar (N), R (N)]` (`Z_bar` in mean units, `R` aggregate):

        min  rho K / 2 ||Z_bar - F||^2 + beta / (2 K) ||K Z_bar - z||^2
             + beta / (2 K) ||R - r||^2
        s.t. K Z_bar + R <= 1,  R >= 0

    with the global targets `z = g_i - lambda_i` and `r = g_{-i} - eta_{-i}`.

    For MLU (`mlu=True`) there is one more variable `u >= 0`, the capacity row
    is `K Z_bar + R <= u`, and the objective gains
    `alpha u + beta / (2 K) (u - t_u)^2` with `t_u = u_bar - mu_i`.

    This is the low-dimensional Consensus problem we derive in section `D` of the
    appendix (in particular, page 21, second column, middle).
    """
    def __init__(
        self, num_edges: int, K: int, beta: float, feasibility_tolerance: float,
        optimality_tolerance: float = 1e-6, mlu: bool = False, alpha: float = 0.0
    ):
        self.N = num_edges
        self.K = K
        self.beta = beta
        self.mlu = mlu
        self.alpha = alpha
        self._pdlp_params = get_pdhg_params(
            PDLPSolverParams(Threads=1, Presolve=False),
            feasibility_tolerance=feasibility_tolerance,
            optimality_tolerance=optimality_tolerance,
            verbose=False
        )
        N = num_edges
        extra = 1 if mlu else 0
        LP = pdlp.QuadraticProgram()
        LP.variable_lower_bounds = np.concatenate([np.full((N,), -np.inf), np.zeros((N + extra,))])
        LP.variable_upper_bounds = np.full((2 * N + extra,), np.inf)
        blocks = [K * sp.identity(N), sp.identity(N)]
        if mlu:
            blocks.append(sp.csr_matrix(-np.ones((N, 1))))
        LP.constraint_matrix = sp.hstack(blocks).tocsc()
        LP.constraint_lower_bounds = np.full((N,), -np.inf)
        LP.constraint_upper_bounds = np.zeros((N,)) if mlu else np.ones((N,))
        LP.objective_offset = 0
        self._lp = LP
        self._result: Optional[pdlp.SolverResult] = None

    def update(self, F: CPUArray, rho: float, z: np.ndarray, r: np.ndarray, t_u: Optional[float] = None):
        N, K, beta = self.N, self.K, self.beta
        diagonal = [np.full((N,), K * (rho + beta)), np.full((N,), beta / K)]
        # The two parts of the `Z` term cancel on unused edges; flush their sum
        linear_Z = rho * K * np.asarray(F, dtype=np.float64) + beta * np.asarray(z, dtype=np.float64)
        linear = [-_flush_tiny(linear_Z), -beta / K * _flush_tiny(r)]
        if self.mlu:
            diagonal.append(np.array([beta / K]))
            linear.append(np.array([self.alpha - beta / K * t_u]))
        self._lp.set_objective_matrix_diagonal(np.concatenate(diagonal))
        self._lp.objective_vector = np.concatenate(linear)

    def solve(self):
        result = pdlp.primal_dual_hybrid_gradient(self._lp, self._pdlp_params)
        if result.solve_log.termination_reason != solve_log_pb2.TERMINATION_REASON_OPTIMAL:
            raise RuntimeError(
                'Regional QP did not terminate optimally: '
                f'{solve_log_pb2.TerminationReason.Name(result.solve_log.termination_reason)}'
            )
        self._result = result

    @property
    def current_Z_bar(self) -> CPUArray:
        return cpu_array(self._result.primal_solution[:self.N])
    @property
    def current_R(self) -> np.ndarray:
        return np.maximum(np.asarray(self._result.primal_solution[self.N:2 * self.N]), 0)
    @property
    def current_u(self) -> float:
        return float(self._result.primal_solution[2 * self.N]) if self.mlu else 1.0
    @property
    def current_pi(self) -> np.ndarray:
        # PDLP reports duals of active upper bounds as negative; `pi >= 0`
        return np.maximum(-np.asarray(self._result.dual_solution), 0)


class Region:
    """
    A regional coordinator together with its (collocated) switches.
    Internally, this is the synchronous OnlineTE sharing ADMM loop; its Z-step
    additionally decides the reserve for the other region (`ReserveQP`).
    """
    def __init__(
        self,
        index: int,
        commodities: np.ndarray,
        provider: PathProvider,
        capacities: np.ndarray,
        total_commodities: int,
        objective: TEObjective,
        params: HierarchicalParams,
        feasibility_tolerance: float,
        gap_tolerance: float,
        alpha: float = 0.0
    ):
        self.index = index
        self.gap_tolerance = gap_tolerance
        self.name = REGION_NAMES[index]
        self.commodities = commodities
        self.K = len(commodities)
        self._params = params
        self.mlu = objective == TEObjective.MLU
        N = len(capacities)
        path_batch = PaddedPathBatch.from_path_provider(
            provider=provider,
            capacities=cpu_array(capacities),
            scale_with_capacity=True
        )
        # Switches: unchanged OnlineTE worker solver
        self.pgd = PathBasedPGDSolver(
            demands=cpu_zeros((self.K,)) + 1,
            path_batch=path_batch,
            pgd_step=params.Gamma,
            pgd_iters=params.SwitchMaxIterations,
            capacities=cpu_array(capacities),
            objective=objective,
            total_numbar_of_commodities=total_commodities,
            optimality_tolerance=params.SwitchOptimalityTolerance
        )
        self.pgd_total_commodities = total_commodities
        # Regional sharing ADMM (same settings as `OnlineTECoordinator`)
        self.sharing = DistributedSharingWrapper(
            (N, self.K),
            params.Rho,
            None if params.RegionalRhoMode == 'fixed' else
            AdaptiveStepSizeParams(infeasibility_bound=5, multiplicative_factor=2, strike_count=3)
        )
        self.qp = ReserveQP(N, self.K, params.GlobalRho, feasibility_tolerance, mlu=self.mlu, alpha=alpha)
        # Global consensus state (aggregate units), kept on the region
        self.lam = np.zeros((N,))       # dual of Z_i = g_i
        self.eta = np.zeros((N,))       # dual of R_{-i} = g_{-i}
        self.Z = np.zeros((N,))         # own usage
        self.R = np.zeros((N,))         # reserve for the other region
        self.pi = np.zeros((N,))
        self.u = 1.0                    # regional utilization (MLU)
        self.mu = 0.0                   # dual of u_i = u_bar (MLU)
        self._u_bar = 1.0
        self._g: Tuple[np.ndarray, np.ndarray] = (np.zeros((N,)), np.zeros((N,)))
        self.epochs = 0
        self.last_rounds = 0
        self.last_residual = (np.inf, np.inf)
        # Primal-dual gap estimate of the regional (restricted) problem
        self._dual_term = 0.0
        self._dual_prices = np.zeros((N,))
        self.last_primal = np.nan
        self.last_dual = np.nan
        self.last_gap = np.inf

    @property
    def aggregate(self) -> CPUArray:
        """Normalized aggregate flow of this region's switches on every edge"""
        return self.sharing.X_mean * self.K

    def set_demands(self, demands: np.ndarray, first: bool):
        self.pgd.set_demands(cpu_array(demands))
        X_bar = self.pgd.X_bar
        if first:
            self.sharing.initialize(X_bar)
        else:
            self.sharing.refresh_mean_X(X_bar)
            self.sharing.reset()

    def prime(self, g: Tuple[np.ndarray, np.ndarray], u_bar: float):
        """Initial (synchronous) handshake with the global coordinator"""
        self._g = (np.array(g[0]), np.array(g[1]))
        self._u_bar = self.u = u_bar
        self.Z = np.array(g[self.index])
        self.R = np.array(g[1 - self.index])

    def _inner_round(self):
        PGD = self.pgd
        SHARING = self.sharing
        QP = self.qp
        # X-step (switches), as in `OnlineTEWorkerNode.do_nested_update`
        X_bar = PGD.update(SHARING.get_X_step_bias(), SHARING.step_size)
        norm_F_delta_X = PGD.norm_F_delta_X
        # Dual term with the current edge prices, as in `OnlineTEWorkerNode.do_nested_update`
        self._dual_prices = np.maximum(np.asarray(SHARING.unscaled_dual_var, dtype=np.float64), 0)
        self._dual_term = PGD.dual_objective_term(cpu_array(self._dual_prices))
        PGD.update_Y_tk_old()
        SHARING.record_mean_X_update(next_X_mean=X_bar, delta_X_frobenius=norm_F_delta_X)
        # Z-step (regional coordinator), with the reserve for the other region
        i = self.index
        QP.update(
            F=SHARING.get_Z_step_bias(), rho=SHARING.step_size,
            z=self._g[i] - self.lam, r=self._g[1 - i] - self.eta,
            t_u=self._u_bar - self.mu
        )
        QP.solve()
        SHARING.record_mean_Z_update(next_Z_mean=QP.current_Z_bar)
        SHARING.update_dual_var()
        SHARING.finalize_round()
        self._update_gap()

    def _update_gap(self):
        """
        OnlineTE's primal-dual gap estimate for the region's restricted problem,
        in which the other region's usage is replaced by the reserve `R_{-i}`:

        - Max-Flow: `p = -(1/K) total_flow` after scaling the paths to fit
          `1 - R`, and `d = -T(y) - y^T (1 - R)_+`;
        - MLU: `p = max_e (K_i X_bar + R)_e` and `d = (T(y) + y^T R) / 1^T y`;

        with `y = max(rho w, 0)` the regional sharing prices, which converge to
        the global edge prices `pi_A + pi_E`. With `R = 0` (and `1^T y = 1` for
        MLU) these are exactly the flat coordinator's formulas.
        """
        y = self._dual_prices
        R = self.qp.current_R
        load = np.asarray(self.aggregate, dtype=np.float64)
        if self.mlu:
            p = float(np.max(load + R))
            mass = float(np.sum(y))
            d = (self._dual_term + float(y @ R)) / mass if mass > 0 else 0.0
        else:
            residual = np.maximum(1 - R, 0)
            factor = np.ones_like(load)
            np.divide(residual, load, where=load > 0, out=factor)
            factor = np.clip(factor, 0, 1)
            p = -self.pgd.total_flow(cpu_array(factor)) / self.pgd_total_commodities
            d = -self._dual_term - float(y @ residual)
        self.last_primal, self.last_dual = p, d
        self.last_gap = abs(p - d) / abs(p) if p != 0 else np.inf

    def run_epoch(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """
        Receive a global snapshot, update the global duals, run synchronous
        regional rounds until the region's primal-dual gap is below
        `GapTolerance` (or `InnerMaxRounds`) and return the message.
        """
        i = self.index
        g = snapshot['g']
        self._g = g
        self._u_bar = snapshot['u_bar']
        # Global dual update with the freshly received snapshot
        if self.epochs > 0:
            self.lam += self.Z - g[i]
            self.eta += self.R - g[1 - i]
            if self.mlu:
                self.mu += self.u - self._u_bar
        self.last_residual = (float(np.linalg.norm(self.Z - g[i])), float(np.linalg.norm(self.R - g[1 - i])))
        params = self._params
        if params.RegionalRhoMode == 'reset' and self.epochs > 0:
            self.sharing.reset()
        self.last_rounds = 0
        while self.last_rounds < params.InnerMaxRounds:
            self._inner_round()
            self.last_rounds += 1
            if self.last_rounds >= params.InnerMinRounds and self.last_gap <= self.gap_tolerance:
                break
        self.Z = np.asarray(self.qp.current_Z_bar) * self.K
        self.R = self.qp.current_R
        self.pi = self.qp.current_pi
        self.u = self.qp.current_u
        self.epochs += 1
        return {
            'region': i,
            'epoch': self.epochs,
            'snapshot_version': snapshot['version'],
            'Z': self.Z + self.lam,
            'R': self.R + self.eta,
            'u': self.u + self.mu,
            # Raw values for the coordinator's stopping test
            'Z_raw': np.array(self.Z),
            'R_raw': np.array(self.R),
            'u_raw': self.u,
            'gap': self.last_gap
        }


class GlobalCoordinator:
    """
    Caches the latest message of each region and takes weighted means: global
    variable `g_j` has the copies `Z_j` (region `j`, weight `1 / K_j`) and
    `R_j` (region `-j`, weight `1 / K_{-j}`). No objective, no constraint.
    """
    def __init__(self, K: Tuple[int, int], g: Tuple[np.ndarray, np.ndarray], u_bar: float, mlu: bool):
        self.w = (1.0 / K[0], 1.0 / K[1])
        self.g = [np.array(g[0]), np.array(g[1])]
        self.u_bar = u_bar
        self.mlu = mlu
        # As if both regions had reported their primed state (zero duals)
        self.cache: List[Dict[str, Any]] = [
            {
                'Z': np.array(g[j]), 'R': np.array(g[1 - j]), 'u': u_bar, 'snapshot_version': 0,
                'Z_raw': np.array(g[j]), 'R_raw': np.array(g[1 - j]), 'u_raw': u_bar, 'gap': np.inf
            } for j in range(2)
        ]
        self.version = 0

    def on_message(self, message: Dict[str, Any]) -> int:
        """Record a message and update. Returns the staleness of the other cached message."""
        i = message['region']
        self.cache[i] = message
        w = self.w
        for j in range(2):
            own, other = self.cache[j], self.cache[1 - j]
            self.g[j] = (w[j] * own['Z'] + w[1 - j] * other['R']) / (w[j] + w[1 - j])
        if self.mlu:
            self.u_bar = (w[0] * self.cache[0]['u'] + w[1] * self.cache[1]['u']) / (w[0] + w[1])
        self.version += 1
        return self.version - 1 - self.cache[1 - i]['snapshot_version']

    def consensus_infeasibility(self) -> float:
        """
        Normalized L1 infeasibility of the consensus constraints, from the latest
        messages: `(||Z_A - R_A||_1 + ||Z_E - R_E||_1) / (||Z_A||_1 + ||Z_E||_1)`,
        and for MLU the max with `|u_A - u_E| / u_bar`
        """
        A, E = self.cache
        num = float(np.sum(np.abs(A['Z_raw'] - E['R_raw'])) + np.sum(np.abs(E['Z_raw'] - A['R_raw'])))
        den = float(np.sum(np.abs(A['Z_raw'])) + np.sum(np.abs(E['Z_raw'])))
        out = num / max(den, 1e-12)
        if self.mlu:
            out = max(out, abs(A['u_raw'] - E['u_raw']) / max(self.u_bar, 1e-12))
        return out

    def converged(self, gap_tolerance: float, consensus_tolerance: float) -> bool:
        """Each region closed its gap and the consensus constraints hold (latest messages only)"""
        gaps_closed = all(m['gap'] <= gap_tolerance for m in self.cache)
        return gaps_closed and self.consensus_infeasibility() <= consensus_tolerance

    def snapshot(self) -> Dict[str, Any]:
        return {
            'g': (np.array(self.g[0]), np.array(self.g[1])),
            'u_bar': self.u_bar,
            'version': self.version
        }


class HierarchicalPathBasedTE(TELP[HierarchicalParams]):
    """
    This is an extension of the path-based synchronous solver.
    It is mostly unncessary, but we are adding it for some extra logging
    functionalities that would not be possible just with callabcks.
    """
    def __init__(self, problem_description: TEProblemDescription, solver_params: HierarchicalParams) -> None:
        super().__init__(problem_description, solver_params)
        self._skip_loop_check = True
        self._solution_cls = PathBasedSolution
        self._splits: Optional[np.ndarray] = None
        self._objective_value: float = 0.0
        self._rng = np.random.default_rng(solver_params.AsyncSeed)
        self._regions: List[Region] = []
        self._global: Optional[GlobalCoordinator] = None
        self._initialize()

    def _initialize(self):
        params = self._solver_params
        M = self.number_of_nodes
        K = self.number_of_commodities
        N = self.number_of_edges
        # Partition and commodity ownership (by source node)
        node_region = americas_europe_partition(self.graph, params.SplitLongitude)
        source = np.arange(K) // (M - 1)
        commodity_region = node_region[source]
        # Paths for the whole topology, sliced per region
        if params.PathFile is not None:
            provider = PathProvider.load(params.PathFile)
        else:
            provider = build_provider(
                T=params.NumberOfPathsPerCommodity, graph=self.graph,
                per_commodity_provider=get_scheme(), edge_indexing=self._edge_indexing
            )
        assert provider.shape[0] == K and provider.shape[1] == N, 'Wrong path file for this topology!'
        if provider.T > params.NumberOfPathsPerCommodity:
            provider.reduce_max_path(params.NumberOfPathsPerCommodity)
        self._T = provider.T
        warm_start_jit()
        self._gap_tolerance = params.GapTolerance if params.GapTolerance is not None else self.optimality_tolerance
        self._consensus_tolerance = params.ConsensusTolerance \
            if params.ConsensusTolerance is not None else self.optimality_tolerance
        for i in range(2):
            idx = np.flatnonzero(commodity_region == i)
            alpha = len(idx) / K if params.MLUWeight == 'proportional' else 0.5
            self._regions.append(Region(
                index=i,
                commodities=idx,
                provider=slice_provider(provider, idx),
                capacities=self._capacities,
                total_commodities=K,
                objective=self.objective,
                params=params,
                feasibility_tolerance=self.feasibility_tolerance,
                gap_tolerance=self._gap_tolerance,
                alpha=alpha
            ))
            print(as_info(f'Region {REGION_NAMES[i]}: {len(idx)} commodities'))

    @property
    def alg_name(self) -> str:
        return 'Path-Based Hierarchical (2 regions, Cogentco)'

    @property
    def current_objective(self) -> float:
        return self._objective_value

    @property
    def splits(self) -> np.ndarray:
        return self._splits

    def _make_variables(self):
        pass
    def _add_constraints(self):
        pass
    def _add_objective(self):
        pass
    def _update_objective(self, tm: np.ndarray):
        pass

    def close(self):
        pass

    def _combined_aggregate(self) -> np.ndarray:
        return np.asarray(self._regions[0].aggregate + self._regions[1].aggregate)

    def _load_factor(self) -> np.ndarray:
        total = self._combined_aggregate()
        out = np.zeros_like(total)
        np.divide(1, total, where=total > 0, out=out)
        return cpu_array(np.clip(out, 0, 1))

    def _evaluate(self) -> float:
        """
        Objective of the routing the regions decided on (switch-side flows): the
        max load for MLU, the total flow after making it feasible for Max-Flow
        """
        if self.objective == TEObjective.MLU:
            return float(np.max(self._combined_aggregate()))
        load_factor = self._load_factor()
        total = sum(R.pgd.total_flow(load_factor) for R in self._regions)
        return -total / self.number_of_commodities

    def _disagreement(self) -> Tuple[float, float]:
        """`||Z_A - R_A||_inf` and `||Z_E - R_E||_inf`: each region's usage vs. the other's reserve for it"""
        A, E = self._regions
        return float(np.max(np.abs(A.Z - E.R))), float(np.max(np.abs(E.Z - A.R)))

    def _update_constraits(self, tm: np.ndarray):
        demands = traffic_to_demands(tm)
        for R in self._regions:
            R.set_demands(demands[R.commodities], self.first_solve)
        if self.first_solve:
            # Initial synchronous handshake: usages and reserves are the initial flows
            g = tuple(np.asarray(R.aggregate, dtype=np.float64) for R in self._regions)
            mlu = self.objective == TEObjective.MLU
            u_bar = float(np.max(self._combined_aggregate())) if mlu else 1.0
            self._global = GlobalCoordinator((self._regions[0].K, self._regions[1].K), g, u_bar, mlu)
            for R in self._regions:
                R.prime(g, u_bar)

    def _latency(self, i: int) -> float:
        """One-way delay between region `i` and the coordinator, with jitter"""
        params = self._solver_params
        return params.Latency[i] * (1 + params.Jitter * self._rng.uniform(-1, 1))

    def _timed_epoch(self, R: Region, snapshot: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        """Run an epoch and return its message and simulated cost (measured seconds x slowdown)"""
        tic = time.perf_counter()
        message = R.run_epoch(snapshot)
        cost = (time.perf_counter() - tic) * self._solver_params.RegionSlowdown[R.index]
        return message, cost

    def _converged(self) -> bool:
        return self._global.converged(self._gap_tolerance, self._consensus_tolerance)

    def _solve_for_tm(self, tm: np.ndarray):
        """
        Discrete-event simulation on a clock in seconds. Regions run one after
        the other in this process, but each epoch is timed on its own and placed
        on that region's timeline, as if the regions ran on separate machines:

        - an epoch started at `t` arrives at the coordinator at `t + cost_i + L_i`;
        - the coordinator update (measured) ends at `t'`, and the new snapshot
          reaches region `i` at `t' + L_i`;
        - async: a region `MaxLag` messages ahead parks until the other reports;
        - `Synchronous`: both regions start from the same snapshot and the
          coordinator waits for both messages (round time `max_i 2 L_i + cost_i`).
        """
        params = self._solver_params
        GLOBAL = self._global
        regions = self._regions
        sync = params.Synchronous
        for R in regions:
            R.epochs = 0
        # Discrete-event loop: (time, sequence, kind, region, payload)
        events: List[Tuple[float, int, str, int, Any]] = []
        sequence = 0
        def push(t: float, kind: str, i: int, payload: Any):
            nonlocal sequence
            heapq.heappush(events, (t, sequence, kind, i, payload))
            sequence += 1
        def send_snapshot(t: float, i: int, snapshot: Dict[str, Any]):
            delay = self._latency(i)
            network[i] += delay
            push(t + delay, 'start', i, snapshot)
        parked = [False, False]
        park_time = [0.0, 0.0]
        # Consecutive messages from each region since the other's last message
        lag = [0, 0]
        # Per-region time accounting (simulated seconds)
        busy = [0.0, 0.0]
        network = [0.0, 0.0]
        blocked = [0.0, 0.0]
        last_cost = [0.0, 0.0]
        coordinator_time = 0.0
        epoch_rounds: List[int] = []
        records: List[Dict[str, Any]] = []
        # Barrier mode: messages of the current round, with their arrival times
        inbox: List[Optional[Tuple[float, Dict[str, Any]]]] = [None, None]
        updates = 0
        converged = False
        sim_time = 0.0

        def record(t: float, i: int, staleness: int, progress_bar) -> bool:
            """Log the state after a coordinator update; return whether to stop"""
            value = self._evaluate()
            disagreement = self._disagreement()
            consensus = GLOBAL.consensus_infeasibility()
            records.append({
                'time': t, 'region': i, 'objective': value,
                'usage_residual': [regions[0].last_residual[0], regions[1].last_residual[0]],
                'reserve_residual': [regions[0].last_residual[1], regions[1].last_residual[1]],
                'disagreement': list(disagreement),
                'consensus_infeasibility': consensus,
                'regional_gap': [regions[0].last_gap, regions[1].last_gap],
                'regional_primal': [regions[0].last_primal, regions[1].last_primal],
                'regional_dual': [regions[0].last_dual, regions[1].last_dual],
                'staleness': staleness,
                'lag': list(lag),
                'inner_rounds': [regions[0].last_rounds, regions[1].last_rounds],
                'epoch_compute': list(last_cost),
                'busy': list(busy),
                'blocked': list(blocked),
                'network': list(network),
                'regional_rho': [regions[0].sharing.step_size, regions[1].sharing.step_size],
                'price_mass': [float(np.sum(regions[0].pi)), float(np.sum(regions[1].pi))],
                'lambda_norm': [float(np.linalg.norm(regions[0].lam)), float(np.linalg.norm(regions[1].lam))],
                'eta_norm': [float(np.linalg.norm(regions[0].eta)), float(np.linalg.norm(regions[1].eta))],
                'max_load': float(np.max(self._combined_aggregate())),
                'regional_u': [regions[0].u, regions[1].u],
                'global_u': GLOBAL.u_bar,
                'mu': [regions[0].mu, regions[1].mu]
            })
            progress_bar.set_postfix({
                'Obj.': f'{value:.4f}',
                'Gap': f'{regions[0].last_gap:.2%}/{regions[1].last_gap:.2%}',
                'Cons.': f'{consensus:.2e}',
                **({'u_A/u_E/u': f'{regions[0].u:.3f}/{regions[1].u:.3f}/{GLOBAL.u_bar:.3f}'}
                   if GLOBAL.mlu else {}),
                'Epochs': f'{regions[0].epochs}/{regions[1].epochs}',
                'Rounds': f'{regions[0].last_rounds}/{regions[1].last_rounds}',
                'Stale': staleness,
                'T': f'{t:.2f}s'
            })
            progress_bar.update()
            return self._converged()

        snapshot = GLOBAL.snapshot()
        for R in regions:
            send_snapshot(0.0, R.index, snapshot)
        with TQDMSpinner('Hierarchical') as progress_bar:
            while events:
                t, _, kind, i, payload = heapq.heappop(events)
                R = regions[i]
                if kind == 'start':
                    if not sync and lag[i] >= params.MaxLag:
                        # Bounded lag: block until the other region reports in
                        parked[i] = True
                        park_time[i] = t
                        continue
                    message, cost = self._timed_epoch(R, payload)
                    busy[i] += cost
                    last_cost[i] = cost
                    epoch_rounds.append(R.last_rounds)
                    delay = self._latency(i)
                    network[i] += delay
                    push(t + cost + delay, 'arrive', i, message)
                elif kind == 'arrive':
                    if sync:
                        inbox[i] = (t, payload)
                        if inbox[1 - i] is None:
                            continue
                        # Both messages are in: the first one waited at the coordinator
                        j = 1 - i
                        blocked[j] += t - inbox[j][0]
                        tic = time.perf_counter()
                        for k in (j, i):
                            GLOBAL.on_message(inbox[k][1])
                        snapshot = GLOBAL.snapshot()
                        dt = time.perf_counter() - tic
                        inbox = [None, None]
                        updates += 2
                        staleness, who = 0, -1
                    else:
                        tic = time.perf_counter()
                        staleness = GLOBAL.on_message(payload)
                        snapshot = GLOBAL.snapshot()
                        dt = time.perf_counter() - tic
                        lag[i] += 1
                        lag[1 - i] = 0
                        updates += 1
                        who = i
                    coordinator_time += dt
                    t_out = t + dt
                    sim_time = t_out
                    if record(t_out, who, staleness, progress_bar):
                        converged = True
                        break
                    if updates >= params.MaxGlobalUpdates:
                        break
                    if sync:
                        for k in range(2):
                            send_snapshot(t_out, k, snapshot)
                    else:
                        send_snapshot(t_out, i, snapshot)
                        if parked[1 - i]:
                            parked[1 - i] = False
                            blocked[1 - i] += t_out - park_time[1 - i]
                            send_snapshot(t_out, 1 - i, snapshot)
                else:
                    raise ValueError(kind)
        if converged:
            print(as_success(f'Converged after {updates} global updates'))
        else:
            print(as_warning(f'Stopped after {updates} global updates without convergence'))
        staleness = [rec['staleness'] for rec in records]
        capped = sum(1 for r in epoch_rounds if r >= params.InnerMaxRounds)
        if sync:
            lag_info = 'Synchronous (barrier)'
        else:
            hit = sum(1 for rec in records if max(rec['lag']) >= params.MaxLag)
            lag_info = (f'Max lag = {max(max(rec["lag"]) for rec in records)} '
                        f'(limit {params.MaxLag}), hit {hit} times')
        print(as_info(
            f'Inner rounds per epoch: mean = {np.mean(epoch_rounds):.1f}, max = {np.max(epoch_rounds)} | '
            f'{lag_info} | Epochs at InnerMaxRounds: {capped}/{len(epoch_rounds)}'
        ))
        print(as_info(
            f'Epochs: {REGION_NAMES[0]} = {regions[0].epochs}, {REGION_NAMES[1]} = {regions[1].epochs} | '
            f'Staleness mean = {np.mean(staleness):.2f}, max = {np.max(staleness)} | '
            f'Regional gap: {REGION_NAMES[0]} = {regions[0].last_gap:.3%}, {REGION_NAMES[1]} = {regions[1].last_gap:.3%} | '
            f'Consensus infeasibility (L1) = {GLOBAL.consensus_infeasibility():.2e}'
            + (f' | Regional u = {regions[0].u:.4f}/{regions[1].u:.4f}, global u = {GLOBAL.u_bar:.4f}' if GLOBAL.mlu else '')
        ))
        timing = ', '.join(
            f'{REGION_NAMES[k]}: busy {busy[k]:.2f}s ({busy[k] / max(sim_time, 1e-12):.0%}), '
            f'network {network[k]:.2f}s, blocked {blocked[k]:.2f}s'
            for k in range(2)
        )
        print(as_info(
            f'Simulated time = {sim_time:.2f}s (latency {params.Latency[0] * 1e3:.0f}/{params.Latency[1] * 1e3:.0f} ms) | '
            f'{timing} | coordinator {coordinator_time:.3f}s'
        ))
        self._tracer.add_result('hierarchical_updates', records)
        self._tracer.add_result('hierarchical_sim_time', sim_time)
        self._objective_value = self._evaluate()
        self._set_solution()

    def _set_solution(self):
        self.set_current_TM_solve()
        K = self.number_of_commodities
        X_ek = np.zeros((self.number_of_edges, K))
        splits = np.zeros((self._T, K))
        for R in self._regions:
            X_ek[:, R.commodities] = np.asarray(R.pgd.X_ek) * self._capacities[:, None]
            splits[:, R.commodities] = np.asarray(R.pgd.Y_tk)
        self._X_ek = X_ek
        self._splits = splits
        if self.objective == TEObjective.MLU:
            self._effective_capacity = self._capacities * self._objective_value
        else:
            # `_evaluate` already made the splits capacity feasible
            self._effective_capacity = self._capacities


if __name__ == '__main__':
    import jsonargparse
    parser = jsonargparse.ArgumentParser('Path-Based Hierarchical TE (2 regions, Cogentco)')
    parser.add_argument('--config', action='config')
    parser.add_argument('--tm-seed', type=Optional[int], help='RNG seed for generating traffic matrix sequences')
    parser.add_argument('--topo-seed', type=Optional[int], help='RNG seed for generating topology capacities')
    parser.add_argument('--objective', type=TEObjective, default=TEObjective.MAX_FLOW, help='MAX_FLOW or MLU')
    parser.add_class_arguments(HierarchicalEvalParams, 'EvaluationParams')
    attach_TM_class_parser(parser)
    parser.add_class_arguments(HierarchicalParams, 'SolverParams', help='Hierarchical solver parameters')

    args = parser.parse_args()
    tm_seed = args.tm_seed
    initial_tm_seed = args.initial_tm_seed
    topo_seed = args.topo_seed
    print(as_info(f'RNG Seeds:\tTopo:{topo_seed}\tTM:{tm_seed}'))
    # Other eval params
    eval_params: HierarchicalEvalParams = HierarchicalEvalParams.make_from_args(args.EvaluationParams)
    # Graph
    graph = load_zoo_topology('Cogentco')
    set_random_capacities(graph, topo_seed)
    tm_generator = parse_and_get_TM(
        tm_seed=tm_seed, tm_count=eval_params.sequence_length,
        scale_factor=eval_params.scale_factor, graph=graph,
        initial_tm_seed=initial_tm_seed,
        args=args
    )
    print(as_info(f"Using TM Class `{tm_generator.type()}` With Parameters:\n{tm_generator.params}"))
    # Problem description object
    problem = TEProblemDescription(
        objective=args.objective,
        eval_params=TEEvaluationParams(
            scale_factor=eval_params.scale_factor,
            sequence_length=eval_params.sequence_length,
            trace_reference=eval_params.trace_reference,
            trace_out=eval_params.trace_out,
            solution_dir=eval_params.solution_dir
        ),
        graph=graph,
        tm_generator=tm_generator
    )
    # Solver Params
    solver_params = HierarchicalParams.make_from_args(args.SolverParams)
    # Housekeeping
    set_numba_thread_count_per_local_worker(1)
    set_global_precision(solver_params.Precision)
    # Solve step
    solve_te_and_check(problem, HierarchicalPathBasedTE, solver_params)
