import copy
import json
import time
import numpy as np
import networkx as nx
from typing import Optional, List, Tuple, Dict, Any
from te.algorithms.base import TEObjective, TEEvaluationParams
from te.traffic_models.base import traffic_to_demands
from te.traffic_models.generators import attach_TM_class_parser, parse_and_get_TM
from te.path_providers import PathProvider, build_provider, get_scheme
from te.path_providers.sparse_ops import warm_start_jit, set_numba_thread_count_per_local_worker
from te.algorithms.sub_algorithms.path_based_pgd import PaddedPathBatch
from te.algorithms.sub_algorithms.admm import DistributedSharingWrapper, AdaptiveStepSizeParams
from te.algorithms.sub_algorithms.capacity_qp import CapacityQP, CapacityQPMode
from te.algorithms.formulations.path_based.distributed.worker import PathBasedPGDSolver
from te.algorithms.formulations.path_based.distributed.solver_params import PathBasedOnlineTEParameters
from array_utils import set_global_precision
from array_utils.cpu.types import *
from topologies.utils import load_zoo_topology, set_random_capacities, get_edge_indexing
from utils.logging import as_info, as_success, as_warning, as_fail, log_subsection_title, TQDMSpinner


class OnlineTEState:
    """
    Path-based OnlineTE with every commodity in one switch solver.
    `sharing` and `qp` may be passed in to keep the edge state across a
    topology change.

    This allows us to "play" with the topology without having to create
    full new coordinator instances.
    """
    def __init__(
        self,
        provider: PathProvider,
        capacities: np.ndarray,
        demands: np.ndarray,
        objective: TEObjective,
        params: PathBasedOnlineTEParameters,
        feasibility_tolerance: float,
        initial_splits: Optional[np.ndarray] = None,
        sharing: Optional[DistributedSharingWrapper] = None,
        qp: Optional[CapacityQP] = None
    ):
        K, N, _ = provider.shape
        self.K, self.N = K, N
        self.objective = objective
        self.provider = provider
        batch = PaddedPathBatch.from_path_provider(
            provider=provider, capacities=cpu_array(capacities), scale_with_capacity=True
        )
        self.pgd = PathBasedPGDSolver(
            demands=cpu_array(demands),
            path_batch=batch,
            pgd_step=params.Gamma,
            pgd_iters=params.SwitchMaxIterations,
            capacities=cpu_array(capacities),
            objective=objective,
            total_numbar_of_commodities=K,
            optimality_tolerance=params.SwitchOptimalityTolerance
        )
        if initial_splits is not None:
            # Switches keep their surviving splits (benchmark-only shortcut)
            self.pgd._Y_tk = cpu_array(initial_splits).astype(self.pgd._Y_tk.dtype)
            self.pgd._Y_tk_old = cpu_array(self.pgd._Y_tk)
            self.pgd._Y_tk_feasible = None
        X_bar = self.pgd.X_bar
        if sharing is None:
            sharing = DistributedSharingWrapper(
                (N, K), params.Rho,
                AdaptiveStepSizeParams(infeasibility_bound=5, multiplicative_factor=2, strike_count=3)
            )
            sharing.initialize(X_bar)
        else:
            # As `OnlineTECoordinator` does between TMs: keep Z and the duals
            sharing.refresh_mean_X(X_bar)
            sharing.reset()
        self.sharing = sharing
        if qp is None:
            qp = CapacityQP(
                mode=CapacityQPMode.SHARING, rho=params.Rho, num_edges=N, num_commodities=K,
                feasibility_tolerance=feasibility_tolerance, objective=objective, beta=0
            )
            qp.build()
        self.qp = qp
        self.load_factor = cpu_zeros((N,))
        self.total_flow = 0.0

    def _set_load_factor(self, total: np.ndarray):
        self.load_factor.fill(0)
        np.divide(1, total, where=total > 0, out=self.load_factor)
        np.clip(self.load_factor, 0, 1, out=self.load_factor)

    @property
    def edge_utilization(self) -> np.ndarray:
        """Utilization of every edge under the switches' current splits"""
        return np.asarray(self.pgd.X_bar, dtype=np.float64) * self.K

    def evaluate(self) -> float:
        """Objective of the current splits, without any further iteration"""
        load = self.edge_utilization
        if self.objective == TEObjective.MLU:
            return float(np.max(load))
        self._set_load_factor(cpu_array(load))
        return -self.pgd.total_flow(self.load_factor) / self.K

    def step(self) -> Tuple[float, float]:
        """One OnlineTE round. Returns `(primal objective, relative gap)`."""
        PGD, SHARING, QP, K = self.pgd, self.sharing, self.qp, self.K
        # X-step (switches)
        edge_dual = SHARING.unscaled_dual_var
        X_bar = PGD.update(SHARING.get_X_step_bias(), SHARING.step_size)
        norm_F_delta_X = PGD.norm_F_delta_X
        dual_term = PGD.dual_objective_term(edge_dual)
        PGD.update_Y_tk_old()
        if self.objective == TEObjective.MAX_FLOW:
            self.total_flow = PGD.total_flow(self.load_factor)
        SHARING.record_mean_X_update(next_X_mean=X_bar, delta_X_frobenius=norm_F_delta_X)
        self._set_load_factor(X_bar * K)
        if self.objective == TEObjective.MLU:
            dual = dual_term
        else:
            dual = -dual_term - float(np.sum(edge_dual))
        # Z-step (coordinator)
        QP.update_F_m(SHARING.get_Z_step_bias(), SHARING.step_size)
        QP.solve()
        SHARING.record_mean_Z_update(next_Z_mean=QP.current_Z)
        SHARING.update_dual_var()
        SHARING.finalize_round()
        if self.objective == TEObjective.MLU:
            primal = float(np.max(K * SHARING.X_mean))
        else:
            primal = -self.total_flow / K
        gap = abs(dual - primal) / abs(primal) if primal != 0 else np.inf
        return primal, gap

    def run_until(self, tolerance: float, max_iters: int, label: str) -> Dict[str, Any]:
        records = []
        start = time.perf_counter()
        primal, gap = np.nan, np.inf
        converged = False
        with TQDMSpinner(label) as bar:
            for it in range(1, max_iters + 1):
                primal, gap = self.step()
                records.append({'iter': it, 'time': time.perf_counter() - start, 'objective': primal, 'gap': gap})
                bar.set_postfix({'Obj.': f'{primal:.4f}', 'Gap': f'{gap:.2%}', 'Rho': f'{self.sharing.step_size:.2f}'})
                bar.update()
                if it > 1 and gap < tolerance:
                    converged = True
                    break
        elapsed = time.perf_counter() - start
        (print(as_success(f'{label}: converged in {len(records)} rounds, {elapsed:.1f} s')) if converged else
         print(as_warning(f'{label}: stopped at {len(records)} rounds without convergence (gap {gap:.2%})')))
        return {
            'objective': primal, 'gap': gap, 'iterations': len(records),
            'time': elapsed, 'converged': converged, 'records': records
        }


def undirected_links(graph: nx.DiGraph) -> List[Tuple[int, int]]:
    return sorted({(min(u, v), max(u, v)) for u, v in graph.edges()})


def parse_links(spec: str, graph: nx.DiGraph) -> List[Tuple[int, int]]:
    links = []
    for item in spec.split(','):
        u, v = (int(x) for x in item.strip().split('-'))
        if not graph.has_edge(u, v):
            raise ValueError(f'Link {u}-{v} is not in the topology')
        links.append((u, v))
    return links


def pick_busiest_links(
    graph: nx.DiGraph, indexing: Dict, utilization: np.ndarray, count: int, provider: PathProvider
) -> List[Tuple[int, int]]:
    """The `count` most used links whose failure leaves every commodity at least one path"""
    def load(link):
        u, v = link
        return max(utilization[indexing[(u, v)]], utilization[indexing[(v, u)]])
    dead = np.zeros((graph.number_of_edges(),), dtype=bool)
    chosen = []
    for u, v in sorted(undirected_links(graph), key=load, reverse=True):
        if len(chosen) == count:
            break
        trial = dead.copy()
        trial[[indexing[(u, v)], indexing[(v, u)]]] = True
        if pathless_commodities(provider, trial) == 0:
            dead = trial
            chosen.append((u, v))
        else:
            print(as_warning(f'Skipping {u}-{v}: some commodities would lose all their paths'))
    if len(chosen) < count:
        print(as_warning(f'Only {len(chosen)} links can fail without leaving a commodity pathless'))
    return chosen


def alive_paths(provider: PathProvider, dead: np.ndarray, k: int) -> np.ndarray:
    """Indices of commodity `k`'s paths that avoid every dead edge"""
    r, c = provider.rows[k], provider.cols[k]
    bad = np.zeros((provider.T,), dtype=bool)
    bad[c[dead[r]]] = True
    return np.flatnonzero(~bad[:int(provider.beta[k])])


def pathless_commodities(provider: PathProvider, dead: np.ndarray) -> int:
    """Number of commodities whose every path crosses a dead edge"""
    return sum(len(alive_paths(provider, dead, k)) == 0 for k in range(provider.shape[0]))


def prune_provider(
    provider: PathProvider, failed_ids: np.ndarray
) -> Tuple[PathProvider, np.ndarray, Dict[str, int]]:
    """
    Remove the paths that cross a failed edge and renumber the survivors. No
    path is added: every commodity must keep at least one path.

    Returns the new provider, the index arrays `(old_t, new_t, k)` that map
    surviving splits, and some counts.
    """
    K, N, _ = provider.shape
    dead = np.zeros((N,), dtype=bool)
    dead[failed_ids] = True
    pruned = copy.deepcopy(provider)
    old_t, new_t, owner = [], [], []
    lost_paths = 0
    hit = 0
    pathless = 0
    for k in range(K):
        alive = alive_paths(provider, dead, k)
        if len(alive) == 0:
            pathless += 1
            continue
        lost = np.setdiff1d(np.arange(int(provider.beta[k])), alive)
        # Highest index first, so the lower indices stay valid
        for t in lost[::-1]:
            pruned.drop_path(k, int(t))
        lost_paths += len(lost)
        hit += len(lost) > 0
        old_t.append(alive)
        new_t.append(np.arange(len(alive)))
        owner.append(np.full((len(alive),), k))
    if pathless > 0:
        raise ValueError(
            f'{pathless} commodities lose all their paths; the failure makes the problem infeasible'
        )
    mapping = np.stack([np.concatenate(old_t), np.concatenate(new_t), np.concatenate(owner)])
    stats = {
        'paths_lost': int(lost_paths), 'paths_total': int(np.sum(provider.beta)),
        'commodities_hit': int(hit)
    }
    return pruned, mapping, stats


def FRR_splits(old_splits: np.ndarray, mapping: np.ndarray, new_beta: np.ndarray) -> np.ndarray:
    """
    Splits right after the failure. Each commodity keeps its total rate, and the
    rate of its dead paths moves to the surviving ones in proportion to what
    they already carried. This is the Fast-Reroute (FRR) heuristic (as it is
    described in the "One WAN is Better Than Two" paper).
    
    Example
    -------
    We have four paths, split as:
        0.2 | 0.2 | 0.2 | 0.4
    If the first path goes down, we get:
        X  | 0.25 | 0.25 | 0.5
    """
    old_splits = np.asarray(old_splits)
    out = np.zeros_like(old_splits)
    old_t, new_t, k = mapping
    out[new_t, k] = old_splits[old_t, k]
    old_total = old_splits.sum(axis=0)
    kept = out.sum(axis=0)
    scale = np.zeros_like(kept)
    np.divide(old_total, kept, where=kept > 0, out=scale)
    out *= scale[None, :]
    for kk in np.flatnonzero((kept <= 0) & (old_total > 0)):
        out[:new_beta[kk], kk] = old_total[kk] / new_beta[kk]
    return out


def reported(objective: TEObjective, value: float) -> float:
    """The quantity users read: MLU, or the mean flow (the Max-Flow objective is its negative)"""
    return value if objective == TEObjective.MLU else -value


def describe(objective: TEObjective, value: float) -> str:
    name = 'MLU' if objective == TEObjective.MLU else 'mean flow'
    return f'{name} = {reported(objective, value):.4f}'


if __name__ == '__main__':
    import jsonargparse
    parser = jsonargparse.ArgumentParser('Link failures with path-based OnlineTE (Random K-failures or explicit)')
    parser.add_argument('--config', action='config')
    parser.add_argument('--topo-name', type=str, help='Topology name')
    parser.add_argument('--tm-seed', type=Optional[int], help='RNG seed for the traffic matrix')
    parser.add_argument('--topo-seed', type=Optional[int], help='RNG seed for link capacities')
    parser.add_argument('--objective', type=TEObjective, default=TEObjective.MAX_FLOW, help='Max-Flow or MLU')
    parser.add_argument('--num-failures', type=int, default=3, help='Fail the k most used links (ignored with --fail-links)')
    parser.add_argument('--fail-links', type=Optional[str], help='Links to fail, e.g. "3-17,40-41" (both directions)')
    parser.add_argument('--max-iters', type=int, default=2000, help='Round cap for each solve')
    parser.add_argument('--trace-out', type=Optional[str], default='link_failure.json', help='Per-round records (JSON)')
    parser.add_class_arguments(TEEvaluationParams, 'EvaluationParams')
    attach_TM_class_parser(parser)
    parser.add_class_arguments(PathBasedOnlineTEParameters, 'SolverParams')
    # Same tolerance and precision as the repository's OnlineTE configs
    parser.set_defaults({
        'EvaluationParams.optimality_tolerance': 5e-2,
        'SolverParams.Precision': 'double'
    })
    args = parser.parse_args()

    eval_params = TEEvaluationParams.make_from_args(args.EvaluationParams)
    params = PathBasedOnlineTEParameters.make_from_args(args.SolverParams)
    objective = args.objective
    tol = eval_params.optimality_tolerance
    feas_tol = eval_params.feasibility_tolerance
    set_numba_thread_count_per_local_worker(1)
    set_global_precision(params.Precision)

    # Topology, capacities and one TM
    graph = load_zoo_topology(args.topo_name)
    set_random_capacities(graph, args.topo_seed)
    indexing = get_edge_indexing(graph)
    capacities = np.array([c for _, _, c in graph.edges(data='capacity')], dtype=np.float64)
    M, N = graph.number_of_nodes(), graph.number_of_edges()
    K = M * (M - 1)
    tm_generator = parse_and_get_TM(
        tm_seed=args.tm_seed, tm_count=1, scale_factor=eval_params.scale_factor,
        graph=graph, initial_tm_seed=args.initial_tm_seed, args=args
    )
    demands = traffic_to_demands(next(iter(tm_generator)))
    print(as_info(f'{args.topo_name}: {M} nodes, {N} directed edges, {K} commodities | objective {objective.value}'))

    # Paths
    if params.PathFile is not None:
        provider = PathProvider.load(params.PathFile)
    else:
        provider = build_provider(
            T=params.NumberOfPathsPerCommodity, graph=graph,
            per_commodity_provider=get_scheme(), edge_indexing=indexing
        )
    assert provider.shape[:2] == (K, N), 'Wrong path file for this topology!'
    if provider.T > params.NumberOfPathsPerCommodity:
        provider.reduce_max_path(params.NumberOfPathsPerCommodity)
    warm_start_jit()

    results: Dict[str, Dict[str, Any]] = {}

    # 1. Intact topology
    print(as_info(log_subsection_title('INTACT TOPOLOGY')))
    state = OnlineTEState(provider, capacities, demands, objective, params, feas_tol)
    results['before'] = state.run_until(tol, args.max_iters, 'Before failure')

    # 2. Cut links
    if args.fail_links is not None:
        links = parse_links(args.fail_links, graph)
    else:
        links = pick_busiest_links(graph, indexing, state.edge_utilization, args.num_failures, provider)
    failed_edges = [e for u, v in links for e in ((u, v), (v, u))]
    failed_ids = np.array([indexing[e] for e in failed_edges])
    util = state.edge_utilization
    print(as_info(log_subsection_title('LINK FAILURE')))
    for u, v in links:
        print(as_info(
            f'Failing {u}-{v}: utilization {util[indexing[(u, v)]]:.2f} / {util[indexing[(v, u)]]:.2f}'
        ))
    pruned, mapping, stats = prune_provider(provider, failed_ids)
    print(as_info(
        f'Paths lost: {stats["paths_lost"]}/{stats["paths_total"]} | commodities hit: {stats["commodities_hit"]}'
    ))
    splits = FRR_splits(state.pgd._Y_tk, mapping, pruned.beta)

    # 3. Right after the failure, before re-solving
    warm = OnlineTEState(
        pruned, capacities, demands, objective, params, feas_tol,
        initial_splits=splits, sharing=state.sharing, qp=state.qp
    )
    results['at_failure'] = {'objective': warm.evaluate(), 'gap': np.nan, 'iterations': 0, 'time': 0.0, 'records': []}

    # 4. Warm restart: keep the edge state and the surviving splits
    print(as_info(log_subsection_title('WARM RESTART')))
    results['warm'] = warm.run_until(tol, args.max_iters, 'Warm restart')

    # 5. Cold restart: start over on the surviving paths
    print(as_info(log_subsection_title('COLD RESTART')))
    cold = OnlineTEState(pruned, capacities, demands, objective, params, feas_tol)
    results['cold'] = cold.run_until(tol, args.max_iters, 'Cold restart')

    # Checks: no flow may touch a failed edge
    for name, s in (('warm', warm), ('cold', cold)):
        on_failed = float(np.max(s.edge_utilization[failed_ids]))
        (print(as_success(f'{name}: no flow on failed links')) if on_failed == 0 else
         print(as_fail(f'{name}: flow on failed links (max utilization {on_failed:.3e})')))

    # Summary
    base = reported(objective, results['before']['objective'])
    print(as_info(log_subsection_title('SUMMARY')))
    print(as_info(f'{"phase":<14}{"objective":>22}{"vs. before":>12}{"rounds":>8}{"time (s)":>10}{"gap":>9}'))
    for name, label in (('before', 'before'), ('at_failure', 'at failure'), ('warm', 'warm restart'), ('cold', 'cold restart')):
        r = results[name]
        change = (reported(objective, r['objective']) - base) / abs(base) if base != 0 else np.nan
        gap = '-' if np.isnan(r['gap']) else f'{r["gap"]:.2%}'
        print(as_info(
            f'{label:<14}{describe(objective, r["objective"]):>22}{change:>+12.2%}'
            f'{r["iterations"]:>8}{r["time"]:>10.1f}{gap:>9}'
        ))

    if args.trace_out is not None:
        with open(args.trace_out, 'w') as f:
            json.dump({
                'topology': args.topo_name, 'objective': objective.value,
                'failed_links': [list(l) for l in links], 'paths': stats,
                'phases': results
            }, f, indent=1, default=float)
        print(as_info(f'Per-round records written to {args.trace_out}'))
