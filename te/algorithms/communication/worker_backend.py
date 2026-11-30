import networkx as nx
from typing import Tuple, Callable, Dict, Any, Optional
from .base import CommunicationBackendBase
from array_utils.cpu.types import *
from te.algorithms.base import SolverParams, TEObjective



class WorkerBackendBase[P: SolverParams](CommunicationBackendBase[P]):
    # These workers never directly reach-out to any node, they are passive
    def are_all_peers_reachable(self):
        return True
    def are_all_workers_reachable(self):
        return True

    @property
    def set_solver_parameters(self) -> Callable[[P, int, TEObjective], None]:
        return self._set_solver_parameters
    @set_solver_parameters.setter
    def set_solver_parameters(self, f: Callable[[P, int, TEObjective], None]):
        self._set_solver_parameters = f

    @property
    def set_topology(self) -> Callable[[nx.DiGraph], None]:
        return self._set_topology
    @set_topology.setter
    def set_topology(self, f: Callable[[nx.DiGraph], None]):
        self._set_topology = f
    
    @property
    def do_inner_loop_update(self) -> Callable[[int], Tuple[int, CPUArray, Dict[str, Any]]]:
        return self._do_inner_loop_update
    @do_inner_loop_update.setter
    def do_inner_loop_update(self, f: Callable[[int], Tuple[int, CPUArray, Dict[str, Any]]]):
        self._do_inner_loop_update = f

    @property
    def do_nested_update(self) -> Callable[
        [CPUArray, CPUArray, float, Optional[CPUArray]],
        Tuple[int, CPUArray, Dict[str, float]]
    ]:
        return self._do_nested_update
    @do_nested_update.setter
    def do_nested_update(
        self,
        f: Callable[
            [CPUArray, CPUArray, float, Optional[CPUArray]],
            Tuple[int, CPUArray, Dict[str, float]]
        ]
    ):
        self._do_nested_update = f
    
    @property
    def update_cached_values(self) -> Callable[[CPUArray, CPUArray], None]:
        return self._update_cached_values
    @update_cached_values.setter
    def update_cached_values(self, f: Callable[[CPUArray, CPUArray], None]):
        self._update_cached_values = f
    
    @property
    def report_chunk(self) -> Callable[[None], CPUArray]:
        return self._report_chunk
    @report_chunk.setter
    def report_chunk(self, f: Callable[[None], CPUArray]):
        self._report_chunk = f

    # TODO: Find a graceful way of adding this ...
    @property
    def report_splits(self) -> Callable[[None], CPUArray]:
        return self._report_splits
    @report_splits.setter
    def report_splits(self, f: Callable[[None], CPUArray]):
        self._report_splits = f
    
    @property
    def report_aggregate(self) -> Callable[[None], CPUArray]:
        return self._report_aggregate
    @report_aggregate.setter
    def report_aggregate(self, f: Callable[[None], CPUArray]):
        self._report_aggregate = f

    @property
    def update_demands(self) -> Callable[[CPUArray], CPUArray]:
        return self._update_demands
    @update_demands.setter
    def update_demands(self, f: Callable[[CPUArray], CPUArray]):
        self._update_demands = f
