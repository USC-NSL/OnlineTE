"""
A helper sript for spawning a distributed solver using our
nested ADMM backbone. It parses and stores:
- Algorithm Parameters
- MLU solver backend parameters
- Communication backend parameters
"""


import jsonargparse
import multiprocessing
import concurrent.futures
from dataclasses import dataclass
from typing import List, Optional
from utils.logging import as_info, as_warning, log_section_title
from te.algorithms.base import *
from te.algorithms.communication.base import *
from te.algorithms.communication.helper import *
from te.algorithms.formulations.helper import *
from te.path_providers.sparse_ops import set_numba_thread_count_per_local_worker


@dataclass
class OnlineTESolverDescription:
    """
    Helper Dataclass for a solver on top of the OnlineTE backbone.
    This completely describes the nested ADMM solver, and once combined
    with the problem description, can be used to spawn a full instance
    of a solver and see how it works.
    """
    AlgorithmParams: SolverParams
    """The solver parameters to pass directly to the solver class"""
    MasterCLS: type[TELP]
    """The coordinator class"""
    MasterBackendCLS: type[CommunicationBackendBase]
    """The communication backend class"""
    MasterRPCParams: RPCParams
    """
    The RPC parameters to pass to the constructor of `MasterBackendCLS`
    to create an instance of a coordinator communication backend.
    """
    WorkerCLS: type[DistributedSolverNodeBase]
    """The class for the worker node"""
    WorkerBackendCLS: type[CommunicationBackendBase]
    """The class for the worker node"""
    WorkerRPCParamList: List[RPCParams]
    """
    The RPC parameters to pass to the constructor of `WorkerBackendCLS`
    to create an instance of a worker communication backend.
    """


def online_te_parser(
    name: str,
    solver_param_cls: type[SolverParams]
) -> jsonargparse.ArgumentParser:
    """
    Main parser for `OnlineTE`. Attaches the parser for the solver parameters,
    the RPC information (i.e., gRPC endpoints) and parameters to pass to the
    communication backend (e.g., whether or not asynchrony is used).
    """
    parser = jsonargparse.ArgumentParser(name)
    parser.add_class_arguments(solver_param_cls, 'SolverParams', help='Algorithm parameters')
    single_controller_topology_address_parser(parser)
    add_communication_backend_params_parser(parser)
    return parser


def parse_online_te_config(
    args: jsonargparse.Namespace,
    solver_param_cls: type[SolverParams],
    coordinator_cls: type[TELP],
    worker_cls: type[DistributedSolverNodeBase]
) -> OnlineTESolverDescription:
    """
    Parses a loaded instance of `online_te_parser` and returns an instance of
    `OnlineTESolverDescription` which holds all the data to build the solver
    object, besides the problems description and inputs.
    """
    solver_params = solver_param_cls.make_from_args(args.SolverParams)
    master_addr, worker_addr_list = parse_single_controller_topology_address_parser(args)
    comm_backend_description = parse_communication_backend_params(master_addr, worker_addr_list, args)
    return OnlineTESolverDescription(
        AlgorithmParams=solver_params,
        MasterCLS=coordinator_cls,
        MasterBackendCLS=comm_backend_description.ControllerBackendCLS,
        MasterRPCParams=comm_backend_description.ControllerBackendParams,
        WorkerCLS=worker_cls,
        WorkerBackendCLS=comm_backend_description.WorkerBackendCLS,
        WorkerRPCParamList=comm_backend_description.WorkerBackendParams
    )


def spawn_online_te_solver(
    problem: TEProblemDescription, 
    solver: OnlineTESolverDescription,
    is_local: bool = False
) -> Optional[TETracer]:
    """
    Given a problem description and a solver description, spawn a local or remote
    instance to solve the given TE problem.
    Optionally returns the TE trace object which details the solve time, the objective
    value and the build times.
    """
    def _spawn_online_te_solver() -> Optional[TETracer]:
        print(as_info(
            f'Using master node communication backend `{solver.MasterBackendCLS.backend_name()}` with parameters:\n'+
            solver.MasterRPCParams.str_all()
        ))
        node_params = DistributedSolverNodeParams(
            CommunicationBackendCLS=solver.MasterBackendCLS,
            RPCParams_=solver.MasterRPCParams
        )
        return solve_te_and_check(
            problem, 
            solver.MasterCLS,
            solver.AlgorithmParams,
            node_params
        )

    num_workers = len(solver.MasterRPCParams.Workers)
    # Number of workers that we want to spawn must match the number of workers
    # controlled by our controller node.
    assert len(solver.WorkerRPCParamList) == num_workers
    m = problem.graph.number_of_nodes()
    K = m * (m-1)
    assert K % num_workers == 0, f'Number of workers ({num_workers}) must '\
        f'divide the number of commodities ({K})!'
    if is_local:
        print(as_warning(log_section_title("LOCAL EXPERIMENT")))
        print(as_info(
            f'A total of {num_workers} worker nodes will be spawned with addresses:\n'+
            PrettyAddressList(tuple([p.Peers[0] for p in solver.WorkerRPCParamList])).str_all()
        ))
        set_numba_thread_count_per_local_worker(num_workers)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers, 
            mp_context=multiprocessing.get_context(method='spawn')
        ) as network_pool:
            # Worker nodes need no problem description and solver inputs, the
            # central controller will tell them all they need.
            for worker_rpc_params in solver.WorkerRPCParamList:
                network_pool.submit(
                    solver.WorkerCLS.spawn_and_run, 
                    DistributedSolverNodeParams(
                        CommunicationBackendCLS=solver.WorkerBackendCLS,
                        RPCParams_=worker_rpc_params
                    )
                )
            return _spawn_online_te_solver()
    else:
        return _spawn_online_te_solver()


__all__ = [
    'online_te_parser',
    'parse_online_te_config',
    'OnlineTESolverDescription',
    'spawn_online_te_solver'
]