# Sub-Algorithms

These are a collection of disjoint numerical solvers that do different things. We'll be using them a lot so they have been gathered in one place:
- `admm.py`: Our main ADMM abstractions, implementing:
    - `ADMMWrapper`: A generic wrapper for a convex problem with a binding constraint of the form `AX + BZ - C = 0`.
    - `DistributedSharingWrapper`: A wrapper for a distributed ADMM Sharing problem where:
        - `X-step` is done over separate workers and information is reflected to the coordinator via mean-taking.
        - `Z-step` is done in one node and proposes a new mean for the workers to chase.
    - `VectorConsensusWrapper`: A specialization of `ADMMWrapper` for the vector consensus problem where `A = I`, `B = -I` and `C = 0`.
- `capacity_qp.py`: This a simple quadratic program that is often solved on the coordinator which finds the optimal total flow on all links (or equivalently, the mean) within a given capacity for a quadratic objective. This is done using PDLP _only_ as repeated updates to Gurobi models are slow.
- `constraint_sanity_checks.py`: These are called by `TELP.check()` to verify if the final solution makes sense. They test:
    - Non-negativity
    - Capacity constraints and congestion
    - Demand satisfaction
    - Demand leaks (i.e., if a destination sends out a demand that was meant for it)
    - Whether a solution has loops (if it has, we are in big trouble)
- `cycle_remover.py`: A feasibility projection that takes an unconverged edge-based solution and removes loops via cycle canceling. This is a last resort if we timeout before converging.
- `edge_based_pgd.py`: The dense, edge-based, Nesterov accelerated PGD solver called switch-side.
- `feasible_assignment.py`: A trivial implementation that proposes an initial edge-based assignment that satisfies all demands. This is found by solving the least-squares solution of the demand constraint. Here, feasibility is **NOT** in a general sense, as this initial solution can have negative entries and cause congestion.
- `lasso.py`: The sparse edge-based solver for the switch-side, $\ell_1$ regularized problem.
- `path_based_pgd.py`: The MLU and Max-Flow PGD solvers with Nesterov acceleration and sparse operations.
- `path_count.py`: An extremely slow DP for counting how many paths an edge-based solution is using.
- `stretch.py`: Calculates the _stretch_ of a solution defined as weighted sum of hops by demands, divided by the minimum path length.
- `utils.py`: Some miscelaneos utilities.