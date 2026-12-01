We thank the reviewers for their insightful comments.
We have finished all modifications to the codebase, and it is ready for your review.

# Changes
## Regarding Reviewer A
### Issue With `trace_out`

> **Actions Taken:** We fixed a serialization error in trace dumps when single-precision operations are used. We never encountered this issue during the submission evaluations because all `OnlineTE` runs used double precision; single precision was used for the artifact evaluation (AE) to reduce memory overhead.

A small note: if you wish to inspect the solutions directly (the splits in the path-based case and per-commodity edge usage in the edge-based setting), add the following under `EvaluationParams`:
```yaml
EvaluationParams:
    solution_dir: <Path to a directory to dump solutions in CSV format>
```
The directory will hold the solutions for each traffic matrix. Please bear in mind that writing these solutions can take a very long time for edge-based solvers because the solution object is quite large. On SPHERE, this can take even longer because gigabytes of data must be received by the coordinator in one shot.

### Running Edge-Based Cases
This can be done with:
```sh
# Local run
python -m benchmarks.edge_based_distributed --config configs/onlinete/edge_local.yaml
# SPHERE run
python -m benchmarks.edge_based_distributed --config configs/onlinete/edge_sphere.yaml
```

## Regarding Reviewer B
### Issues With Edge-Based Allocations
We were unable to reproduce these issues on Cogentco or Interoute. Could you elaborate on how you investigated the issue on your side?

Regarding feasibility in the edge-based solution:
- Non-negativity is guaranteed only asymptotically and up to `feasibility_tolerance`. This means `np.any(assignments < 0)` can still report negative values—which also applies to Gurobi and PDLP. This is the main reason intermediate iterates are generally unsafe to install, as we mention in the main body of the paper. Note that this behavior can worsen if the algorithm is not tuned properly (for example, if the switch-side optimality gap is too loose), though it should not happen with our default parameters.
- Transit flow conservation is **guaranteed** up to machine precision **even for intermediate solutions**. This is one of the keys to solving the edge-based problems, and the mathematical details are provided in the paper appendix. The only case where it can fail is if the problem is heavily ill-conditioned numerically (for example, if edge capacities span more than six orders of magnitude).

We cannot be certain without an explicit problem instance, but we suspect the issue may stem from numerical ill-conditioning. The most likely place for this, we think, is the initial demand-feasible assignment calculation in `te/algorithms/sub_algorithms/feasible_assignment.py`, which computes a matrix pseudo-inverse; other components (such as the PGD solver) are very numerically stable.

In the feasible assignment calculation, the BLAS/LAPACK backends used by NumPy are slightly platform-dependent in how they handle very small singular values (both backends use SVD to compute the pseudo-inverse). As a safeguard, we increased the relative singular value tolerance (`rtol`) to `1e-10` (compared to the default `1e-15` in a Windows NumPy distribution) so that very small singular values do not blow up in the pseudo-inverse.

Please let us know if this resolves the problem.

> **Actions Taken:** We added an explicit non-negativity check to the final solution. A red warning is now printed during each per-TM check if non-negativity is violated.

### Gravity Matrix and Sparse Solver Config Parser Bug

We reproduced these bugs.

> **Actions Taken:** A refactor had renamed a variable and broken the `jsonargparse` parser we used. We have fixed this issue—please try again.

To run a sparse, edge-based solver on a gravity matrix input, the configuration must contain:
```yaml
# Use a gravity model
EvaluationParams:
    # Do not skip checks to inspect the solution density at the end
    skip_checks: false
initial_tm_class: gravity
initial_tm.gravity:
  min: 1e-2
  max: 1
solver: online_te
online_te:
  SolverParams:
    # `Beta` is the L1 regularization coefficient. Higher values favor
    # sparsity over optimality, though an extremely large value can cause
    # infeasibility.
    Beta: 1e-3
```
You can inspect `solution_density` reported for each check. It _should_ be lower than in the dense solver (i.e., when `Beta` is omitted). On Interoute with `1e-4`, this reduces density by an order of magnitude.

### Hierarchy and Failure Test Cases
Both cases can be run manually with the current code without much complexity.

We have provided examples under `benchmarks`:
- `path_based_hierarchical`: Runs the hierarchical solver on Cogentco as used in our evaluations.
- `path_based_failure`: Simulates random link failures to test how the solver reacts.

Both are expected to take only a few minutes once the path files have already been generated.

## Regarding Reviewer C
### Computing Regret
> **Actions Taken:** Regret corresponds to the cumulative `trace_out` objective values, which we previously computed manually from `TETracer` output. We added logging and plotting support to plot regret after each run and compare it against a reference when available. Simply add `plot_regret: true` to the evaluation parameters.

### Running on KDL
You only need to replace all instances of `Cogentco` with `Kdl` in the commands and config:
```sh
# Generate the paths (on a local machine, this can take up to 20 minutes)
python -m te.path_providers Kdl 16 SHORTEST_PATH
```
In the config:
```yaml
topo_name: Kdl
online_te:
  SolverParams:
    PathFile: paths_Kdl.pkl
```
If running on SPHERE (which we strongly recommend), you do not need to generate paths manually.
> **Important Note:** KDL is very large. For the submission, we used a full 754-node topology that required coordination with SPHERE admins to materialize. The largest topology we could provide as a SPHERE artifact has 64 nodes (meaning at most 58 workers can be used). On a topology this small, `OnlineTE` will time out before reaching a 1% optimality gap; we suggest using a 2% gap instead to observe the effect of warm starts. Running KDL locally will also be much slower due to cache contention.

### Gurobi Max-Flow Bug
> **Actions Taken:** We reproduced and fixed this bug. It had been in the codebase for some time, but was never discovered because we always use PDLP over Gurobi due to its superior build time.

### Worker Count Assertion Check
Indeed, on a topology with `m` nodes and `w` workers, `w` _must_ divide $m \cdot (m-1)$; otherwise, the workers will fail immediately (which is why KDL _must_ use 58 workers rather than all 64).
> **Actions Taken:** We documented this requirement and added an assertion on the caller side so users see the error immediately without launching worker nodes.

### Numba Thread Contention
We could not reproduce this issue on our testbed, but we consistently reproduced it under Python 3.13 and newer (our SIGCOMM submission used Python 3.10, which does not exhibit this issue).

> **Actions Taken:** Whenever our sparse path-based backend (`te/path_providers/sparse_ops.py`) is imported, we now set the number of Numba threads explicitly and log a yellow warning showing the thread count to avoid surprises.

## Other Changes

- We simplified the code and removed out-of-scope components (such as the GPU backend, which was not part of our SIGCOMM submission).
- The path-based solver now reports the objective gap directly instead of ADMM infeasibilities. For edge-based solver, we still report infeasibility.
- The path-based solver now also accepts a timeout (in addition to a fixed outer loop iteration count) so we can demonstrate how `OnlineTE` behaves under a timeout.

For a local run (without SPHERE, given the issues encountered previously), we bundled tests for all actionable items above into a single Jupyter notebook that can be run end-to-end via `run_all_evals.ipynb`. This notebook will give all logging output, display regret plots and also spare you from having to run using individual YAML configurations for each scenario. Just note that we have loosened the optimality gap for the edge-based setting so it runs well on a single machine.