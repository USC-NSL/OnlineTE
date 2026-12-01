# Traffic Engineering LP Formulations

We tackle two types of problems:
- **Minimize Maximum Link Utilization (MLU):** Distribute routes to minimize the utilization of the bottleneck link(s) while meeting demands.
- **Maximize Total Flow (MAX_FLOW):** Maximize routed flow until either all demands are met or a bottlenck link is detected.

These problems are provided in a _path-based_ and _edge-based_ form.

## Edge-Based Formulations
For each commodity `k` from some source to some destination, the formulation decides on the routed demand for **every edge** `e`. This defines the **assignment** matrix $X \in \mathbb{R}^{n \times K}$ for $n$ edges and $K$ commodities.

In this setting, MLU problem is:
$$
\begin{align*}
    \text{minimize}&\quad u\\
    \text{s.t.}&\quad \sum_k X_k \preccurlyeq uC\\
    \text{s.t.}&\quad \forall k: MX_k = b_k d_k \\
    \text{s.t.}&\quad \forall k: 0 \preccurlyeq X_k
\end{align*}
$$
And Max-Flow is:
$$
\begin{align*}
    \text{minimize}&\quad -\sum_k d_k \alpha_k\\
    \text{s.t.}&\quad \sum_k X_k \preccurlyeq C\\
    \text{s.t.}&\quad \forall k: MX_k = \alpha_k b_k d_k \\
    \text{s.t.}&\quad \forall k: 0 \preccurlyeq X_k \\
    \text{s.t.}&\quad \forall k: 0 \leq \alpha_k \leq 1 \\
\end{align*}
$$
Where $M$ is the node-edge incidence matrix of the topology, $d_k$ is the demand for commodity $k$ and $b_k$ is a vector that admits $+1$ on the source of the demand and $-1$ on the destination, and 0 on all other entries.

## Path-Based Formulations
For each commodity $k$, we decide the split over at most $T$ available, pre-defined paths that the commodity can use. The paths are defined using mask matrix $\alpha^{k} \in \{0,1\}^{n \times T}$ where $\alpha^{k}_{et}$ takes a value of 1 if edge $e$ is used by path index $t$ of commodity $k$ and zero otherwise.

The solution in this setting is the **splits** $Y \in \mathbb{R}^{T \times K}$ and commodity $k$ can use $p_k \leq T$ paths.

In this setting, the path-based problems for MLU becomes:
$$
\begin{align*}
    \text{minimize}&\quad u\\
    \text{s.t.}&\quad \sum_k d_k \alpha^k Y_k \preccurlyeq uC\\
    \text{s.t.}&\quad \forall k: Y_k \in \bar{\Delta}_{p_k}
\end{align*}
$$
And Max-Flow is:
$$
\begin{align*}
    \text{minimize}&\quad -\sum_k d_k \langle 1, Y_k \rangle \\
    \text{s.t.}&\quad \sum_k d_k \alpha^k Y_k \preccurlyeq C\\
    \text{s.t.}&\quad \forall k: Y_k \in \Delta_{p_k}
\end{align*}
$$

Where $\Delta_{m}$ is the sub-probability simplex (non-negative vectors of $m$ entries that sum up to less than or equal to 1) and $\bar{\Delta}_{m}$ is the probability simplex (non-negative vectors of $m$ entries that sum up to exactly 1).

## Centralized vs Distributed

For each path-based and edge-based setting, we provide two implementation classes:
- Centralized baselines using Gurobi and OR-tools PDLP.
    - Gurobi is superior in terms of accuracy and performance (at least with the Barrier solver), but building and updating the model can take very long, especially on large networks.
    - PDLP is more noisy and in the scale of our problems is often out-performed by Gurobi for cold-start, but it is able to warm-start even if the previous solution is not very accurate and is much better than Gurobi in terms of model build time and updates.
- Distributed implementations are the `OnlineTE` implementations, consisting of:
    - A `solver_params.py` file that defines the solver paramters and their meaning.
    - A `coordinator.py` file that defines the (Regional) coordinator.
    - A `worker.py` file that defines the switch-side worker nodes, ideally numbering equal to the number of switches within the network.

## Note On Scaling
In practice, in `OnlineTE` we scale each problem in two ways:
- Both problem receive a **capacity scaling** as a pre-process, where the capacity constraint becomes $\sum_k \tilde{X}_k \leq u$ and $\tilde{X}_k \coloneq X_k / C$. This is paramount for good performance as in real WANs, link capacities can be very disparate and thus capacity constraint infeasibilities may converge non-uniformly which delays convergence.
- For Max-Flow, the objective is scaled by number of commodities:
$$
- \frac{1}{K} \sum_k d_k \langle 1, Y_k \rangle \quad \text{or} \quad -\frac{1}{K} \sum_k d_k \alpha_k
$$
This is for numerical stability.