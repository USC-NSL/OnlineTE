import numpy as np
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, List
from array_utils.cpu.types import *


@dataclass(frozen=True)
class AdaptiveStepSizeParams:
    """
    Parameters to implement residual balancing.
    
    Operation
    ---------
    - If for `strike_count`, consecuitive iterations, the primal infeasibility is
      `infeasibility_bound` times larger than the dual infeasibility:
        - **Multiply** the step size by `multiplicative_factor`
    - If for `strike_count`, consecuitive iterations, the dial infeasibility is
      `infeasibility_bound` times larger than the primal infeasibility:
        - **Divide** the step size by `multiplicative_factor`
    
    In both of these cases, the scaled dual variable must be updated accordingly
    (i.e., it should be scaled _down_ in the first case and scaled _up_ in the
    other case).
    """
    infeasibility_bound: float
    multiplicative_factor: float
    strike_count: int


class SimpleStepSizeAdapter:
    """Implements residual balancing for the ADMM step size."""
    def __init__(self, initial_step_size: float, params: Optional[AdaptiveStepSizeParams] = None):
        self._rho = initial_step_size
        self._params = params
        self._tokens = 0
        self._adapt_direction = 0

    def _how_adapt(self, p_inf: float, d_inf: float) -> int:
        if self._params is None:
            return 0
        MU = self._params.infeasibility_bound
        if p_inf > MU * d_inf:
            return 1
        elif d_inf > MU * p_inf:
            return -1
        return 0

    def adapt_step_size(self, p_inf: float, d_inf: float, scaled_dual_var: CPUArray) -> Optional[float]:
        """
        Given primal/dual infeasibilities and the **scaled** dual variable, return the
        new step size and update the dual variable.
        If no action is needed, return `None`.
        """
        if self._params is None:
            return
        adapt = self._how_adapt(p_inf, d_inf)
        if adapt == 0:
            self._tokens = 0
            self._adapt_direction = 0
            return

        if adapt != self._adapt_direction:
            self._adapt_direction = adapt
            self._tokens = 1
        else:
            self._tokens += 1

        if (self._tokens >= self._params.strike_count):
            self._tokens = 0
            self._adapt_direction = 0
            TAU = self._params.multiplicative_factor
            if adapt > 0:
                self._rho *= TAU
                scaled_dual_var /= TAU
                return self._rho
            elif adapt < 0:
                self._rho /= TAU
                scaled_dual_var *= TAU
                return self._rho

    def reset(self, new_rho: float, scaled_dual_var: CPUArray):
        """Reset the step size adapter and the scaled dual variable."""
        self._tokens = 0
        self._adapt_direction = 0
        scaled_dual_var *= (self._rho / new_rho)
        self._rho = new_rho


class ADMMWrapper:
    """
    A wrapper for a generic ADMM algorithm.
    The main purpose is to handle Nesterov-style acceleration or over-relaxation
    without having to track what is happening to the biases used for each step.
    It also keeps the dual variable hidden, updating it automatically.

    Currently, this only works with `Numpy`. When needed, will make it compatible
    with `Cupy` as well.

    Citations
    ---------
    The description of how over-relaxation and momentum factors into the biases
    comes from the following sources:

    - Tavakoli, M., Jakob, F., Carnevale, G., Notarstefano, G., & Iannelli, A. (2025). 
      Accelerated ADMM: Automated Parameter Tuning and Improved Linear Convergence. arXiv preprint arXiv:2511.21210.
    - Goldstein, T., O'Donoghue, B., Setzer, S., & Baraniuk, R. (2014). 
      Fast alternating direction optimization methods. SIAM Journal on Imaging Sciences, 7(3), 1588-1623.

    Notation
    --------
    ADMM is usually applied to a constrain of the form `AX + BZ = C` and a dual variable
    named `dual`.
    """
    def __init__(self, rho: float, adaptation: Optional[AdaptiveStepSizeParams] = None):
        # ADMM state variables
        self._initial_rho = rho
        """Current ADMM step size."""
        self._X: Optional[CPUArray] = None
        """First state variable"""
        self._Z: Optional[CPUArray] = None
        """Second state variable"""
        self._Z_old: Optional[CPUArray] = None
        """
        The previous second state variable (we use this for checking the dual
        infeasibility).
        Note that:
        - When there is no acceleration, this is just the copy of the previous
          second state variable.
        - When there is acceleration, this is the previous _extrapolated_ second
          state variable.
        """
        self._scaled_dual_var: Optional[CPUArray] = None
        """The ADMM dual variable"""
        self._A: Optional[CPUArray] = None
        self._B: Optional[CPUArray] = None
        self._C: Optional[CPUArray] = None
        self._pinf_list: List[float] = []
        """Cached primal infeasibilities"""
        self._dinf_list: List[float] = []
        """Cached dual infeasibilities"""

        self._step_adapter: SimpleStepSizeAdapter = \
            SimpleStepSizeAdapter(
                initial_step_size=rho,
                params=adaptation
            )
        """Step size adapter (currently, only does residual balancing)"""

        # House-keeping variables
        self._finalized = True
        """
        A simple state variable to make sure changes are finalized before
        starting the next iteration.
        """
        self._iterate: int = 0
        """The current step iteration count"""
        self._initialized = False

    def _set_shapes(
        self,
        A_shape: Sequence[int],
        B_shape: Sequence[int],
        C_shape: Sequence[int]
    ):
        if len(A_shape) != 2 or len(B_shape) != 2:
            raise ValueError("A and B must be two-dimensional matrices")
        if len(C_shape) not in (1, 2):
            raise ValueError("C must be a vector or a two-dimensional matrix")
        if A_shape[0] != C_shape[0] or B_shape[0] != C_shape[0]:
            raise ValueError("A, B, and C must have the same constraint dimension")
        if len(C_shape) == 1:
            self._X_shape: Tuple[int] = (A_shape[1],)
            self._Z_shape: Tuple[int] = (B_shape[1],)
        else:
            self._X_shape: Tuple[int] = (A_shape[1], C_shape[1])
            self._Z_shape: Tuple[int] = (B_shape[1], C_shape[1])
        self._dual_shape = C_shape

    def set_matrices(self, A: CPUArray, B: CPUArray, C: CPUArray):
        self._set_shapes(A.shape, B.shape, C.shape)
        self._A = cpu_array(A)
        """
        State projection matrix 1.
        """
        self._B = cpu_array(B)
        """
        State projection matrix 2.
        """
        self._C = cpu_array(C)
        """
        Constraint matrix.
        """
        self._initialized = False
    
    def initialize(self, X_start: CPUArray, Z_start: Optional[CPUArray] = None):
        """Initialize the algorithm and its dual variable iterates"""
        if self._A is None or self._B is None or self._C is None:
            raise RuntimeError("set_matrices must be called before initialize")
        if X_start.shape != self._X_shape:
            raise ValueError(f"X_start must have shape {self._X_shape}")
        self._X = cpu_array(X_start)
        if Z_start is not None:
            if Z_start.shape != self._Z_shape:
                raise ValueError(f"Z_start must have shape {self._Z_shape}")
            self._Z = cpu_array(Z_start)
        else:
            if self._X_shape != self._Z_shape:
                raise ValueError("Z_start is required when X and Z have different shapes")
            self._Z = cpu_array(X_start)
        self._scaled_dual_var = cpu_zeros(self._dual_shape)
        self._step_adapter.reset(self._initial_rho, self._scaled_dual_var)
        self._iterate = 0
        self._Z_old = cpu_array(self._Z)
        self._pinf_list.clear()
        self._dinf_list.clear()

        self._finalized = True
        self._initialized = True

    @property
    def unscaled_dual_var(self) -> CPUArray:
        assert self._initialized
        return self._scaled_dual_var * self._step_adapter._rho
    @property
    def scaled_dual_var(self) -> CPUArray:
        assert self._initialized
        return self._scaled_dual_var
    @property
    def X(self) -> CPUArray:
        assert self._initialized
        return self._X
    @property
    def Z(self) -> CPUArray:
        assert self._initialized
        return self._Z
    @property
    def step_size(self) -> float:
        return self._step_adapter._rho

    def _mul_A(self, thing: CPUArray) -> CPUArray:
        return self._A @ thing

    def _mul_rho_A_t(self, thing: CPUArray) -> CPUArray:
        return self.step_size * (self._A.T @ thing)

    def _mul_B(self, thing: CPUArray) -> CPUArray:
        return self._B @ thing
    
    def _add_C(self, thing: CPUArray) -> CPUArray:
        return thing + self._C

    def _sub_C(self, thing: CPUArray) -> CPUArray:
        return thing - self._C
    
    def get_X_step_bias(self) -> CPUArray:
        """
        Return `b` such that the ADMM penalty is:
            || AX + b ||_2^2
        """
        Z_term = self._mul_B(self._Z)
        dual_term = self._scaled_dual_var
        return self._sub_C(Z_term + dual_term)

    def get_Z_step_bias(self) -> CPUArray:
        """
        Return `b` such that the ADMM penalty is:
            || BZ + b ||_2^2
        """
        X_term = self._mul_A(self._X)
        dual_term = self._scaled_dual_var
        return self._sub_C(X_term + dual_term)
    
    def record_X_update(self, next_X: CPUArray):
        """Record the X-update step output"""
        if next_X.shape != self._X_shape:
            raise ValueError(f"next_X must have shape {self._X_shape}")
        self._X = cpu_array(next_X)
        self._finalized = False
    
    def record_Z_update(self, next_Z: CPUArray):
        """Record the Z-update step output"""
        if next_Z.shape != self._Z_shape:
            raise ValueError(f"next_Z must have shape {self._Z_shape}")
        np.copyto(self._Z_old, self._Z)
        self._Z = cpu_array(next_Z)

    def update_dual_var(self):
        """
        Update the dual variable.
        """
        self._scaled_dual_var += \
            self._sub_C(self._mul_A(self._X) + self._mul_B(self._Z))

    def _record_infeasibilities(self):
        r = self._get_primal_residual()
        p_inf = float(np.linalg.norm(r))
        s = self._get_dual_residual()
        d_inf = float(np.linalg.norm(s))
        self._pinf_list.append(p_inf)
        self._dinf_list.append(d_inf)

    def finalize_round(self) -> Optional[float]:
        """
        Finalize the ADMM round.
        When the step size is modified, this function will return the
        new value.
        """
        self._record_infeasibilities()
        new_rho = self._step_adapter.adapt_step_size(
            self.primal_infeasibility,
            self.dual_infeasibility,
            self._scaled_dual_var
        )
        self._iterate += 1
        self._finalized = True
        return new_rho
    
    def _get_primal_residual(self) -> CPUArray:
        return self._sub_C(self._mul_A(self._X) + self._mul_B(self._Z))

    def _get_dual_residual(self) -> CPUArray:
        dual_residual = self._mul_rho_A_t(self._mul_B(self._Z - self._Z_old))
        return dual_residual

    @property
    def primal_infeasibility(self) -> float:
        if not self._pinf_list:
            return np.inf
        return self._pinf_list[-1]

    @property
    def dual_infeasibility(self) -> float:
        if not self._dinf_list:
            return np.inf
        return self._dinf_list[-1]
    
    @property
    def infeasibility(self) -> float:
        p_inf = self.primal_infeasibility
        d_inf = self.dual_infeasibility
        return p_inf + d_inf


class VectorConsensusWrapper(ADMMWrapper):
    """
    The wrapper for an ADMM consensus problem, which means that `A = I`,
    `B = -I` and `C = 0`.
    """
    def __init__(self, num_elems: int, rho: float, adaptation: Optional[AdaptiveStepSizeParams] = None):
        super().__init__(rho=rho, adaptation=adaptation)
        self._set_shapes(
            (num_elems, num_elems),
            (num_elems, num_elems),
            (num_elems,)
        )
        # Sentinels satisfy the base initialization contract without E^2 storage.
        self._A = self._B = True
        self._C = 0

    def set_matrices(self, *args, **kwargs):
        raise ValueError('You should never need this!')

    def _mul_A(self, value):
        return value

    def _mul_B(self, value):
        return -value

    def _mul_rho_A_t(self, value):
        return self.step_size * value

    def _add_C(self, thing):
        return thing

    def _sub_C(self, thing):
        return thing

    def is_primal_feasible(self, eps_abs: float, eps_rel: float) -> bool:
        N, = self._X_shape
        eps_primal = eps_abs * np.sqrt(N) + eps_rel * max([
            np.linalg.norm(self._X),
            np.linalg.norm(self._Z)
        ])
        return self.primal_infeasibility <= eps_primal

    def warm_start(self, X: CPUArray, Z: CPUArray, D_unscaled: CPUArray):
        np.copyto(self._X, X)
        np.copyto(self._Z, Z)
        np.copyto(self._scaled_dual_var, D_unscaled / self._initial_rho)
        np.copyto(self._Z_old, Z)
        self._step_adapter.reset(self._initial_rho, self._scaled_dual_var)
        self._iterate = 0
        self._pinf_list.clear()
        self._dinf_list.clear()
        self._finalized = True
        self._initialized = True


"""
The wrapper for an ADMM sharing problem:

    minimize sum_k f_k(X_k) + g(sum_k X_k)

Which is rewritten as:

    minimize sum_k f_k(X_k) + g(sum_k Z_k)
        s.t. X - Z = 0

Which admits `A = I`, `B = -I` and `C = 0`.

The Z and dual updates become:

    Z^{m+1} = argmin g(sum_k Z_k) + sum_k rho/2 || X_k^{m+1} - Z_k + D_k^{m} ||_2^2
    D^{m+1} = D^{m} + (X^{m+1} - Z^{m+1})

A nice result in this setting though, is that the `Z^{m+1}` satisfies:

    Z_k^{m+1} = mean(Z^{m+1}) + (X_k^{m+1} - mean(X^{m+1}))

And the columns of the dual variable are in consensus, hence we need only store one column, which is
updated as:

    D^{m+1} = D^{m} + mean(X^{m+1}) - mean(Z^{m+1})

Where `mean(.)` is mean over the columns.

Using this relation, we can re-write the X-update as:

    X_k^{m+1} = argmin f_k(X_k) + rho/2 || X_k - mean(Z^{m}) - (X_k^{m} - mean(X^{m+1})) + D^{m} ||_2^2
              = argmin f_k(X_k) + rho/2 || X_k - X_k^{m} + mean(X^{m}) - mean(Z^{m}) + D^{m} ||_2^2

The infeasibilities at the end of step `m+1` in this setting are:

    primal infeasibility = sqrt(K) || mean(X^{m+1}) - mean(Z^{m+1}) ||_2
      dual infeasibility = rho ||X^{m+1} - X^{m} - mean(X^{m+1}) + mean(X^{m}) + mean(Z^{m+1}) - mean(Z^{m})||_F
"""


class DistributedSharingWrapper:
    """
    This is a wrapper for the sharing problem that we usually solve.
    In this setting:
    - Individual X columns are in remote nodes, and out of reach. We
      can only work with their mean values.
    - The Z_bar-update and dual variable updates are done locally.
    - Optional acceleration applies only to Z_bar and the consensus dual.


    Note
    ----
    One particular point to consider is how we calculate the dual
    infeasibility.
    Let `Delta^{m+1}(.)` be the difference between an iterate value
    at iteration `m+1` and `m`.
    Recall that the dual residual takes the form:

        s_k^{m+1} = -rho ( Delta^{m+1}(X_k) - Delta^{m+1}(mean(X)) + Delta^{m+1}(mean(Z)) )

    The first term is not available on the central node, unless we take
    another round-trip to the worker nodes.
    Note that the infeasibility is:

        rho sqrt(
            || Delta^{m+1}(X) ||^2_F +
            K || Delta^{m+1}(mean(X)) - Delta^{m+1}(mean(Z)) ||_2^2 +
            - 2 sum_k < Delta^{m+1}(X_k), Delta^{m+1}(mean(X)) - Delta^{m+1}(mean(Z)) >
        )

    The first term is available only on the worker nodes, but its value
    is known at the end of each X-update. Hence, the worker node can
    report it to the central node.
    The second term is readily known on the central node after the update
    to the mean of Z.
    The final term can be expanded as:

        -2K <Delta^{m+1}(mean(X)), Delta^{m+1}(mean(X)) - Delta^{m+1}(mean(Z))>

    Which when combined, gives the infeasibility as:

        rho sqrt(
            || Delta^{m+1}(X) ||^2_F +
            K || Delta^{m+1} (mean(Z)) ||_2^2 - K || Delta^{m+1} (mean(X)) ||_2^2
        )

    With acceleration, `Delta(mean(Z))` above is measured from the previous
    extrapolated mean, rather than the previous unshifted mean.

    As such, if the worker nodes promise to also tell us the Frobenius norm
    of the final X iterates, we can certify feasibility on the central node.
    """
    def __init__(self, X_shape: Tuple[int, int], rho: float, adaptation: Optional[AdaptiveStepSizeParams] = None):
        self._initial_rho = rho
        self._X_shape = X_shape
        self._dual_shape = (X_shape[0],)
        self._K = X_shape[1]

        self._X_mean: Optional[CPUArray] = None
        self._X_mean_old: Optional[CPUArray] = None
        self._delta_X_frobenius: Optional[float] = None
        self._Z_mean: Optional[CPUArray] = None
        self._Z_mean_old: Optional[CPUArray] = None
        self._scaled_dual_var: Optional[CPUArray] = None

        self._pinf_list: List[float] = []
        self._dinf_list: List[float] = []

        self._step_adapter: SimpleStepSizeAdapter = \
            SimpleStepSizeAdapter(
                initial_step_size=rho,
                params=adaptation
            )

        self._initialized = False

    @property
    def unscaled_dual_var(self) -> CPUArray:
        assert self._initialized
        return self._scaled_dual_var * self._step_adapter._rho
    @property
    def scaled_dual_var(self) -> CPUArray:
        assert self._initialized
        return self._scaled_dual_var
    @property
    def X_mean(self) -> CPUArray:
        assert self._initialized
        return self._X_mean
    @property
    def Z_mean(self) -> CPUArray:
        assert self._initialized
        return self._Z_mean
    @property
    def step_size(self) -> float:
        return self._step_adapter._rho
    @property
    def primal_infeasibility(self) -> float:
        assert self._pinf_list
        return self._pinf_list[-1]
    @property
    def dual_infeasibility(self) -> float:
        assert self._dinf_list
        return self._dinf_list[-1]
    @property
    def infeasibility(self) -> float:
        p_inf = self.primal_infeasibility
        d_inf = self.dual_infeasibility
        return p_inf + d_inf

    def initialize(self, X_mean: CPUArray):
        if X_mean.shape != self._dual_shape:
            raise ValueError(f"X_mean must have shape {self._dual_shape}")
        self._X_mean = cpu_array(X_mean)
        self._X_mean_old = cpu_array(X_mean)
        self._Z_mean = cpu_array(X_mean)
        self._Z_mean_old = cpu_array(X_mean)
        self._scaled_dual_var = cpu_zeros(self._dual_shape)
        self._step_adapter.reset(self._initial_rho, self._scaled_dual_var)
        self._delta_X_frobenius = None
        self._pinf_list.clear()
        self._dinf_list.clear()
        self._initialized = True

    def get_X_step_bias(self) -> CPUArray:
        """
        Return `b` such that the ADMM penalty is:
            || X - X^{m} + b ||_2^2
        We often refer to this quantity as the `sharing_bias`.
        """
        return self._X_mean - self._Z_mean + self._scaled_dual_var

    def get_Z_step_bias(self) -> CPUArray:
        """
        Return `b` such that the ADMM penalty is:
            || -Z_bar + b ||_2^2
        """
        return self._X_mean + self._scaled_dual_var

    def record_mean_X_update(
        self, next_X_mean: CPUArray, delta_X_frobenius: float
    ):
        """
        Record the X update, its squared full-matrix Frobenius change. The latter
        is needed to calculate the dual infeasibility.
        """
        self._X_mean_old = self._X_mean
        self._X_mean = cpu_array(next_X_mean)
        self._delta_X_frobenius = float(delta_X_frobenius)

    def refresh_mean_X(self, next_X_mean: CPUArray):
        """Refresh externally changed demands between rounds, preserving Z and duals."""
        self._X_mean = cpu_array(next_X_mean)
        self._X_mean_old = cpu_array(next_X_mean)
        self._delta_X_frobenius = None
        self._pinf_list.clear()
        self._dinf_list.clear()

    def record_mean_Z_update(self, next_Z_mean: CPUArray):
        """Record the Z-update step output through the mean"""
        self._Z_mean_old = self._Z_mean
        self._Z_mean = cpu_array(next_Z_mean)

    def update_dual_var(self):
        """Update the dual variable"""
        self._scaled_dual_var += (self._X_mean - self._Z_mean)

    def _record_infeasibilities(self):
        p_inf = self._K**0.5 * float(np.linalg.norm(self._X_mean - self._Z_mean))
        z_delta_sq = float(np.linalg.norm(self._Z_mean - self._Z_mean_old)**2)
        x_delta_sq = float(np.linalg.norm(self._X_mean - self._X_mean_old)**2)

        radicand = self._delta_X_frobenius + self._K * (z_delta_sq - x_delta_sq)
        scale = self._delta_X_frobenius + self._K * (z_delta_sq + x_delta_sq)
        dtype = self._X_mean.dtype
        epsilon = np.finfo(dtype).eps \
            if np.issubdtype(dtype, np.floating) else np.finfo(float).eps
        tolerance = 64 * epsilon * max(1.0, float(scale))
        if radicand < -tolerance:
            raise ValueError(
                "Distributed dual residual squared is negative; "
                "delta_X_frobenius is inconsistent with the reported means"
            )
        d_inf = self.step_size * float(np.sqrt(max(0.0, radicand)))
        self._pinf_list.append(p_inf)
        self._dinf_list.append(d_inf)

    def finalize_round(self) -> Optional[float]:
        """Finalize the ADMM round."""
        self._record_infeasibilities()
        return self._step_adapter.adapt_step_size(
            p_inf=self.primal_infeasibility,
            d_inf=self.dual_infeasibility,
            scaled_dual_var=self._scaled_dual_var
        )

    def is_primal_feasible(self, eps_abs: float, eps_rel: float) -> bool:
        N, K = self._X_shape
        eps_primal = eps_abs * np.sqrt(N) + eps_rel * max([
            np.linalg.norm(self._X_mean),
            np.linalg.norm(self._Z_mean)
        ]) * np.sqrt(K)
        return self.primal_infeasibility <= eps_primal

    def is_dual_feasible(self, eps_abs: float, eps_rel: float) -> bool:
        N, K = self._X_shape
        eps_dual = eps_abs * np.sqrt(N) + eps_rel * np.linalg.norm(self._scaled_dual_var) * np.sqrt(K)
        return self.dual_infeasibility <= eps_dual

    def is_feasible(self, eps_abs: float, eps_rel: float) -> bool:
        return self.is_primal_feasible(eps_abs, eps_rel) and self.is_dual_feasible(eps_abs, eps_rel)

    def reset(self):
        self._step_adapter.reset(self._initial_rho, self._scaled_dual_var)
        self._pinf_list.clear()
        self._dinf_list.clear()
