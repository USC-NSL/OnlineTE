import math
from typing import Optional, Literal
from dataclasses import dataclass
from te.algorithms.base import SolverParams
from array_utils import SINGLE_PRECISION
from utils.logging import as_warning


@dataclass(frozen=True)
class PathBasedOnlineTEParameters(SolverParams):
    OuterLoopRounds: Optional[int] = 200
    """Number of outer loop iterations"""
    InnerLoopRounds: int = 5
    """Number of inner loop iterations"""
    Rho: float = 1.0
    """Outer ADMM step size"""
    Eta: float = 0.2
    """Inner ADMM step size"""
    Gamma: float = 1.0
    """Step size for solving the switch-level problems"""
    SwitchMaxIterations: int = 1000
    """Maximum gradient steps per switch update; warn if unconverged"""
    SwitchOptimalityTolerance: float = 1e-5
    """
    Relative Frank-Wolfe gap reduction per switch (X-step) update: stop once the
    mean gap over commodities is at most `tol` times the gap of the incoming
    split. Values around 1e-3 are usually enough; `SwitchMaxIterations` caps it.
    """
    Precision: Literal['double', 'single', 'half'] = SINGLE_PRECISION
    """Floating point operation precision"""
    ScaleWithCapacity: bool = True
    """Normalize internal edge flows by capacity; report assignments in physical units"""
    PathFile: Optional[str] = None
    """Path to a `PathProvider` object to use for paths"""
    NumberOfPathsPerCommodity: int = 8
    """Max number of available paths for each commodity"""
    AdjustGamma: bool = True
    """Whether to adjust PGD step size based on path lengths"""
    Timeout: float = 20.0
    """
    Warm-start timeout in seconds.
    For each warm-start iteration:
    - Either we reach optimality tolerance within this time and specifically declare it.
    - We timeout, give out the best fesible solution we can (minus congestion), and prepare for
      the next warm-start iteration with new demands.
    """
    def __post_init__(self):
        if self.Rho > self.Eta:
            as_warning(f"Outer ADMM step size (`Rho`) = {self.Rho} is strictly larger "
                       f"than inner ADMM step size (`Eta`) = {self.Eta}.\nThis is almost never beneficial.")


class WorkerUpdateDataKeys:
    TOTAL_FLOW = "TOTAL_FLOW"
    DUAL_OBJECTIVE_TERM = "DUAL_OBJECTIVE_TERM"
    NORM_F_DELTA_X = "NORM_F_DELTA_X"
