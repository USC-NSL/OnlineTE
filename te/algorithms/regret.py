"""
Dynamic regret measures for online TE solvers with a per-TM timeout `T`.

Each solved TM contributes a regret segment `(tau, G_0, G, C_0, C)`:
- `tau`: time spent solving (clamped to `T`).
- `G_0`, `G`: relative objective gap to the reference at the start / end of the solve.
- `C_0`, `C`: capacity infeasibility `max_e max(0, F_e/C_e - u) / u` at the start / end.

For a TM starting at `t0 = k * T`, regret grows at rate `G_0` on `[t0, t0 + tau]`
and at rate `G` on `[t0 + tau, t0 + T]` (and likewise for capacity regret).
"""
from __future__ import annotations

import numpy as np
from typing import Literal, Optional, Sequence, Tuple

RegretSegment = Tuple[float, float, float, float, float]

_RATE_INDICES = {
    'objective': (1, 2),
    'capacity': (3, 4),
}


def regret_curve(
    segments: Sequence[RegretSegment],
    T: float,
    rate: Literal['objective', 'capacity']
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the breakpoints `(t, R(t))` of the piecewise-linear regret curve.
    The curve is exactly linear between consecutive breakpoints.
    """
    i_start, i_end = _RATE_INDICES[rate]
    ts = [0.0]
    rs = [0.0]
    regret = 0.0
    for k, seg in enumerate(segments):
        tau = min(max(float(seg[0]), 0.0), T)
        t0 = k * T
        regret += tau * float(seg[i_start])
        ts.append(t0 + tau)
        rs.append(regret)
        regret += (T - tau) * float(seg[i_end])
        ts.append(t0 + T)
        rs.append(regret)
    return np.asarray(ts), np.asarray(rs)


def plot_regret(
    segments: Sequence[RegretSegment],
    T: float,
    title: str = '',
    path: Optional[str] = None
):
    """Plot objective and capacity regret over time; save to `path` or show."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = {
        'objective': 'Objective Regret',
        'capacity': 'Capacity Regret',
    }
    for ax, rate in zip(axes, ('objective', 'capacity')):
        t, r = regret_curve(segments, T, rate)
        ax.plot(t, r, marker='.', linewidth=1.5)
        for k in range(1, len(segments)):
            ax.axvline(k * T, linestyle='--', linewidth=0.6, color='gray', alpha=0.6)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel(labels[rate])
        ax.set_title(labels[rate])
        ax.grid(alpha=0.3)
    if title:
        fig.suptitle(f'{title} (T = {T:g} s)')
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


__all__ = ['RegretSegment', 'regret_curve', 'plot_regret']
