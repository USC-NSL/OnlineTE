import numpy as np
from te.algorithms.base import TELP, TESolutionEncoder, traffic_to_commodity


class EdgeBasedSolution(TESolutionEncoder):
    """
    The solution encoder for the edge-based solvers
    This just dumps the routed commodity on every edge in a single CSV
    table.
    """
    def encode_it(self, lp: TELP, tm: np.ndarray):
        edge_based_assignment = lp.current_assignment
        commodities = traffic_to_commodity(tm)
        N, _ = edge_based_assignment.shape
        yield ['commodity_id'] + [str(e) for e in range(N)] + ['demand']
        for k, commodity in enumerate(commodities):
            yield [str(k)] + [self._numeric_to_str(edge_based_assignment[e, k]) for e in range(N)] +\
                [self._numeric_to_str(commodity.demand)]
