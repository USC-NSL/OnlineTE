import numpy as np
from te.algorithms.base import TELP, TESolutionEncoder, traffic_to_commodity


class PathBasedSolution(TESolutionEncoder):
    """
    The solution encoder for the path-based solvers
    This just dumps the routed splits on every path in a single CSV
    table.
    """
    def encode_it(self, lp: TELP, tm: np.ndarray):
        assert hasattr(lp, 'splits')
        splits = lp.splits
        commodities = traffic_to_commodity(tm)
        T, _ = splits.shape
        yield ['commodity_id'] + [str(t) for t in range(T)] + ['demand']
        for k, commodity in enumerate(commodities):
            yield [str(k)] + [self._numeric_to_str(splits[t, k]) for t in range(T)] +\
                [self._numeric_to_str(commodity.demand)]
