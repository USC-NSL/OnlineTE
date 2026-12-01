import numpy as np
import networkx as nx
from typing import List
from te.traffic_models.base import Commodity


def count_all_demand_paths(
    graph: nx.DiGraph, assignment: np.ndarray, demands: List[Commodity]
) -> List[int]:
    """
    A very trivial dynamic program that returns the number of paths used by
    each commodity by looking at the edge-based assignment matrix.

    Notes
    -----
    This is _VERY_ slow. It is only for logging, so we never bothered to
    optimize it.
    """
    n, K = assignment.shape
    m = graph.number_of_nodes()
    edges = list(graph.edges)
    assert len(demands) == K
    path_counts: List[int] = [0] * K
    
    for k, commodity in enumerate(demands):
        s =  commodity.source
        d = commodity.destination
        
        # 1. Build the active adjacency list for demand k
        adj = {i: [] for i in range(m)}
        for e in range(n):
            if assignment[e][k] > 0:       # Edge e is used by demand k
                u, v = edges[e]
                adj[u].append(v)
                
        # 2. DFS with Memoization
        memo = {}
        
        def dfs(u, ls):
            if u in ls:
                return 0
            # Base case: reached the destination
            if u == d:
                return 1
            # Return cached result if already computed
            if u in memo:
                return memo[u]
                
            total_paths = 0
            for v in adj[u]:
                total_paths += dfs(v, ls + [u])
            
            memo[u] = total_paths
            return total_paths
            
        # 3. Store the total paths starting from the source
        path_counts[k] = dfs(s, [])
        
    return path_counts
