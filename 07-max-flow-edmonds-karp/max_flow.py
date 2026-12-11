"""
Algorithm implemented: Maximum Flow (Edmonds–Karp) for directed graphs.

Notes:
- This implementation assumes unit capacities by default (capacity = 1)

Input format (example):
n m
u1 v1 [cap1]
u2 v2 [cap2]
...
s t

- n: number of nodes labeled 0..n-1
- m: number of directed edges
- Each edge line: u v cap (cap optional; if omitted, cap=1)
- Last line: source s and sink t

Output:
Maximum Flow: <value>
Edge flows:
u -> v: flow
"""

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Edge:
    to: int
    rev: int          # index of reverse edge in adjacency list of 'to'
    cap: int          # residual capacity


class MaxFlowEdmondsKarp:
    def __init__(self, n: int):
        self.n = n
        self.g: List[List[Edge]] = [[] for _ in range(n)]
        self.original_edges: List[Tuple[int, int, int, int]] = []

    def add_edge(self, u: int, v: int, cap: int = 1) -> None:
        """Adds a directed edge u->v with given capacity and the reverse edge v->u with 0 capacity."""
        forward = Edge(to=v, rev=len(self.g[v]), cap=cap)
        backward = Edge(to=u, rev=len(self.g[u]), cap=0)
        self.g[u].append(forward)
        self.g[v].append(backward)
        self.original_edges.append((u, len(self.g[u]) - 1, v, cap))

    def _bfs(self, s: int, t: int) -> Tuple[bool, List[Optional[Tuple[int, int]]]]:
        """
        BFS on residual graph to find the shortest augmenting path (fewest edges).
        Returns (found, parent) where parent[v] = (prev_node, edge_index_used_from_prev).
        """
        parent: List[Optional[Tuple[int, int]]] = [None] * self.n
        parent[s] = (-1, -1)
        q = deque([s])

        while q:
            u = q.popleft()
            for ei, e in enumerate(self.g[u]):
                if e.cap > 0 and parent[e.to] is None:
                    parent[e.to] = (u, ei)
                    if e.to == t:
                        return True, parent
                    q.append(e.to)

        return False, parent

    def max_flow(self, s: int, t: int) -> int:
        """Edmonds–Karp: repeatedly BFS for an augmenting path and augment by bottleneck capacity."""
        flow = 0

        while True:
            found, parent = self._bfs(s, t)
            if not found:
                break

            v = t
            bottleneck = 10**18
            while v != s:
                u, ei = parent[v]
                bottleneck = min(bottleneck, self.g[u][ei].cap)
                v = u

            v = t
            while v != s:
                u, ei = parent[v]
                e = self.g[u][ei]
                e.cap -= bottleneck
                self.g[e.to][e.rev].cap += bottleneck
                v = u

            flow += bottleneck

        return flow

    def get_edge_flows(self) -> List[Tuple[int, int, int]]:
        """
        Returns list of (u, v, flow) for each original edge.
        For an original edge u->v with capacity C, residual forward capacity is C - flow.
        """
        result = []
        for (u, idx, v, cap) in self.original_edges:
            residual = self.g[u][idx].cap
            used_flow = cap - residual
            result.append((u, v, used_flow))
        return result


def parse_input(text: str) -> Tuple[int, int, List[Tuple[int, int, int]], int, int]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    n, m = map(int, lines[0].split())

    edges: List[Tuple[int, int, int]] = []
    for i in range(1, 1 + m):
        parts = lines[i].split()
        u, v = int(parts[0]), int(parts[1])
        cap = int(parts[2]) if len(parts) >= 3 else 1
        edges.append((u, v, cap))

    s, t = map(int, lines[1 + m].split())
    return n, m, edges, s, t


if __name__ == "__main__":
    # Example test case
    sample_input = """4 5
0 1
0 2
1 2
1 3
2 3
0 3
"""

    n, m, edges, s, t = parse_input(sample_input)

    mf = MaxFlowEdmondsKarp(n)
    for u, v, cap in edges:
        mf.add_edge(u, v, cap)

    max_flow_value = mf.max_flow(s, t)
    print("Maximum Flow:", max_flow_value)

    print("\nEdge flows:")
    for u, v, f in mf.get_edge_flows():
        print(f"{u} -> {v}: {f}")
