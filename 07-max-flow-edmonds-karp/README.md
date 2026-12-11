# 07 · Maximum flow with the Edmonds–Karp algorithm

**Course:** AMS 3770 Combinatorial Optimisation, project (individual) · **Code:** [`max_flow.py`](max_flow.py)

Given a directed graph with edge capacities, a source *s* and a sink *t*, find the largest flow from *s* to *t* that respects every capacity and conserves flow at each intermediate node.

## Algorithm
Edmonds–Karp is the Ford–Fulkerson method with **breadth-first search** for augmenting paths, so each augmentation uses a shortest path (fewest edges).

```
flow ← 0; build residual graph (every edge u→v gets a reverse edge v→u with capacity 0)
while BFS finds an s→t path in the residual graph:
    b ← minimum residual capacity on the path (bottleneck)
    for each edge on the path: residual(u→v) -= b; residual(v→u) += b
    flow += b
return flow
```

- **Implementation:** an adjacency list of `Edge(to, rev, cap)` records, where `rev` indexes the paired reverse edge so it can be updated in O(1). Per-edge flows are recovered from the residual capacities. No graph libraries are used.
- **Complexity:** each BFS takes O(E) time. Shortest augmenting paths bound the number of augmentations by O(VE), so the total is **O(VE²)** time and **O(V + E)** space.

## Input format and example

```
n m            # nodes 0..n-1, number of edges
u v [cap]      # m lines; capacity defaults to 1
s t
```

Running `python max_flow.py` on the built-in example (4 nodes, 5 unit-capacity edges, s=0, t=3) prints:

```
Maximum Flow: 2

Edge flows:
0 -> 1: 1
0 -> 2: 1
1 -> 2: 0
1 -> 3: 1
2 -> 3: 1
```
