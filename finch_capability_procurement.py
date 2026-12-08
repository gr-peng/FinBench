"""Optimize complementary capability purchases under whole-workbook billing."""

from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class Demand:
    key: str
    blockers: frozenset
    weight: int
    resolvable: bool = True


def net(satisfied, wishes, prices):
    return sum(row.weight for row in wishes if row.resolvable and row.blockers and row.blockers <= satisfied) - sum(
        prices[q] for q in satisfied)


def maximum_closure(prices, demands):
    """Choose minimum purchase count among maximum net-savings plans."""
    if any(type(x) is not int or x < 0 for x in prices.values()):
        raise ValueError("Quoted prices must be nonnegative integer ticks")
    if any(type(row.weight) is not int or row.weight < 0 for row in demands):
        raise ValueError("Package prices must be nonnegative integer ticks")
    for row in demands:
        if row.resolvable and not row.blockers <= prices.keys():
            raise ValueError("A forecast points to an unquoted capability")
    options = [row for row in demands if row.resolvable and row.blockers and row.weight]
    inverse = len(prices) + 1
    infinity = 1 + inverse * (sum(row.weight for row in options) + sum(prices.values())) + len(prices)
    graph = nx.DiGraph()
    graph.add_nodes_from(("start", "finish"))
    for key, price in sorted(prices.items()):
        graph.add_edge(("offer", key), "finish", capacity=price * inverse + 1)
    for i, row in enumerate(options):
        node = ("demand", i)
        graph.add_edge("start", node, capacity=row.weight * inverse)
        for key in sorted(row.blockers):
            graph.add_edge(node, ("offer", key), capacity=infinity)
    _, (acquire, _) = nx.minimum_cut(graph, "start", "finish")
    return frozenset(k for tag, k in (node for node in acquire if isinstance(node, tuple)) if tag == "offer")


def marginal(prices, demands):
    selected = frozenset()
    while selected != prices.keys():
        start = net(selected, demands, prices)
        quote = max(prices.keys() - selected, key=lambda x: (net(selected | {x}, demands, prices), x))
        if net(selected | {quote}, demands, prices) <= start:
            break
        selected |= {quote}
    return selected
