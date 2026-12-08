"""Present the finite-horizon price of each admissible diagnostic action."""


def first_quotes(planner, index, worlds, budget, proved=()):
    group = planner.demands[index]
    bundle = planner.price + planner.outcome_cost(planner.partition(worlds, group), index + 1, budget, proved, group)
    result = {"bundle": float(bundle)}
    can_reuse = set(group) <= set(proved) if planner.direct else planner.skip(worlds, index)
    if can_reuse:
        result["reuse"] = float(planner.optimum(index + 1, worlds, budget, proved)[0])
    if budget:
        for family in planner.families:
            tested = (family,)
            branch = planner.partition(worlds, tested)
            result["probe:" + family] = float(planner.probe_price + planner.outcome_cost(
                branch, index, budget - 1, proved, tested))
    return result
