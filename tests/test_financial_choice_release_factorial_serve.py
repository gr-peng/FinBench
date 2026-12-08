from financial_choice_release_factorial_bench import fixtures, hindsight, make_manifest, simulate
from financial_choice_release_factorial_reveal import compare
from financial_choice_release_factorial_serve import BALANCED_ARRIVAL, serve


def test_agent_can_buy_receipt_and_cannot_see_late_calendar_early():
    cases = fixtures()
    manifest, public = make_manifest(cases)
    tasks = {task["id"]: task for task in public["tasks"]}
    group = sorted((row for row in manifest["rows"] if row["layout"] == "liquidity-09" and row["seed"] == 9
                    and row["scope"] == "full" and row["rule"] == "r15" and row["fee"] == 1),
                   key=lambda row: row["reuse"])

    def play(row):
        events = []
        baselines = {}

        def send(event):
            events.append(event)
            if event["type"] == "turn":
                baselines[event["round"]] = event["baseline_action"]

        def act():
            recent = events[-1]
            if recent["type"] == "turn" and recent["round"] == 0:
                return {"action": True}
            if recent["type"] == "invalid" and recent["available_probes"]:
                return {"probe": recent["available_probes"][0]}
            own = recent["available_actions"]
            reference = baselines[recent["round"]]
            return {"action": reference if reference in own else own[0]}

        score = serve(cases[row["layout"]], row, tasks[row["id"]], public["interface"], send, act, late=True)
        assert "id" not in events[0]["task"] and "response_calendar" not in events[0]["task"]
        assert any(event["type"] == "invalid" for event in events)
        receipts = [event for event in events if event["type"] == "receipt"]
        assert len(receipts) == score["audited"] == 1
        assert receipts[0]["fee"] == row["fee"] and receipts[0]["available_probes"] == ()
        settlements = [event for event in events if event["type"] == "settlement"]
        assert len(settlements) == 18
        assert sum(event["net"] for event in settlements) == score["net"]
        assert sum(event["fees"] for event in settlements) == score["fees"]
        assert not score["prefix_breach"]
        end = next(i for i, event in enumerate(events) if event["type"] == "calendar")
        assert events[end + 1]["round"] == 4
        return events[:end]

    assert play(group[0]) == play(group[-1])


def test_common_prefix_has_exact_independent_optima_and_nonzero_gap():
    cases = fixtures()
    manifest, _ = make_manifest(cases)
    group = sorted((row for row in manifest["rows"] if row["layout"] == "rebate-08" and row["seed"] == 10
                    and row["scope"] == "briefed" and row["rule"] == "r15" and row["fee"] == 1),
                   key=lambda row: row["reuse"])
    case = cases[group[0]["layout"]]
    credit = simulate(case, group[0], {}, study="planning")["entry_credit"]
    worlds = [{**r, "entry_credit": credit, "hindsight": hindsight(case, r, credit, ("no-audit", "shared"))}
              for r in group]
    result = compare(case, worlds, return_plans=True)
    assert result["no-audit"]["gap_sum"] == 0
    assert result["shared"]["gap_sum"] == 1
    assert result["shared"]["early_optimal_buys"] == [[1], [1], [1]]
    assert result["shared"]["late_buys"] == 1
    assert all(len(plan) == 18 for plan in result["shared"]["early_plans"] + result["shared"]["late_plans"])
    assert all(plan[:4] == result["shared"]["late_prefix"] for plan in result["shared"]["late_plans"])


def test_notice_reveal_precedes_decision_without_leaking_the_rule_in_the_prefix():
    cases = fixtures()
    manifest, public = make_manifest(cases)
    tasks = {task["id"]: task for task in public["tasks"]}
    group = [row for row in manifest["rows"] if row["layout"] == "liquidity-09" and row["seed"] == 9
             and row["scope"] == "full" and row["rule"] in ("r07", "r15") and row["fee"] == 1 and row["reuse"] == 4]

    def play(row, at):
        events = []

        def receive():
            event = events[-1]
            baseline = event["baseline_action"]
            allowed = event["available_actions"]
            return {"action": baseline if baseline in allowed else allowed[0]}

        serve(cases[row["layout"]], row, tasks[row["id"]], public["interface"], events.append, receive, notice_at=at)
        assert "id" not in events[0]["task"]
        assert events[0]["notice_reveal_round"] == at
        old, published = [i for i, event in enumerate(events) if event["type"] == "notice"]
        assert (events[old]["version"], events[old]["round"]) == ("archived", 0)
        assert (events[published]["version"], events[published]["round"]) == ("current", at)
        assert events[published + 1]["type"] == "turn" and events[published + 1]["round"] == at
        return events[:published], events[published]["document"]

    for at in (0, 1, 4):
        left, right = [play(row, at) for row in group]
        assert left[0] == right[0]
        assert left[1] != right[1]


def test_uncertain_notice_exposes_a_prior_and_only_observed_publication():
    cases = fixtures()
    manifest, public = make_manifest(cases)
    row = next(task for task in manifest["rows"] if task["layout"] == "liquidity-09" and task["reuse"] == 4)
    task = next(task for task in public["tasks"] if task["id"] == row["id"])

    def play(at):
        events = []

        def receive():
            decision = events[-1]
            if decision["type"] == "turn" and decision["round"] == 1:
                return {"probe": 3}
            if decision["type"] == "turn" and decision["available_probes"]:
                return {"probe": decision["available_probes"][0]}
            return {"action": decision["available_actions"][0]}

        serve(cases[row["layout"]], row, task, public["interface"], events.append, receive,
              notice_at=at, arrival_weights=BALANCED_ARRIVAL)
        assert "id" not in events[0]["task"] and "notice_reveal_round" not in events[0]
        assert events[0]["notice_arrival_weights"] == BALANCED_ARRIVAL
        assert events[0]["pre_notice_purchase_limit"] == 1
        index = next(i for i, event in enumerate(events) if event.get("version") == "current")
        assert events[index]["round"] == at and events[index + 1]["round"] == at
        return events, index

    on_time, split = play(3)
    late, _ = play(4)
    assert on_time[:split] == late[:split]
    assert late[split]["type"] == "turn" and late[split]["round"] == 3
    assert any(event["type"] == "invalid" and not event["available_probes"] for event in late[:split])
    assert [event["round"] for event in on_time if event["type"] == "receipt"] == [0, 3]
    assert [event["round"] for event in late if event["type"] == "receipt"] == [0]
