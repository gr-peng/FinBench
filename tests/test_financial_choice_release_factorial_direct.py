from financial_choice_release_factorial_direct import EXTENDED_LIMIT, THINKING_LIMIT, Policy, legal_request


def test_direct_policy_only_emits_available_integer_requests():
    turn = {"available_actions": [0, 2, 4], "available_probes": [1, 3]}
    assert legal_request('{"probe":3}', turn, 2) == ({"probe": 3}, True)
    assert legal_request('{"action":0}', turn, 2) == ({"action": 0}, True)
    assert legal_request('{"action":true}', turn, 2) == ({"action": 2}, False)
    assert legal_request('{"probe":2}', turn, 2) == ({"action": 2}, False)
    assert legal_request('{"action":0,"probe":1}', turn, 3) == ({"action": 0}, False)


def test_extension_reuses_the_current_prompt_and_only_retries_truncation():
    policy = Policy("case", "current release", None, thinking=True, extend=True)
    policy.state = {"round": 0, "available_actions": [0, 4], "available_probes": []}
    policy.baseline = 0
    requests = []

    def reply(prompt, limit):
        requests.append((prompt, limit))
        return ({"text": None, "finish_reason": "length"} if limit == THINKING_LIMIT else
                {"text": '{"action":4}', "finish_reason": "stop"})

    policy.request = reply
    assert policy.choose() == {"action": 4}
    assert [limit for _, limit in requests] == [THINKING_LIMIT, EXTENDED_LIMIT]
    assert requests[0][0] == requests[1][0]
    assert policy.decisions[-1]["extended"]
