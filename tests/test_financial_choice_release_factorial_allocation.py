from fractions import Fraction

from financial_choice_release_factorial_allocation import assignment_distribution, convolve, matched_oracles


def test_count_matched_allocation_uses_exact_expectation_and_keeps_counts():
    values = ({0: 0, 1: 10, 2: 11}, {0: 5, 1: 4, 2: 3}, {0: 2, 1: 6, 2: 9})
    chosen, random, upper = matched_oracles(values, (0, 1, 2))
    assert (chosen, random, upper) == (13, Fraction(50, 3), 24)
    assert upper < sum(max(table.values()) for table in values)


def test_infeasible_counts_do_not_enter_the_matched_assignment():
    values = ({0: 3, 2: 4}, {0: -2, 2: -6})
    assert matched_oracles(values, (2, 0)) == (2, -0.5, 2)


def test_identical_receipt_counts_are_not_permuted_as_distinguishable_labels():
    values = ({0: 0, 1: 3}, {0: 0, 1: 1}, {0: 0, 1: 2})
    null = assignment_distribution(values, (1, 0, 0))
    assert null == {1: 1, 2: 1, 3: 1}
    assert convolve(null, null) == {2: 1, 3: 2, 4: 3, 5: 2, 6: 1}
