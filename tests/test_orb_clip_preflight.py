import math

from orb_clip_alignment.check_preflight import binomial_upper_tail


def test_binomial_upper_tail_matches_small_closed_form():
    expected = math.comb(5, 4) * 0.2**4 * 0.8 + 0.2**5
    assert math.isclose(binomial_upper_tail(5, 4, 0.2), expected, rel_tol=1e-12)


def test_four_hits_out_of_83_are_significant_against_random_retrieval():
    p_value = binomial_upper_tail(83, 4, 1.0 / 83)
    assert p_value < 0.05


def test_three_hits_out_of_83_are_not_significant_against_random_retrieval():
    p_value = binomial_upper_tail(83, 3, 1.0 / 83)
    assert p_value >= 0.05
