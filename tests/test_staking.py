from staking_engine import fractional_kelly_stake, min_edge_ok


def test_min_edge_ok() -> None:
    assert min_edge_ok(0.55, 0.50, min_edge=0.03) is True
    assert min_edge_ok(0.52, 0.50, min_edge=0.03) is False


def test_kelly_zero_when_no_edge() -> None:
    s = fractional_kelly_stake(0.5, 2.0, 1000.0, kelly_fraction=0.25, single_bet_cap=0.05)
    assert s == 0.0
