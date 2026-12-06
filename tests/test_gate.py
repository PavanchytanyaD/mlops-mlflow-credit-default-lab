from credit_lab.registry import decide


def test_first_model_above_minimum_is_promoted():
    promote, reason = decide(0.745, None, 0.70)
    assert promote and "first model" in reason


def test_first_model_below_minimum_is_rejected():
    promote, reason = decide(0.65, None, 0.70)
    assert not promote and "below the minimum" in reason


def test_better_model_replaces_champion():
    promote, _ = decide(0.79, 0.745, 0.70)
    assert promote


def test_worse_model_is_rejected():
    promote, reason = decide(0.74, 0.79, 0.70)
    assert not promote and "does not beat" in reason


def test_equal_model_is_rejected():
    # a tie is not an improvement, keep the model that is already serving
    promote, _ = decide(0.79, 0.79, 0.70)
    assert not promote


def test_minimum_is_checked_before_champion():
    promote, reason = decide(0.69, 0.60, 0.70)
    assert not promote and "below the minimum" in reason
