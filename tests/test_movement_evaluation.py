import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from evaluate_movement_ledger import (  # noqa: E402
    MIN_GRADED,
    TOTAL_MAE_TOLERANCE,
    paired_bootstrap,
    promotion_gate,
)


def _row(y, pure, final, total_pure=48.0, total_final=48.0, actual_total=48.0, applied=True):
    return {
        "graded": True,
        "actual_home_win": y,
        "actual_total": actual_total,
        "model_prob_pure": pure,
        "model_prob_final": final,
        "model_total_pure": total_pure,
        "model_total_final": total_final,
        "adjustment": {"applied": applied},
    }


def _rows(delta_toward_truth, total_pure=48.0, total_final=48.0, n=MIN_GRADED + 20):
    """Alternate home wins and losses.

    ``delta_toward_truth`` > 0 moves the final probability toward the observed
    result, which lowers log loss; < 0 moves it away and raises log loss.
    """
    rows = []
    for i in range(n):
        y = 1 if i % 2 == 0 else 0
        pure = 0.55
        final = pure + delta_toward_truth if y == 1 else pure - delta_toward_truth
        rows.append(_row(y, pure, round(final, 5), total_pure, total_final))
    return rows


def test_sample_floor_blocks_any_verdict():
    rows = _rows(0.10, n=MIN_GRADED - 1)
    gate = promotion_gate(rows)
    assert gate["ready"] is False
    assert gate["verdict"] == "insufficient_sample"
    assert gate["criteria"]["sample_floor"] is False


def test_clear_gain_promotes():
    rows = _rows(0.10)
    gate = promotion_gate(rows)
    assert gate["ready"] is True
    assert gate["verdict"] == "promote"
    assert gate["criteria"] == {
        "sample_floor": True,
        "log_loss_ci_excludes_zero": True,
        "brier_ci_excludes_zero": True,
        "totals_not_materially_worse": True,
    }
    assert gate["primary"]["log_loss"]["ci80"][0] > 0
    assert gate["primary"]["brier"]["ci80"][0] > 0


def test_unchanged_blend_holds_at_zero_delta():
    rows = _rows(0.0)
    gate = promotion_gate(rows)
    assert gate["ready"] is True
    assert gate["verdict"] == "hold"
    assert gate["primary"]["log_loss"]["delta"] == 0.0
    assert gate["primary"]["log_loss"]["ci80"] == [0.0, 0.0]
    assert gate["criteria"]["log_loss_ci_excludes_zero"] is False


def test_worse_blend_holds():
    rows = _rows(-0.10)
    gate = promotion_gate(rows)
    assert gate["verdict"] == "hold"
    assert gate["primary"]["log_loss"]["delta"] < 0
    assert gate["criteria"]["log_loss_ci_excludes_zero"] is False


def test_totals_regression_vetoes_promotion():
    # Moneyline clearly improves, totals MAE regresses past the veto margin.
    rows = _rows(
        0.10,
        total_pure=48.0,
        total_final=48.0 + TOTAL_MAE_TOLERANCE + 0.5,
    )
    gate = promotion_gate(rows)
    assert gate["criteria"]["log_loss_ci_excludes_zero"] is True
    assert gate["criteria"]["brier_ci_excludes_zero"] is True
    assert gate["criteria"]["totals_not_materially_worse"] is False
    assert gate["verdict"] == "hold"


def test_ungraded_rows_are_excluded():
    rows = _rows(0.10)
    rows.append({**_row(1, 0.9, 0.9), "graded": False})
    gate = promotion_gate(rows)
    assert gate["primary"]["n"] == MIN_GRADED + 20
    assert gate["graded"] == MIN_GRADED + 20


def test_bootstrap_is_deterministic():
    pure = [0.70] * 60 + [0.60] * 60
    final = [0.50] * 60 + [0.55] * 60
    first = paired_bootstrap(pure, final)
    second = paired_bootstrap(pure, final)
    assert first == second
    assert first["delta"] > 0
    assert first["n"] == len(pure)


def test_bootstrap_empty_sample_is_none():
    assert paired_bootstrap([], []) is None
