import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from train_player_models import interval_offset


def test_interval_offset_is_signed():
    # Widening is passed through (QB/K under-cover raw).
    assert interval_offset(1.6) == 1.6
    # Shrinking is allowed for over-wide ranges (WR/RB, and TE when estimable).
    assert interval_offset(-0.4) == -0.4
    assert interval_offset(0.0) == 0.0


def test_interval_offset_floor_prevents_collapse():
    assert interval_offset(-10.0) == -2.0
