"""Portable frozen replay inputs must preserve the complete stream identity."""
from dataclasses import asdict, fields

import numpy as np
import pytest

from scripts import real_trace_transfer as rt
from scripts.repro.realtrace_points import load_window


@pytest.fixture
def window():
    return rt.ReplayWindow(
        wid=7,
        # Simultaneous arrivals are intentional and must remain present.
        arrivals=np.array([0.0, 0.0, 0.5, 1.0], dtype=np.float64),
        p_base=np.array([20, 30, 40, 50], dtype=np.int64),
        d_base=np.array([10, 20, 30, 40], dtype=np.int64),
        ids=np.arange(4, dtype=np.int64),
        raw_lambda=4.0,
        span=1.0,
        label_threshold_a1=35.5,
        fixed_ans_mask=np.array([False, False, False, True]),
        fixed_tot_mask=np.array([False, False, False, True]),
        source_key="week:fixture.csv:1234:1238",
    )


def write_input(tmp_path, window, **changes):
    payload = asdict(window)
    payload.update(changes)
    path = tmp_path / "input.npz"
    np.savez_compressed(path, **payload)
    return path


def test_frozen_input_round_trip_is_exact(tmp_path, window):
    restored = load_window(write_input(tmp_path, window), window=7,
                           input_digest=rt._win_digest(window))
    for field in fields(window):
        expected, actual = getattr(window, field.name), getattr(restored, field.name)
        if isinstance(expected, np.ndarray):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
        else:
            assert actual == expected
    assert restored.arrivals[0] == restored.arrivals[1]
    assert restored.source_key == window.source_key


def test_rejects_wrong_global_window(tmp_path, window):
    with pytest.raises(ValueError, match="different global window"):
        load_window(write_input(tmp_path, window), window=8)


def test_rejects_changed_content_digest(tmp_path, window):
    changed = window.d_base.copy()
    changed[-1] += 1
    with pytest.raises(ValueError, match="checkpoint digest"):
        load_window(write_input(tmp_path, window, d_base=changed),
                    input_digest=rt._win_digest(window))


@pytest.mark.parametrize("changes, message", [
    ({"p_base": np.array([20, 30, 40], dtype=np.int64)}, "equal-length"),
    ({"ids": np.array([0, 1, 3, 2], dtype=np.int64)}, "original order"),
    ({"arrivals": np.array([0.0, 0.5, 0.4, 1.0])}, "arrival order"),
    ({"arrivals": np.array([0.0, np.nan, 0.5, 1.0])}, "arrival order"),
    ({"arrivals": np.array([0.1, 0.1, 0.5, 1.0])}, "origin/span"),
    ({"span": 2.0}, "origin/span"),
    ({"arrivals": np.array([0.0, 0.0, 0.5, 1.0], dtype=np.float32)}, "float64"),
    ({"p_base": np.array([20, 30, 40, 50], dtype=np.int32)}, "int64"),
    ({"fixed_ans_mask": np.array([0, 0, 0, 1], dtype=np.uint8)}, "boolean mask"),
])
def test_rejects_malformed_replay_inputs(tmp_path, window, changes, message):
    with pytest.raises(ValueError, match=message):
        load_window(write_input(tmp_path, window, **changes))
