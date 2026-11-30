"""Exact public behavior and avoided work for history-based aging statistics.

NumPy's quantile/mean/std remain independent numerical oracles. No copied
interpolation implementation or timing threshold is used in these tests.
"""
from dataclasses import asdict
from copy import copy, deepcopy
import pickle
import weakref

import numpy as np
import pytest

from llm_in_queuing import state as state_module
from llm_in_queuing.types import EngineState, Request


def _state(gamma=.8):
    return state_module.init_simulator_state({
        'KV_total_capacity': 8192, 'KV_safety_threshold': .7,
        'budget_tokens': 128, 'request_block_size': 8,
        'gamma': gamma, 'ageing_measure': 'history', 'schedule_method': 'AA',
    })


def _expected_threshold(waits, gamma):
    q = float(gamma) if np.isfinite(gamma) else .95
    q = float(np.clip(q, 0., 1.))
    return float(np.quantile(np.asarray(waits, dtype=np.float64), q)) if len(waits) else 0.


def _assert_exact_float(actual, expected):
    # Catch a one-ULP interpolation change that an allclose test would miss.
    assert float(actual).hex() == float(expected).hex()


def _assert_stats(state, waits):
    values = np.asarray(waits, dtype=np.float64)
    mean = float(values.mean()) if len(values) else 0.
    std = float(values.std(ddof=0)) if len(values) else 0.
    _assert_exact_float(state.wait_queue_wait_mean, mean)
    _assert_exact_float(state.wait_queue_wait_std, std)
    # Historical behavior is std*std, which need not equal np.var bitwise.
    _assert_exact_float(state.wait_queue_wait_var, std * std)


HISTORIES = [
    [],
    [0.],
    [1e-12, 1e6],
    [0., 0., 0., .25, .25, 1., 1., 10.],
    np.geomspace(1e-9, 1e9, 33).tolist(),
    np.geomspace(1e-9, 1e9, 33)[::-1].tolist(),
    [1e12 + i / 1024 for i in (0, 7, 1, 3, 3, 15, 2)],
    np.round(np.random.default_rng(7201).lognormal(0., 3., 257), 3).tolist(),
]


@pytest.mark.parametrize('waits', HISTORIES,
                         ids=['empty', 'singleton', 'two_scales', 'duplicates',
                              'sorted_odd', 'reverse_odd', 'large_offset', 'random_257'])
@pytest.mark.parametrize('gamma', [
    -1., 0., .1, 1 / 3, np.nextafter(.5, 0.), .5, np.nextafter(.5, 1.),
    .8, .95, 1., 2., np.nan, np.inf, -np.inf,
])
def test_history_threshold_matches_numpy_exactly(waits, gamma):
    state = _state(gamma)
    state.arrived_started_waits.extend(waits)
    state.current_time = 123.25
    expected = _expected_threshold(waits, gamma)
    actual = state_module.compute_and_record_aging_threshold(state)
    _assert_exact_float(actual, expected)
    assert state.aging_threshold_times == [123.25]
    _assert_exact_float(state.aging_threshold_values[0], expected)
    _assert_stats(state, waits)
    # Re-reading/recomputing the same history must not change the result.
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state), expected)
    _assert_stats(state, waits)


def _append_started(state, wait):
    request = Request(id=len(state.arrived_started_waits), arrival_time=0.,
                      prompt_len=1, answer_len=1, waiting_time=float(wait))
    state.arrived_not_started_n += 1
    state_module.mark_request_started(request, state)
    assert request.started
    assert state.arrived_not_started_n == 0
    assert state.arrived_started_n == len(state.arrived_started_waits)


def test_incremental_starts_and_changed_quantiles_match_every_prefix():
    state = _state()
    values = np.round(np.random.default_rng(81).lognormal(0., 2., 129), 2)
    probabilities = [0., .25, .5, .85, 1.]
    for index, wait in enumerate(values):
        _append_started(state, wait)
        state.current_time = float(index + 1)
        for q in probabilities:
            state.gamma = q
            threshold = state_module.compute_and_record_aging_threshold(state)
            _assert_exact_float(threshold, _expected_threshold(values[:index + 1], q))
        _assert_stats(state, values[:index + 1])
    assert len(state.aging_threshold_values) == len(values) * len(probabilities)


def test_lazy_diagnostics_keep_last_threshold_snapshot_until_next_threshold():
    state = _state(.5)
    _assert_stats(state, [])
    for wait in (1., 3., 10.):
        _append_started(state, wait)
    _assert_stats(state, [])  # No threshold has been recorded yet.
    state_module.compute_and_record_aging_threshold(state)
    # A new request can start after the last threshold but before any consumer
    # reads the diagnostics. It must not sneak into that older snapshot.
    _append_started(state, 100.)
    _assert_stats(state, [1., 3., 10.])
    state_module.compute_and_record_aging_threshold(state)
    _assert_stats(state, [1., 3., 10., 100.])
    # Invalidate an already materialized diagnostic cache on the next start.
    _append_started(state, 1000.)
    _assert_stats(state, [1., 3., 10., 100.])
    state_module.compute_and_record_aging_threshold(state)
    _assert_stats(state, [1., 3., 10., 100., 1000.])


def test_threshold_updates_do_not_rescan_numpy_history_for_unused_diagnostics(monkeypatch):
    state = _state()
    for wait in (0., 1., 2., 10.):
        _append_started(state, wait)
    original_asarray = np.asarray
    scans = []

    def observed_asarray(value, *args, **kwargs):
        if isinstance(value, list):
            scans.append(len(value))
        return original_asarray(value, *args, **kwargs)

    monkeypatch.setattr(state_module.np, 'asarray', observed_asarray)
    for q in (.1, .5, .8, .95):
        state.gamma = q
        state_module.compute_and_record_aging_threshold(state)
    assert scans == []  # Numerical diagnostics remain unevaluated on hot path.
    assert state.wait_queue_wait_mean == 3.25
    first_read_scans = len(scans)
    assert first_read_scans > 0
    for _ in range(5):
        _ = (state.wait_queue_wait_mean, state.wait_queue_wait_std, state.wait_queue_wait_var)
    assert len(scans) == first_read_scans
    _append_started(state, 20.)
    state_module.compute_and_record_aging_threshold(state)
    assert len(scans) == first_read_scans
    assert state.wait_queue_wait_mean == 6.6
    assert len(scans) > first_read_scans


def test_serialization_observes_exact_unmaterialized_diagnostics():
    state = _state()
    values = [1e12 + i / 1024 for i in (0, 1, 11, 3, 9)]
    for wait in values:
        _append_started(state, wait)
    state_module.compute_and_record_aging_threshold(state)
    serialized = asdict(state)
    array = np.asarray(values, dtype=np.float64)
    _assert_exact_float(serialized['wait_queue_wait_mean'], float(array.mean()))
    std = float(array.std(ddof=0))
    _assert_exact_float(serialized['wait_queue_wait_std'], std)
    _assert_exact_float(serialized['wait_queue_wait_var'], std * std)


def test_direct_engine_state_construction_remains_compatible():
    state = EngineState(ageing_measure='history', gamma=.75)
    for values in ([0.], [0., 3.], [0., 3., 2., 2., 100.]):
        state.arrived_started_waits.extend(values[len(state.arrived_started_waits):])
        threshold = state_module.compute_and_record_aging_threshold(state)
        _assert_exact_float(threshold, _expected_threshold(values, .75))
        _assert_stats(state, values)


MUTATORS = [
    ('setitem', lambda h: h.__setitem__(1, 15.)),
    ('same_length_slice', lambda h: h.__setitem__(slice(1, 3), [15., 17.])),
    ('growing_slice', lambda h: h.__setitem__(slice(1, 2), [15., 17.])),
    ('delitem', lambda h: h.__delitem__(1)),
    ('del_slice', lambda h: h.__delitem__(slice(1, 3))),
    ('insert', lambda h: h.insert(0, 25.)),
    ('pop', lambda h: h.pop()),
    ('remove', lambda h: h.remove(3.)),
    ('clear', lambda h: h.clear()),
    ('sort', lambda h: h.sort(reverse=True)),
    ('reverse', lambda h: h.reverse()),
    ('repeat', lambda h: h.__imul__(2)),
    ('repeat_zero', lambda h: h.__imul__(0)),
]


@pytest.mark.parametrize('name,mutate', MUTATORS, ids=[name for name, _ in MUTATORS])
def test_prefix_mutation_preserves_prior_snapshot_and_invalidates_next_threshold(name, mutate):
    state = _state(.8)
    before = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(before)
    state_module.compute_and_record_aging_threshold(state)
    # Do not read diagnostics before mutating. A lazy implementation must retain
    # the former threshold's values instead of reading the changed list later.
    mutate(state.arrived_started_waits)
    after = list(state.arrived_started_waits)
    _assert_stats(state, before)
    threshold = state_module.compute_and_record_aging_threshold(state)
    _assert_exact_float(threshold, _expected_threshold(after, .8))
    _assert_stats(state, after)


def test_replacing_same_length_history_preserves_pending_snapshot_and_external_alias():
    state = _state(.5)
    before = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(before)
    state_module.compute_and_record_aging_threshold(state)
    replacement = [0., 20., 30., 90.]
    state.arrived_started_waits = replacement
    assert state.arrived_started_waits is replacement
    _assert_stats(state, before)
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state),
                        _expected_threshold(replacement, .5))
    _assert_stats(state, replacement)
    previous = replacement.copy()
    replacement[1] = 200.  # The external alias bypasses any tracked-list mutator.
    _assert_stats(state, previous)
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state),
                        _expected_threshold(replacement, .5))
    _assert_stats(state, replacement)


def test_extend_and_augmented_assignment_preserve_snapshot_and_recompute():
    state = _state(.85)
    state.arrived_started_waits.extend([0., 1., 3.])
    state_module.compute_and_record_aging_threshold(state)
    state.arrived_started_waits += [10., 20.]
    _assert_stats(state, [0., 1., 3.])
    state_module.compute_and_record_aging_threshold(state)
    _assert_stats(state, [0., 1., 3., 10., 20.])
    state.arrived_started_waits *= 2
    _assert_stats(state, [0., 1., 3., 10., 20.])
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state),
                        _expected_threshold([0., 1., 3., 10., 20.] * 2, .85))
    _assert_stats(state, [0., 1., 3., 10., 20.] * 2)


@pytest.mark.parametrize('values', [[0., 1., np.nan], [0., 1., np.inf], [-np.inf, 0., np.inf]])
@pytest.mark.parametrize('gamma', [0., .5, 1.])
def test_nonfinite_history_preserves_numpy_fallback(values, gamma):
    state = _state(gamma)
    state.arrived_started_waits.extend(values)
    with np.errstate(all='ignore'):
        threshold = state_module.compute_and_record_aging_threshold(state)
        _assert_exact_float(threshold, _expected_threshold(values, gamma))
        _assert_stats(state, values)


@pytest.mark.parametrize('values', [
    [-0.], [-0., 0.], [0., -0., 0., -0., 1.],
    [-np.finfo(np.float64).max, np.finfo(np.float64).max],
])
@pytest.mark.parametrize('gamma', [0., .5, .8, 1.])
def test_signed_zero_and_overflow_boundaries_match_numpy_bits(values, gamma):
    state = _state(gamma)
    state.arrived_started_waits.extend(values)
    with np.errstate(all='ignore'):
        threshold = state_module.compute_and_record_aging_threshold(state)
        _assert_exact_float(threshold, _expected_threshold(values, gamma))
        _assert_stats(state, values)


@pytest.mark.parametrize('field', ['wait_queue_wait_mean', 'wait_queue_wait_std', 'wait_queue_wait_var'])
def test_explicit_diagnostic_assignment_does_not_get_undone_by_lazy_reads(field):
    state = _state()
    values = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(values)
    state_module.compute_and_record_aging_threshold(state)
    array = np.asarray(values)
    std = float(array.std(ddof=0))
    expected = {'wait_queue_wait_mean': float(array.mean()),
                'wait_queue_wait_std': std, 'wait_queue_wait_var': std * std}
    setattr(state, field, 123.)
    expected[field] = 123.
    for key, value in expected.items():
        _assert_exact_float(getattr(state, key), value)
    # Even an unchanged history recomputation resets diagnostics, as before.
    state_module.compute_and_record_aging_threshold(state)
    _assert_stats(state, values)


def test_switching_aging_measure_does_not_leak_pending_history_diagnostics():
    state = _state(.5)
    history = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(history)
    state_module.compute_and_record_aging_threshold(state)
    state.ageing_measure = 'waiting_queue'
    state.current_time = 20.
    for i, arrival in enumerate([0., 5.]):
        state_module.add_to_wait_queue(Request(id=i, arrival_time=arrival, prompt_len=1, answer_len=1), state)
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state), 17.5)
    _assert_stats(state, [20., 15.])
    state.ageing_measure = 'history'
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state),
                        _expected_threshold(history, .5))
    _assert_stats(state, history)


@pytest.mark.parametrize('roundtrip', [deepcopy, lambda x: pickle.loads(pickle.dumps(x))],
                         ids=['deepcopy', 'pickle'])
def test_copied_state_preserves_snapshot_and_owns_independent_history(roundtrip):
    state = _state(.8)
    before = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(before)
    state_module.compute_and_record_aging_threshold(state)
    state.arrived_started_waits.append(100.)
    clone = roundtrip(state)
    assert clone is not state
    assert clone.arrived_started_waits is not state.arrived_started_waits
    _assert_stats(state, before)
    _assert_stats(clone, before)
    clone.arrived_started_waits[1] = 200.
    _assert_stats(clone, before)
    copied_values = [0., 200., 3., 9., 100.]
    _assert_exact_float(state_module.compute_and_record_aging_threshold(clone),
                        _expected_threshold(copied_values, .8))
    _assert_stats(clone, copied_values)
    assert list(state.arrived_started_waits) == before + [100.]
    assert len(state.aging_threshold_values) == 1
    assert len(clone.aging_threshold_values) == 2
    _assert_stats(state, before)
    state_module.compute_and_record_aging_threshold(state)
    _assert_stats(state, before + [100.])


def test_retaining_history_does_not_retain_entire_engine_state():
    state = _state()
    state.arrived_started_waits.extend([0., 1., 3.])
    state_module.compute_and_record_aging_threshold(state)
    history = state.arrived_started_waits
    owner = weakref.ref(state)
    del state
    # Keep history alive deliberately: a strong back-reference would retain
    # all finished requests and batch snapshots, even after dropping the state.
    assert owner() is None
    history.append(10.)
    assert list(history) == [0., 1., 3., 10.]


def test_shallow_copy_keeps_alias_but_does_not_steal_history_owner(monkeypatch):
    state = _state(.8)
    before = [0., 1., 3., 9.]
    state.arrived_started_waits.extend(before)
    state_module.compute_and_record_aging_threshold(state)
    clone = copy(state)
    assert clone.arrived_started_waits is state.arrived_started_waits
    clone.gamma = .25
    clone.arrived_started_waits.append(100.)
    after = before + [100.]
    _assert_stats(state, before)
    _assert_stats(clone, before)
    _assert_exact_float(state_module.compute_and_record_aging_threshold(clone),
                        _expected_threshold(after, .25))
    _assert_stats(clone, after)
    _assert_stats(state, before)  # Scalar diagnostic fields are not shared.
    expected = _expected_threshold(after, .8)
    original_asarray = np.asarray
    scans = []

    def observed_asarray(value, *args, **kwargs):
        if isinstance(value, list):
            scans.append(len(value))
        return original_asarray(value, *args, **kwargs)

    monkeypatch.setattr(state_module.np, 'asarray', observed_asarray)
    _assert_exact_float(state_module.compute_and_record_aging_threshold(state), expected)
    assert scans == []  # Shallow copying must not disable the original fast path.
    _assert_stats(state, after)


@pytest.mark.parametrize('policy', ['AA', 'QBA'])
def test_simulator_returns_materialized_diagnostics_for_vars_consumers(policy):
    from llm_in_queuing import simulator
    cfg = {
        'admission_number': 64, 'lambda_arrival': 100., 'seed': 42,
        'norm_ratio': .7, 'norm_loc': 40., 'norm_scale': 10.,
        'pareto_shape': 1.4, 'pareto_scale': 20.,
        'beta0': 3., 'beta1': .75, 'sigma': .3,
        'answer_len_cap': 128, 'prompt_len_cap': 64,
        'TN': 0., 'TP': 0., 'FN': 0., 'FP': 0., 'label_threshold_percentail': .85,
        'KV_total_capacity': 1024, 'KV_safety_threshold': .7,
        'budget_tokens': 128, 'request_block_size': 8,
        'schedule_method': policy, 'gamma': .8, 'quota_k': 5, 'ageing_measure': 'history',
        'steady_state': {'enabled': False},
    }
    metrics, state = simulator.run(cfg, return_state=True)
    assert metrics
    assert isinstance(state, state_module.HistoryStatsState)
    assert len(state.finished_queue) == cfg['admission_number']
    assert state.aging_threshold_values
    fields = ('wait_queue_wait_mean', 'wait_queue_wait_std', 'wait_queue_wait_var')
    # Capture __dict__ before any property could materialize pending values.
    snapshot = {key: vars(state)[key] for key in fields}
    for key in fields:
        _assert_exact_float(snapshot[key], getattr(state, key))
    assert snapshot['wait_queue_wait_mean'] > 0.
