"""Reproduce one synthetic experiment policy/coordinate against frozen data.

``run_case(case, cfg, frozen) -> (actual, expected)`` returns dictionaries keyed
by the original NPZ field names. Values are scalars, or complete window vectors
(including edges), never means across seeds. ``frozen`` is an NPZ mapping loaded
with allow_pickle=False. ``cfg`` must be a full corresponding experiment YAML
configuration overridden by the frozen metadata's ``cfg_sim_snapshot``.

Required case fields: experiment (fig11, fig12, fig13, fig14, fig15_short or
fig15_long), policy (FCFS/PSF/AA/QBA), seed (the actual frozen seed value), and
indices. Indices use NPZ coordinate names: composition_scales, lambdas,
percentiles, error_names, lengths, capacities as applicable. Short aliases
scale, load, p, error, length, capacity are accepted. Fig14 additionally requires
label_reference_n from meta['label_reference']['n_ref']; it is absent from its
NPZ. Fig15 reads its immutable n_ref from the NPZ itself.

Every sweep axis is reduced to one coordinate and only the requested policy is
run. Neither admission_number nor the selected long-stream length is shortened.
The original complete reference stream is still generated before taking a
prefix, preserving the labels, request generation order and original seed.
The repository engine includes the numerically equivalent performance changes;
no external cloud patch, cached output, or pre-existing simulation state is used.
Run cases in separate processes when parallelizing: the existing experimental
adapters temporarily replace a module-level workload generator.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

PREFIXES = {"FCFS": "fcfs", "PSF": "psf", "AA": "psfa", "QBA": "psfaq"}
ALIASES = {"composition_scales": "scale", "lambdas": "load",
           "percentiles": "p", "error_names": "error", "lengths": "length",
           "capacities": "capacity"}


def _coordinate(case, frozen, name):
    indices = case["indices"]
    supplied = [indices[k] for k in (name, ALIASES[name]) if k in indices]
    if not supplied or any(isinstance(x, bool) or not isinstance(x, (int, np.integer))
                           for x in supplied):
        raise ValueError(f"Missing or invalid integer coordinate {name}")
    if any(x != supplied[0] for x in supplied):
        raise ValueError(f"Conflicting coordinate aliases for {name}")
    index = int(supplied[0])
    axis = np.asarray(frozen[name])
    if axis.ndim != 1 or not 0 <= index < axis.size:
        raise ValueError(f"Coordinate {name}[{index}] is outside the frozen axis")
    return index, axis[index:index + 1]


def _scalar(frozen, name):
    value = np.asarray(frozen[name])
    if value.size != 1:
        raise ValueError(f"Expected one frozen {name}, got shape {value.shape}")
    return value.reshape(-1)[0].item()


def run_case(case: dict, cfg: dict, frozen) -> tuple[dict, dict]:
    """Run exactly one policy point and return all comparable diagnostics."""
    experiment = case["experiment"]
    if experiment not in {"fig11", "fig12", "fig13", "fig14", "fig15_short", "fig15_long"}:
        raise ValueError(f"Unsupported synthetic experiment: {experiment}")
    policy = case["policy"]
    if policy not in PREFIXES:
        raise ValueError(f"Unsupported policy: {policy}")
    seed = case["seed"]
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("Seed must be an integer value from the frozen seeds axis")
    matches = np.flatnonzero(np.asarray(frozen["seeds"]) == int(seed))
    if matches.size != 1:
        raise ValueError(f"Seed {seed} must occur exactly once in frozen data")
    si = int(matches[0])
    ai, scales = _coordinate(case, frozen, "composition_scales")
    cfg = deepcopy(cfg)
    if experiment in {"fig14", "fig15_short", "fig15_long"}:
        # These experiment entry points explicitly enable the side-channel
        # diagnostics, even though cfg_sim_snapshot omits this flag.
        cfg["mech_diag_enabled"] = True
    prefix = PREFIXES[policy]
    actual, expected = {}, {}

    def put(key, value, reference_index, local_ndim):
        # Index only the sweep dimensions, leaving full window vectors intact.
        actual[key] = np.asarray(value)[(0,) * local_ndim].copy()
        expected[key] = np.asarray(frozen[key])[reference_index].copy()

    def simple(rows, diag, work, index):
        for group in (rows[policy], diag[policy]):
            for key, value in group.items():
                put(f"{prefix}_{key}_runs", value, index, len(index))
        for key, value in work.items():
            put(f"{key}_runs", value, index, len(index))

    if experiment == "fig11":
        from scripts.experiment import sweep_request_composition as exp
        result = exp._run_request_composition_sweep(
            cfg, float(_scalar(frozen, "reference_lambda")), scales, [policy], [int(seed)])
        simple(*result, (si, ai))
    elif experiment == "fig12":
        from scripts.experiment import sweep_p_error_composition as exp
        pi, percentiles = _coordinate(case, frozen, "percentiles")
        ei, names = _coordinate(case, frozen, "error_names")
        spec = [(str(names[0]), float(frozen["error_eps_sl"][ei]),
                 float(frozen["error_eps_ls"][ei]))]
        result = exp._run_p_error_composition_sweep(
            cfg, float(_scalar(frozen, "reference_lambda")), scales,
            percentiles, spec, [policy], [int(seed)])
        simple(*result, (si, ai, pi, ei))
    elif experiment == "fig13":
        from scripts.experiment import sweep_composition_load as exp
        li, loads = _coordinate(case, frozen, "lambdas")
        result = exp._run_composition_load_sweep(cfg, scales, loads, [policy], [int(seed)])
        simple(*result, (si, ai, li))
    elif experiment == "fig14":
        from scripts.experiment import sweep_long_stream as exp
        li, loads = _coordinate(case, frozen, "lambdas")
        ni, lengths = _coordinate(case, frozen, "lengths")
        n_ref = case.get("label_reference_n")
        if (isinstance(n_ref, bool) or not isinstance(n_ref, (int, np.integer))
                or int(n_ref) < int(np.max(frozen["lengths"]))):
            raise ValueError("fig14 requires the original metadata label_reference.n_ref")
        rows, diag, stream, mech, transform, prefix_diag, windows, _ = exp._run_long_stream_sweep(
            cfg, scales, loads, lengths, [policy], [int(seed)],
            int(_scalar(frozen, "n_windows")), label_reference_n=int(n_ref))
        index = (si, ai, li, ni)
        metrics = {}
        for group in (rows[policy], diag[policy], stream[policy], mech[policy]):
            metrics.update(group)
            for key, value in group.items():
                put(f"{prefix}_{key}_runs", value, index, 4)
        for key, value in transform.items():
            put(f"transform_{key}", value, (si, ai, li), 3)
        for key, value in prefix_diag.items():
            put(f"prefix_{key}", value, index, 4)
        for mode, fields in windows[policy].items():
            for key, value in fields.items():
                put(f"{prefix}_{mode}_{key}_runs", value, index, 4)
        # The frozen fig14 mechanism grid has k=5 and N=100000. When the main
        # point has that exact configuration, it is also the mechanism-grid
        # experiment: assert its independent frozen fields without a second run.
        if (policy == "QBA" and "mech_n" in frozen and "mech_ks" in frozen
                and int(lengths[0]) == int(_scalar(frozen, "mech_n"))):
            ks = np.flatnonzero(np.asarray(frozen["mech_ks"]) == int(cfg["quota_k"]))
            if ks.size == 1:
                for key in exp._MECHK_KEYS:
                    put(f"mechk_{key}", metrics[key], (si, ai, li, int(ks[0])), 4)
    else:
        from scripts.experiment import sweep_kv_capacity as exp
        li, loads = _coordinate(case, frozen, "lambdas")
        ki, capacities = _coordinate(case, frozen, "capacities")
        ni, lengths = _coordinate(case, frozen, "lengths")
        n_ref = int(_scalar(frozen, "n_ref"))
        if n_ref < int(np.max(frozen["lengths"])):
            raise ValueError("Frozen reference length is shorter than its request streams")
        # A frozen scalar is the actual experiment value, not an arbitrary new
        # capacity-dependent safety gate.
        cfg["KV_safety_threshold"] = float(_scalar(frozen, "safety_ratio"))
        result = exp._run_kv_capacity_sweep(
            cfg, scales, loads, capacities, lengths, [policy], [int(seed)],
            int(_scalar(frozen, "n_windows")), label_reference_n=n_ref)
        index = (si, ai, li, ki, ni)
        for group_name, keys in exp._POLICY_SUBDICTS:
            for key in keys:
                put(f"{prefix}_{key}_runs", result[group_name][policy][key], index, 5)
        for key, value in result["transform"].items():
            put(f"transform_{key}", value, (si, ai, li), 3)
        for key, value in result["prefix"].items():
            put(f"prefix_{key}", value, (si, ai, li, ni), 4)
        for mode, fields in result["window"][policy].items():
            for key, value in fields.items():
                put(f"{prefix}_{mode}_{key}_runs", value, index, 5)
    if not actual:
        raise AssertionError("A reproduction case must assert at least one result")
    return actual, expected
