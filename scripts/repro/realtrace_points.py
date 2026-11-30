"""Replay one frozen real-trace point, without running a sweep or shortening N.

``run_case(case, cfg, frozen)`` returns matching ``(actual, expected)`` mappings.
``case`` names ``realtrace_A`` .. ``realtrace_E``, a policy, a global ``window``,
an ``input_path``, the original ``err_seed``, and zero-based ``indices`` keyed by
the corresponding NPZ axis names. ``cfg`` is the original effective configuration.

The portable input NPZ contains every ReplayWindow field, using numeric/Unicode
arrays only: wid, arrivals, p_base, d_base, ids, raw_lambda, span,
label_threshold_a1, fixed_ans_mask, fixed_tot_mask, source_key. The manifest must
hash this input; an optional ``input_digest`` additionally checks the original
checkpoint's content digest. The complete reference window is retained even for
a D prefix point. E reads its shared scale from the full frozen experiment.

The repository experiment helpers and numerically equivalent engine optimizations
are used directly; no external cloud optimization module is imported. Original
frozen metadata retains the provenance of the run that produced the baseline.
One call runs exactly one policy simulation, including B's shared references.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


POLICIES = {"FCFS": "fcfs", "PSF": "psf", "AA": "psfa", "QBA": "psfaq"}
ARRAY_FIELDS = ("arrivals", "p_base", "d_base", "ids", "fixed_ans_mask", "fixed_tot_mask")
SCALAR_FIELDS = ("wid", "raw_lambda", "span", "label_threshold_a1", "source_key")


def load_window(path, *, window=None, input_digest=None):
    """Load the exact post-loader stream; never reconstruct or normalize time."""
    from scripts import real_trace_transfer as rt

    with np.load(Path(path), allow_pickle=False) as source:
        values = {key: np.array(source[key], copy=True) for key in ARRAY_FIELDS}
        values.update({key: source[key].item() for key in SCALAR_FIELDS})
    values["wid"] = int(values["wid"])
    for key in ("raw_lambda", "span", "label_threshold_a1"):
        values[key] = float(values[key])
    values["source_key"] = str(values["source_key"])
    n = values["arrivals"].size
    if not n or any(values[key].shape != (n,) for key in ARRAY_FIELDS):
        raise ValueError("Frozen replay input must contain equal-length 1-D arrays")
    if values["arrivals"].dtype != np.dtype("float64"):
        raise ValueError("Arrival timestamps must retain the original float64 precision")
    for key in ("p_base", "d_base", "ids"):
        if values[key].dtype != np.dtype("int64"):
            raise ValueError(f"Frozen {key} must be int64")
    for key in ("fixed_ans_mask", "fixed_tot_mask"):
        if values[key].dtype.kind != "b":
            raise ValueError(f"Frozen {key} must be a boolean mask")
    if not np.array_equal(values["ids"], np.arange(n, dtype=np.int64)):
        raise ValueError("Frozen request IDs must retain their original order")
    if not np.isfinite(values["arrivals"]).all() or np.any(np.diff(values["arrivals"]) < 0):
        raise ValueError("Invalid frozen arrival order")
    if values["arrivals"][0] != 0 or values["span"] != float(values["arrivals"][-1]):
        raise ValueError("Frozen stream origin/span differ from the original loader")
    if window is not None and int(window) != values["wid"]:
        raise ValueError("Frozen input belongs to a different global window")
    win = rt.ReplayWindow(**values)
    if input_digest is not None and rt._win_digest(win) != input_digest:
        raise ValueError("Frozen input differs from the original checkpoint digest")
    return win


def run_case(case, cfg, frozen):
    """Return every policy statistic/window vector and shared diagnostic at a point."""
    from scripts import real_trace_transfer as rt

    experiment = case["experiment"]
    if experiment not in {f"realtrace_{m}" for m in "ABCDE"}:
        raise ValueError(f"Unsupported real-trace experiment: {experiment}")
    module = experiment[-1]
    policy = case["policy"]
    if policy not in POLICIES:
        raise ValueError(f"Unsupported real-trace policy: {policy}")
    prefix = POLICIES[policy]
    indices = dict(case.get("indices", {}))
    permitted = {
        "A": {"composition_scales", "capacities", "lambdas"},
        "B": {"capacities", "ps", "ks"},
        "C": {"capacities", "err_names"},
        "D": {"lengths", "composition_scales", "capacities", "lambdas"},
        "E": {"capacities"},
    }[module]
    if set(indices) - permitted:
        raise ValueError(f"Unexpected point axes: {sorted(set(indices) - permitted)}")

    def axis(name):
        values = np.asarray(frozen[name])
        index = indices.get(name, 0)
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
            raise ValueError(f"Axis index {name} must be an integer")
        if values.ndim != 1 or not 0 <= index < len(values):
            raise ValueError(f"Axis index {name}={index} is outside the frozen grid")
        return int(index), values[index].item()

    wid = int(case["window"])
    matches = np.flatnonzero(np.asarray(frozen["windows"]) == wid)
    if len(matches) != 1:
        raise ValueError(f"Global window {wid} is missing or duplicated in freeze")
    wi = int(matches[0])
    win = load_window(case["input_path"], window=wid, input_digest=case.get("input_digest"))
    if len(win.ids) != int(np.asarray(frozen["pre_n_requests"])[wi]):
        raise ValueError("Frozen replay input was shortened relative to the experiment")
    # The full statistic windows, including all vector entries, are compared.
    w = np.asarray(frozen[f"{prefix}_time_edges"]).shape[-1] - 1
    if w < 1:
        raise ValueError("Invalid number of frozen statistic windows")
    err_seed = int(case["err_seed"])
    ki, capacity = axis("capacities")
    actual, expected = {}, {}

    def record(key, value, tail=()):
        if key in actual:
            raise ValueError(f"Duplicate comparison key: {key}")
        actual[key] = np.asarray(value)
        expected[key] = np.asarray(frozen[key])[(wi,) + tuple(tail)]

    for key, value in rt._compute_pre_stats(win, cfg).items():
        record(f"pre_{key}", value)

    p_new, d_new = win.p_base.copy(), win.d_base.copy()
    n_take = len(win.ids)
    local = None
    extra = {}
    if module in {"A", "D"}:
        ai, scale = axis("composition_scales")
        li, lam = axis("lambdas")
        p_new, d_new = rt._compose_lengths(win.p_base, win.d_base, float(scale), cfg)
        threshold = float(np.quantile(d_new.astype(np.float64), float(cfg["label_threshold_percentail"])))
        # Keep original transform diagnostics and full-window reference threshold.
        transform = rt._WindowStore(1, {f"transform_{key}": (1,) for key in rt._LONG_TRANSFORM_KEYS}, {})
        rt._fill_transform(transform, 0, 0, p_new, d_new, threshold, win, cfg)
        for key, values in transform.data.items():
            record(key, values[0, 0], (ai,))
        if module == "D":
            ni, n_take = axis("lengths")
            n_take = int(n_take)
            if not 1 <= n_take <= len(win.ids):
                raise ValueError("Requested prefix is outside its full reference stream")
            cell_index, prefix_index = (ni, ai, ki, li), (ai, ni)
        else:
            cell_index, prefix_index = (ai, ki, li), (ai,)
        _, pi_s = rt._prefix_short_ratio(d_new, n_take, threshold)
        record("prefix_pi_s", pi_s, prefix_index)
        record("prefix_n_short", float(np.sum(d_new[:n_take] <= threshold)), prefix_index)
        true_lab, pred_lab = rt._label_stream(d_new, threshold, err=None, window_id=wid, err_seed=err_seed)
        arrivals = rt._scaled_arrivals(win, win.raw_lambda / float(lam))
    elif module == "B":
        pi, percentile = axis("ps")
        qi, quota = axis("ks")
        lam = float(np.asarray(frozen["lambda"]).item())
        threshold = float(np.quantile(d_new.astype(np.float64), float(percentile)))
        selected_labels, _ = rt._label_stream(d_new, threshold, err=None, window_id=wid, err_seed=err_seed)
        short = int(np.sum(selected_labels == "short"))
        long = int(np.sum(selected_labels == "long"))
        _, pi_s = rt._prefix_short_ratio(d_new, n_take, threshold)
        for key, value in {"b_pi_s": pi_s, "b_thr": threshold, "b_n_short_hat": short,
                           "b_n_long_hat": long, "b_n_pred_short": short}.items():
            record(key, value, (pi,))
        record("b_chi_pred", short / (float(quota) * long) if long else float("nan"), (pi, qi))
        realized = p_new.astype(np.float64) + d_new.astype(np.float64)
        record("transform_token_ratio", float(p_new.mean()) / float(d_new.mean()))
        record("transform_total_mean", float(realized.mean()))
        record("transform_max_request_total_error", float(np.max(np.abs(realized - win.total_base))))
        if policy == "FCFS":
            # Reference FCFS is run with baseline p=0.85 labels, then regrouped for
            # each p. Changing its labels to the selected p would alter class metrics.
            true_lab, pred_lab = rt._label_stream(d_new, win.label_threshold_a1, err=None,
                                                 window_id=wid, err_seed=err_seed)
            cell_index = (ki,)
            extra["fcfs_group"] = (pi, threshold)
        else:
            true_lab, pred_lab = selected_labels, selected_labels
            cell_index = (ki, pi, qi) if policy == "QBA" else (ki, pi)
        arrivals = rt._scaled_arrivals(win, win.raw_lambda / lam)
        local = rt._local_cfg(cfg, lam, n_take, wid)
        if policy == "QBA":
            local["quota_k"] = int(quota)
    elif module == "C":
        ei, err_name = axis("err_names")
        named_errors = dict(rt._ERR_CONFIGS)
        if err_name not in named_errors:
            raise ValueError(f"Unknown frozen error configuration: {err_name}")
        lam = float(np.asarray(frozen["lambda"]).item())
        threshold = float(np.quantile(d_new.astype(np.float64), float(np.asarray(frozen["p"]).item())))
        true_lab, pred_lab = rt._label_stream(d_new, threshold, err=named_errors[err_name],
                                             window_id=wid, err_seed=err_seed)
        arrivals = rt._scaled_arrivals(win, win.raw_lambda / lam)
        local = rt._local_cfg(cfg, lam, n_take, wid)
        local["quota_k"] = int(np.asarray(frozen["k"]).item())
        cell_index = (ki, ei)
    else:
        shared_scale = float(np.asarray(frozen["shared_time_scale"]).item())
        if not np.isfinite(shared_scale) or shared_scale <= 0:
            raise ValueError("Invalid frozen global time scale")
        lam = win.raw_lambda / shared_scale
        record("e_lambda_eff", lam)
        threshold = float(np.quantile(d_new.astype(np.float64), float(cfg["label_threshold_percentail"])))
        true_lab, pred_lab = rt._label_stream(d_new, threshold, err=None, window_id=wid, err_seed=err_seed)
        arrivals = win.arrivals * shared_scale
        cell_index = (ki,)

    if local is None:
        local = rt._local_cfg(cfg, float(lam), n_take, wid)
    generator = rt._make_request_generator(arrivals[:n_take], p_new[:n_take], d_new[:n_take],
                                           win.ids[:n_take], true_lab[:n_take], pred_lab[:n_take])
    entry = rt._run_cell(local, generator, [policy], w, int(capacity))[policy]
    for _group, keys in rt._POLICY_SUBDICTS:
        for key in keys:
            record(f"{prefix}_{key}", entry["rec"][key], cell_index)
    for mode in rt._WINDOW_MODES:
        vectors, edges = entry["window"][mode]
        for key in rt._WINDOW_KEYS:
            record(f"{prefix}_{mode}_{key}", vectors[key], cell_index)
        record(f"{prefix}_{mode}_edges", edges, cell_index)
    for group, mask in [("ans", win.fixed_ans_mask), ("tot", win.fixed_tot_mask)]:
        values = rt._mask_wait_stats(entry["finished"], mask)
        for stat, value in zip(("n", "wait_mean", "wait_p99"), values):
            record(f"{prefix}_fixed_fx_{group}_long_{stat}", value, cell_index)
    if module == "C":
        record(f"quad_{prefix}", rt._quad_stats(entry["finished"], p_new, d_new), cell_index)
    if "fcfs_group" in extra:
        pi, threshold = extra["fcfs_group"]
        values = rt._true_long_stats(entry["finished"], d_new.astype(np.float64), threshold)
        for stat, value in zip(("n", "wait_mean", "wait_p99"), values):
            record(f"fcfs_tl_group_{stat}", value, (ki, pi))
    return actual, expected
