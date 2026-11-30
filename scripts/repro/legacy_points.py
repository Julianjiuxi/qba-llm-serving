"""One policy at one frozen coordinate for fig2--fig10 (SIM layer only).

Unlike the legacy whole-seed sweep, each call invokes exactly one simulation.
The caller supplies the frozen effective configuration; request count and seed
are never shortened or regenerated here. Generator adapters used by fig8/10
remain process-local, so callers must use processes rather than threads.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Integral

import numpy as np

from scripts.experiment import (
    _common,
    sweep_epsilonSL,
    sweep_epsilonLS,
    sweep_prompt_scale,
    sweep_pk,
    sweep_composition,
)

CONFIGS = {
    "fig2": "sweep_lambda_base.yaml",
    "fig3": "sweep_quotak_base.yaml",
    "fig4": "sweep_gamma_base.yaml",
    "fig5": "sweep_epsilonSL_base.yaml",
    "fig6": "sweep_epsilonLS_base.yaml",
    "fig7": "sweep_threshold_base.yaml",
    "fig8": "sweep_prompt_scale_base.yaml",
    "fig9": "sweep_pk_base.yaml",
    "fig10": "sweep_composition_base.yaml",
}
POLICIES = {fig: ("FCFS", "PSF", "AA", "QBA") for fig in CONFIGS}
POLICIES["fig9"] = ("QBA",)  # Other policies were never collected for fig9.
PREFIX = {"FCFS": "fcfs", "PSF": "psf", "AA": "psfa", "QBA": "psfaq", "RR": "rr"}
STATS = ("mean", "p95", "p99")
EXTENDED = STATS + ("ts_mean", "ts_p99", "tl_mean", "tl_p99")
ERRORS = ("actual_epsilon_SL", "actual_epsilon_LS")
PROMPT_DIAG = ("prompt_mean", "answer_mean", "token_ratio",
               "prompt_lower_clip_fraction", "prompt_upper_clip_fraction")
COMPOSITION_POLICY = ("oom_prob", "throughput", "batch_util", "promoted_total")
COMPOSITION_WORK = (
    "prompt_mean", "answer_mean", "total_mean", "token_ratio", "base_total_mean",
    "norm_scale", "total_rel_error", "prompt_upper_clip_fraction",
    "answer_upper_clip_fraction", "label_flip_fraction", "pi_s",
)


def case_axes(experiment, policy):
    """Required frozen axis names; reference policies have no swept axis."""
    if experiment not in CONFIGS:
        raise ValueError(f"Unknown legacy experiment: {experiment}")
    if policy not in POLICIES[experiment] and (experiment, policy) != ("fig7", "RR"):
        raise ValueError(f"No frozen policy {policy} in {experiment}")
    if experiment == "fig2":
        return ("sim_lambdas",)
    if experiment == "fig3":
        return ("quota_ks",) if policy == "QBA" else ()
    if experiment == "fig4":
        return ("gammas",) if policy in ("AA", "QBA") else ()
    if experiment == "fig5":
        return ("epsilons_sl",) if policy != "FCFS" else ()
    if experiment == "fig6":
        return ("epsilons_ls",) if policy != "FCFS" else ()
    if experiment == "fig7":
        return ("percentiles",) if policy != "RR" else ()
    return {
        "fig8": ("prompt_scales",),
        "fig9": ("quota_ks", "percentiles"),
        "fig10": ("composition_scales",),
    }[experiment]


def _selection(case, frozen):
    experiment, policy = case["experiment"], case["policy"]
    axes = case_axes(experiment, policy)
    indices = case.get("indices", {})
    if set(indices) != set(axes):
        raise ValueError(f"{experiment}/{policy} requires indices {axes}, got {tuple(indices)}")
    for axis in axes:
        i = indices[axis]
        if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(frozen[axis]):
            raise ValueError(f"Invalid index {axis}={i}")
    seed = case["seed"]
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    if experiment == "fig2":
        # The old artifact has no seeds coordinate; fig2_meta records start=42.
        seeds = np.arange(42, 42 + frozen["sim_mean_FCFS_runs"].shape[0])
    else:
        seeds = np.asarray(frozen["seeds"])
    matches = np.flatnonzero(seeds == seed)
    if len(matches) != 1:
        raise ValueError(f"Seed {seed} is missing or ambiguous in {experiment}")
    return int(matches[0]), tuple(int(indices[axis]) for axis in axes)


def run_case(case, cfg, frozen):
    """Return identically keyed actual/expected scalar or array dictionaries.

    Keys are the original NPZ field names, making assertion errors attributable
    to their artifact. Inputs are read-only, including the supplied config.
    """
    experiment, policy = case["experiment"], case["policy"]
    seed_i, point = _selection(case, frozen)
    seed = int(case["seed"])
    cfg = deepcopy(cfg)
    cfg["steady_state"] = {"enabled": False, "trim_ratio": 0.1}
    prefix = PREFIX[policy]
    overrides = {"seed": seed, "schedule_method": policy}
    actual, expected = {}, {}

    def record(key, value, index=None):
        actual[key] = np.asarray(value)
        expected[key] = np.asarray(frozen[key][(seed_i,) + (point if index is None else index)])

    if experiment == "fig2":
        overrides["lambda_arrival"] = float(frozen["sim_lambdas"][point[0]])
        stats = _common.run_sim_stats(cfg, overrides)
        name = {"AA": "PSFA", "QBA": "PSFAQ"}.get(policy, policy)
        for metric in STATS:
            record(f"sim_{metric}_{name}_runs", stats[metric])
        return actual, expected

    lam = float(frozen["reference_lambda"][0])
    overrides["lambda_arrival"] = lam

    if experiment in ("fig3", "fig4"):
        if experiment == "fig3" and policy == "QBA":
            overrides["quota_k"] = int(frozen["quota_ks"][point[0]])
        if experiment == "fig4" and policy in ("AA", "QBA"):
            overrides["gamma"] = float(frozen["gammas"][point[0]])
            if policy == "QBA":
                overrides["quota_k"] = int(frozen["quota_k"][0])
        stats = _common.run_sim_stats(cfg, overrides)
        key_prefix = prefix if point else f"ref_{prefix}"
        for metric in STATS:
            record(f"{key_prefix}_{metric}_runs", stats[metric])

    elif experiment in ("fig5", "fig6"):
        if point:
            if experiment == "fig5":
                overrides.update(sweep_epsilonSL._compute_noise_overrides(
                    float(frozen["epsilons_sl"][point[0]]), float(frozen["epsilon_ls_fixed"][0])))
            else:
                overrides.update(sweep_epsilonLS._compute_noise_overrides(
                    float(frozen["epsilon_sl_fixed"][0]), float(frozen["epsilons_ls"][point[0]])))
        stats = _common.run_sim_stats(cfg, overrides)
        key_prefix = prefix if point else f"ref_{prefix}"
        for metric in EXTENDED + ERRORS:
            record(f"{key_prefix}_{metric}_runs", stats[metric])

    elif experiment == "fig7":
        if point:
            overrides["label_threshold_percentail"] = float(frozen["percentiles"][point[0]])
        stats = _common.run_sim_stats(cfg, overrides)
        key_prefix = prefix if point else f"ref_{prefix}"
        for metric in EXTENDED + ERRORS:
            record(f"{key_prefix}_{metric}_runs", stats[metric])
        if point:
            total = stats["n_true_short"] + stats["n_true_long"]
            record("pi_s_runs", stats["n_true_short"] / total if total else np.nan)

    elif experiment == "fig8":
        scales = np.asarray([frozen["prompt_scales"][point[0]]])
        rows, diag = sweep_prompt_scale._run_prompt_scale_sweep(cfg, lam, scales, [policy], [seed])
        for metric in EXTENDED + ERRORS:
            record(f"{prefix}_{metric}_runs", rows[policy][f"{metric}_runs"][0, 0])
        for metric in PROMPT_DIAG:
            record(f"{metric}_runs", diag[metric][0, 0])

    elif experiment == "fig9":
        ks = np.asarray([frozen["quota_ks"][point[0]]])
        ps = np.asarray([frozen["percentiles"][point[1]]])
        rows, pi_s = sweep_pk._run_pk_sweep(cfg, lam, ks, ps, [seed])
        for metric in EXTENDED + ERRORS + ("promoted_total", "promotion_fraction"):
            record(f"psfaq_{metric}_runs", rows[metric][0, 0, 0])
        record("pi_s_runs", pi_s[0, 0], index=(point[1],))

    elif experiment == "fig10":
        scales = np.asarray([frozen["composition_scales"][point[0]]])
        rows, resources, diag = sweep_composition._run_composition_sweep(cfg, lam, scales, [policy], [seed])
        for metric in EXTENDED + ERRORS:
            record(f"{prefix}_{metric}_runs", rows[policy][metric][0, 0])
        for metric in COMPOSITION_POLICY:
            record(f"{prefix}_{metric}_runs", resources[policy][metric][0, 0])
        for metric in COMPOSITION_WORK:
            record(f"{metric}_runs", diag[metric][0, 0])

    return actual, expected
