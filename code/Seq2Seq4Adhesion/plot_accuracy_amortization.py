"""Accuracy-conditioned cost estimates for Appendix G.2 (no model execution).

Measured quantities: Figure 5(d) test errors, each run's stopped epoch and split
sizes, and the saved calibration fit wall time. Estimated quantities: fitting
time transferred using effective batch counts, expected subset database cost,
and illustrative serial-time break-even counts. PCHIP is used only to guide the
eye between observed accuracy points, not for selection or extrapolation.

Regenerate with: python code/Seq2Seq4Adhesion/plot_accuracy_amortization.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import PchipInterpolator

from figure_bundle import (
    add_panel_label, apply_style, figure_size, require_clean_versioned,
    save_figure_bundle,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
OUT = ROOT / "figures/generated"
METRICS = ROOT / "results/metrics"
FRACTIONS = ROOT / "results/fractions/m1_concat"
SCENARIO = METRICS / "m1_accuracy_cost_scenario.json"
CAL_CAMPAIGN = ROOT / "results/revision/R1/campaign.json"
CAL_SPLIT = ROOT / "results/revision/R1/data/split_manifest.json"
PAPER_AUDIT = ROOT / "results/revision/R1/legacy_audit.json"
TRAIN_SCRIPT = ROOT / "code/Seq2Seq4Adhesion/train_m1_concat_data_fractions.py"
PAPER_HISTORY = ROOT / "results/training/training_history_model0_concat.json"
PRESET = "0.5x0.5"
COLORS = ["#1f77b4", "#d55e00", "#009e73", "#9467bd"]
MARKERS = ["^", "s", "D", "o"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scientific(value, digits=2):
    exponent = int(np.floor(np.log10(value)))
    coefficient = value / 10**exponent
    return rf"{coefficient:.{digits}f}\times10^{{{exponent}}}"


def target_math(value):
    exponent = int(np.floor(np.log10(value)))
    coefficient = value / 10**exponent
    if np.isclose(coefficient, 1):
        return rf"10^{{{exponent}}}"
    return rf"{coefficient:g}\times10^{{{exponent}}}"


def build_estimates():
    scenario = read_json(SCENARIO)
    summary_path = METRICS / "m1_concat_data_fraction_test_error.json"
    folds_path = METRICS / "m1_concat_data_fraction_fold_runs.json"
    split_path = FRACTIONS / "split_manifest.json"
    summary = pd.read_json(summary_path).sort_values("fraction_pct")
    folds = pd.read_json(folds_path)
    split = read_json(split_path)
    reference = scenario["calibration_record"]
    campaign = read_json(CAL_CAMPAIGN)
    calibration_split = read_json(CAL_SPLIT)["sets"][reference["split"]]
    audit = read_json(PAPER_AUDIT)
    batch = int(campaign["settings"]["batch"])
    # Read the literal from the actual fraction trainer without importing TF.
    assignments = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse(TRAIN_SCRIPT.read_text(encoding="utf-8")).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
    }
    assert assignments["BATCH_SIZE"] == batch
    assert reference["n"] == 120 and reference["name"] == "M1-concat"
    assert reference["epochs"] > 0 and reference["fit_seconds"] > 0
    assert split["n_train"] + split["n_validation"] + split["n_test"] == split["n_total"]
    assert len(calibration_split["train"]) == split["n_train"]
    assert len(calibration_split["val"]) == split["n_validation"]
    assert not summary.fraction_pct.duplicated().any()
    assert not folds.duplicated(["fraction_pct", "fold_id"]).any()
    assert len(summary) == 8 and len(folds) == 35
    assert set(folds.fraction_pct) == set(summary.fraction_pct) - {100.0}
    assert (folds.n_validation_samples == split["n_validation"]).all()
    assert (folds.n_test_samples == split["n_test"]).all()
    assert (folds.split_seed == split["split_seed"]).all()
    assert (folds.validation_indices_sha256 == split["validation_indices_sha256"]).all()
    assert (folds.test_indices_sha256 == split["test_indices_sha256"]).all()
    assert (folds.stopped_epoch >= folds.best_epoch).all()
    assert np.isfinite(folds[["stopped_epoch", "n_train_samples", "test_mse_symlog"]]).all().all()
    assert (folds.test_mse_symlog > 0).all()
    results = [summary_path, folds_path, split_path, CAL_CAMPAIGN, CAL_SPLIT,
               PAPER_AUDIT, PAPER_HISTORY, TRAIN_SCRIPT]
    sources = {"paper_m1_concat": PAPER_AUDIT}
    fit_runs = []
    rho = float(scenario["validation_batch_relative_cost"])
    validation_batches = math.ceil(split["n_validation"] / batch)
    ref_work = math.ceil(len(calibration_split["train"]) / batch) + rho * validation_batches
    batch_seconds = reference["fit_seconds"] / (reference["epochs"] * ref_work)
    bem_seconds = scenario["reported_database_cpu_hours"] * 3600 / scenario["reported_database_simulations"]
    dl_seconds = scenario["online_inference_seconds_for_plot"]
    assert bem_seconds > dl_seconds >= 0
    rows = []
    for _, error_row in summary.iterrows():
        fraction = float(error_row.fraction_pct)
        if fraction == 100:
            assert error_row["source"] == "paper_m1_concat"
            history = read_json(PAPER_HISTORY)
            epochs = len(history["val_loss"])
            original = next(v for v in audit["histories"] if v["file"].replace("\\", "/") == PAPER_HISTORY.relative_to(ROOT).as_posix())
            assert epochs == original["epochs"] and sha256(PAPER_HISTORY) == original["sha256"]
            runs = [{"run_id": "paper_m1_concat", "stopped_epoch": epochs,
                     "n_train_samples": split["n_train"], "fold_id": 0}]
            n_database = scenario["reported_database_simulations"]
        else:
            group = folds[folds.fraction_pct == fraction].sort_values("fold_id")
            assert len(group) == int(error_row.n_folds) == 5
            assert set(group.fold_id) == set(range(1, 6))
            assert group.n_train_samples.nunique() == 1
            assert np.isclose(group.test_mse_symlog.mean(), error_row.test_mse_symlog_mean, rtol=1e-10)
            assert np.isclose(group.test_mse_symlog.std(ddof=1), error_row.test_mse_symlog_std, rtol=1e-10)
            runs = []
            slug = f"fraction_{fraction:g}".replace(".", "p")
            for _, record in group.iterrows():
                run_id = f"m1_concat/fold_{int(record.fold_id)}/{slug}"
                # This clean, tracked consolidated run manifest retains the
                # identity, seeds, split hashes, counts and stopped epoch for
                # every fold. Individual fold folders are Git-ignored and
                # are not required to reproduce this derived cost analysis.
                runs.append(dict(run_id=run_id, **record.to_dict()))
                sources[run_id] = folds_path
            n_database = int(group.n_train_samples.iloc[0]) + split["n_validation"] + split["n_test"]
        estimates = []
        for run in runs:
            train_batches = math.ceil(run["n_train_samples"] / batch)
            fit_seconds = batch_seconds * run["stopped_epoch"] * (train_batches + rho * validation_batches)
            estimates.append(fit_seconds)
            fit_runs.append(dict(run_id=run["run_id"], fraction_pct=fraction,
                fold_id=run["fold_id"], n_train=run["n_train_samples"],
                stopped_epoch=run["stopped_epoch"], batch_size=batch,
                train_batches_per_epoch=train_batches,
                validation_batches_per_epoch=validation_batches,
                estimated_fit_seconds=fit_seconds))
        fit_mean = float(np.mean(estimates))
        fit_std = float(np.std(estimates, ddof=1)) if len(estimates) > 1 else 0.0
        data_seconds = n_database * bem_seconds
        other = scenario["additional_search_seconds_for_plot"]
        offline = data_seconds + fit_mean + other
        rows.append(dict(fraction_pct=fraction, n_train=runs[0]["n_train_samples"],
            n_runs=len(runs), stopped_epochs_mean=float(np.mean([v["stopped_epoch"] for v in runs])),
            estimated_fit_hours_mean=fit_mean/3600, estimated_fit_hours_std=fit_std/3600,
            n_database=n_database, estimated_data_hours=data_seconds/3600,
            estimated_offline_hours=offline/3600,
            test_mse_mean=float(error_row.test_mse_symlog_mean),
            test_mse_std=float(error_row.test_mse_symlog_std),
            break_even_queries=math.ceil(offline/(bem_seconds-dl_seconds))))
    # Only the user-authorized scenario snapshot is a new input. Every measured
    # Figure 5(d) input and run manifest must still be clean and versioned.
    require_clean_versioned(results, ROOT)
    results.append(SCENARIO)
    sources[reference["run_id"] + "/timing_calibration_snapshot"] = SCENARIO
    table = pd.DataFrame(rows)
    assert np.isfinite(table.select_dtypes(include=np.number)).all().all()
    assert (table.estimated_offline_hours > table.estimated_fit_hours_mean).all()
    run_table = pd.DataFrame(fit_runs)
    scenario.update(batch_size=batch, validation_batches=validation_batches,
        n_validation=split["n_validation"], n_test=split["n_test"],
        n_train_reference=split["n_train"], effective_batch_seconds=batch_seconds,
        bem_seconds_per_query=bem_seconds)
    return table, run_table, scenario, list(dict.fromkeys(results)), sources


def choose(table, epsilon, cost="estimated_offline_hours"):
    eligible = table[table.test_mse_mean <= epsilon]
    if eligible.empty:
        return None
    return eligible.loc[eligible[cost].idxmin()]


def write_table(table):
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
        r"\shortstack{Training\\fraction (\%)} & $n_f$ & \shortstack{Stopped\\epochs} & \shortstack{Estimated\\fit time (h)} & \shortstack{Test MSE\\(sym-log force)} & $n_{\mathrm{BE}}$ \\",
        r"\midrule"]
    for _, row in table.iterrows():
        fit = f"{row.estimated_fit_hours_mean:.2f}"
        mse = scientific(row.test_mse_mean)
        if row.n_runs > 1:
            fit += rf"\pm{row.estimated_fit_hours_std:.2f}"
            exponent = int(np.floor(np.log10(row.test_mse_mean)))
            mse = rf"({row.test_mse_mean/10**exponent:.2f}\pm{row.test_mse_std/10**exponent:.2f})\times10^{{{exponent}}}"
        lines.append(f"{row.fraction_pct:g} & {int(row.n_train):,}".replace(",", r"{,}")
            + rf" & {row.stopped_epochs_mean:.1f} & ${fit}$ & ${mse}$ & "
            + f"{int(row.break_even_queries):,}".replace(",", r"{,}") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "accuracy_amortization.table.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    table, runs, scenario, inputs, sources = build_estimates()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(METRICS / "m1_accuracy_cost_estimates.tsv", sep="\t", index=False)
    runs.to_csv(METRICS / "m1_accuracy_cost_run_estimates.tsv", sep="\t", index=False)
    write_table(table)
    selected = [choose(table, e) for e in scenario["accuracy_targets"]]
    assert all(row is not None for row in selected)
    thresholds = table.sort_values("break_even_queries")
    query_values = thresholds.break_even_queries.to_numpy(dtype=float)
    mse_values = thresholds.test_mse_mean.to_numpy(dtype=float)
    assert len(query_values) == 8 and np.all(np.diff(query_values) > 0)
    spline = PchipInterpolator(query_values, mse_values, extrapolate=False)
    fit_queries = np.linspace(query_values.min(), query_values.max(), 250)
    fit_mse = spline(fit_queries)
    displayed_mse_min = float(min(np.min(mse_values), np.min(fit_mse)))
    displayed_mse_max = float(max(np.max(mse_values), np.max(fit_mse)))
    edge_margin = 0.015
    query_plot_values = query_values / 1000
    fit_plot_queries = fit_queries / 1000
    query_span = float(query_plot_values.max() - query_plot_values.min())
    axis_query_min = float(query_plot_values.min() - edge_margin * query_span)
    axis_query_max = float(scenario["query_plot_max"] / 1000)
    mse_edge_factor = (displayed_mse_max / displayed_mse_min) ** edge_margin
    axis_mse_min = float(displayed_mse_min / mse_edge_factor)
    axis_mse_max = float(displayed_mse_max * mse_edge_factor)
    bem_label_x = float(axis_query_min + 0.13 * (axis_query_max - axis_query_min))
    bem_label_y = float(np.sqrt(axis_mse_min * spline(bem_label_x * 1000)))
    bem_dl_label_x = float(query_plot_values.max() + 0.48 * (axis_query_max - query_plot_values.max()))
    bem_dl_label_y = float(np.sqrt(axis_mse_min * axis_mse_max))
    assert query_plot_values.min() < bem_label_x < query_plot_values.max()
    assert bem_label_y < float(spline(bem_label_x * 1000))
    assert query_plot_values.max() < bem_dl_label_x < axis_query_max
    values = {"scenario": scenario, "fraction_estimates": table.to_dict("records"),
        "accuracy_targets": [dict(target=e, selected_fraction_pct=float(row.fraction_pct),
             observed_mse=float(row.test_mse_mean), break_even_queries=int(row.break_even_queries))
             for e, row in zip(scenario["accuracy_targets"], selected)],
        "mse_definition": "Test MSE on symmetric-log force after reversing standardization; exactly Figure 5(d).",
        "uncertainty": "Panel (b) shows mean test MSE only, without error bars: five-run means for reduced fractions and one full-data run. The table reports sample SD across reduced-data runs. Fit-time SD reflects stopped-epoch variability, not calibration uncertainty.",
        "selection_rule": "Minimum estimated offline cost among observed configurations with mean test MSE <= target; retrospective planning illustration, not a generalization guarantee.",
        "panel_a": {"query_min": 0, "query_max": scenario["query_plot_max"],
                    "cost_curves": "BEM q*t_BEM; surrogate offline + q*t_DL, with t_DL=0 in this approximation.",
                    "surrogate_start": "each surrogate curve begins at its first integer query count meeting cost parity; no point markers"},
        "panel_b": {"x_variable": "estimated break-even subsequent queries (thousands)",
                    "y_variable": "observed mean test MSE (allowed-error threshold)",
                    "x_scale": "linear", "y_scale": "logarithmic",
                    "x_unit": "thousands of queries, matching panel (a)",
                    "data_x_min": float(query_plot_values.min()), "data_x_max": float(query_plot_values.max()),
                    "data_y_min": displayed_mse_min, "data_y_max": displayed_mse_max,
                    "x_min": axis_query_min, "x_max": axis_query_max,
                    "y_min": axis_mse_min, "y_max": axis_mse_max,
                    "axis_limits": "x maximum matches panel (a) at 20,000 subsequent queries; logarithmic y bounds closely span the eight mean test MSE values",
                    "trend": "shape-preserving piecewise cubic Hermite interpolator (PCHIP) through the eight observed mean test MSE points, evaluated only between observed query-count limits",
                    "background": "solid light rose to the left of the spline; solid light blue to the right; spline is the shared boundary",
                    "y_axis_label": "Allowed test MSE",
                    "region_labels": [
                        {"text": "BEM", "region": "light rose pre-break-even side", "x_thousands": bem_label_x, "y_mean_test_mse": bem_label_y},
                        {"text": "BEM+DL", "region": "light blue post-break-even side", "x_thousands": bem_dl_label_x, "y_mean_test_mse": bem_dl_label_y}],
                    "uncertainty": "none displayed; each plotted point is the mean test MSE"}}
    common = dict(preset=PRESET, plot_script=SCRIPT, result_files=inputs,
        run_sources=sources, caption_values=values, command=[sys.executable, str(SCRIPT)],
        repo_root=ROOT, local_input_authorization=scenario["authorization"])
    apply_style(PRESET)
    fig, ax = plt.subplots(figsize=figure_size(PRESET))
    q = np.linspace(0, scenario["query_plot_max"], 401)
    ax.plot(q/1000, q*scenario["bem_seconds_per_query"]/3600, color="#222222",
            linewidth=1.5, label="BEM alone")
    color_map = {}
    for target, row, color, marker in zip(scenario["accuracy_targets"], selected, COLORS, MARKERS):
        color_map[float(row.fraction_pct)] = (color, marker)
        crossing = row.break_even_queries
        q_surrogate = np.linspace(crossing, scenario["query_plot_max"], 401)
        cost = row.estimated_offline_hours + q_surrogate*scenario["online_inference_seconds_for_plot"]/3600
        ax.plot(q_surrogate/1000, cost, color=color, linewidth=1.5,
                label=rf"$\mathrm{{MSE}}={scientific(row.test_mse_mean, digits=1)}$ ({row.fraction_pct:.3g}%)")
    ax.set(xlabel=r"Subsequent queries, $n_q$ ($\times10^3$)",
           ylabel="Estimated elapsed cost (h)", xlim=(0, scenario["query_plot_max"]/1000),
           ylim=(0, 1.12*q[-1]*scenario["bem_seconds_per_query"]/3600))
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.grid(True, linewidth=0.4, alpha=0.18)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6,
              borderaxespad=0.5, labelspacing=0.35, fontsize=8)
    add_panel_label(ax, "(a)")
    caption_a = (r"Illustrative amortized costs for fixed accuracy requirements. "
        r"The black line is direct BEM prediction; coloured lines are the estimated cost of generating the required database and fitting one M1-concat model. "
        r"Legend values give the observed mean held-out test MSE, with the training fraction in parentheses; each coloured curve starts at cost parity, with no point markers. "
        rf"The BEM rate is ${scenario['bem_seconds_per_query']:.2f}\,\mathrm{{s}}$ per query, derived from {scenario['reported_database_cpu_hours']:g} CPU-hours for {scenario['reported_database_simulations']:,} simulations. "
        r"The full-data test MSE is consistent with the aggregate scale of the quartile means in Table~\ref{tab:quartile_metrics}; Figure~\ref{fig:physics_informed_vs_data_driven_AD}(b) shows validation MSE on a separate split. Validation and test data are charged in every setting. The flat surrogate curves neglect inference time and additional model-search costs; these are an illustrative serial BEM / workstation fitting scenario, not measured end-to-end costs.")
    save_figure_bundle(fig, OUT / "figure_G2_cost_queries.png", caption_text=caption_a, **common)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=figure_size(PRESET))
    thresholds = table.sort_values("break_even_queries")
    x_min, x_max = values["panel_b"]["x_min"], values["panel_b"]["x_max"]
    y_min, y_max = values["panel_b"]["y_min"], values["panel_b"]["y_max"]
    rose, blue = "#fff7f8", "#edf5ff"
    ax.axvspan(x_min, query_plot_values.min(), color=rose, zorder=0)
    ax.axvspan(query_plot_values.max(), x_max, color=blue, zorder=0)
    ax.fill_between(fit_plot_queries, y_min, fit_mse, color=rose, zorder=0)
    ax.fill_between(fit_plot_queries, fit_mse, y_max, color=blue, zorder=0)
    ax.plot(fit_plot_queries, fit_mse, color="#343434", linewidth=1.35, zorder=2)
    for _, row in thresholds.iterrows():
        color, _ = color_map.get(float(row.fraction_pct), ("#555555", "o"))
        ax.scatter(row.break_even_queries/1000, row.test_mse_mean, color=color,
                   marker="o", s=27, edgecolors="black", linewidths=0.35, zorder=3)
    ax.set_yscale("log")
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max),
           xlabel=r"Subsequent queries, $n_q$ ($\times10^3$)",
           ylabel=r"Allowed test MSE")
    ax.text(bem_label_x, bem_label_y, "BEM", color="#8b5960", fontsize=9,
            fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(bem_dl_label_x, bem_dl_label_y, "BEM+DL", color="#4f6f97", fontsize=9,
            fontweight="bold", ha="center", va="center", zorder=4)
    ax.grid(True, linewidth=0.4, alpha=0.18)
    add_panel_label(ax, "(b)")
    caption_b = (r"The eight points pair the estimated break-even query count, shown in thousands to match panel~(a), for each observed Figure~\ref{fig:tier1d_pareto}(d) training fraction with its mean test MSE; the logarithmic vertical axis treats each observed mean as an allowed-error threshold. "
        r"The dark curve is a shape-preserving piecewise cubic Hermite (PCHIP) interpolant through the observed points, shown only between their query counts as a visual guide; it is not used for break-even selection or extrapolation. It forms the shared boundary between the light rose area to its left and the light blue area to its right; the blue region continues to the panel maximum. The rose region is labelled BEM for direct BEM before the estimated break-even count, and the blue region BEM+DL for the post-break-even region under the stated cost assumptions. "
        r"The points show five-run means for reduced fractions and the single full-data result; no standard-deviation bars are displayed. "
        r"MSE is evaluated on sym-log force after reversing standardization. The timing and omitted-cost assumptions are identical to panel~(a); the query count is an illustrative break-even estimate, not a guarantee for future data.")
    save_figure_bundle(fig, OUT / "figure_G2_accuracy_break_even.png", caption_text=caption_b, **common)
    plt.close(fig)
    with Image.open(OUT / "figure_G2_cost_queries.png") as left, Image.open(OUT / "figure_G2_accuracy_break_even.png") as right:
        preview = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), "white")
        preview.paste(left, (0, 0))
        preview.paste(right, (left.width, 0))
        preview.save(OUT / "figure_G2_amortization.preview.png", dpi=(300, 300))

    pair_caption = (r"Illustrative amortized costs and break-even counts for M1-concat. "
        r"\textbf{(a)} Estimated costs for direct BEM and the surrogate versus subsequent queries; legend entries give the observed mean held-out test MSE, with the training fraction in parentheses. Each surrogate curve begins at cost parity. "
        r"\textbf{(b)} Estimated break-even query count, $n_q$ in thousands, against observed mean test MSE, treated as an allowed-error threshold, for the eight Figure~\ref{fig:tier1d_pareto}(d) settings. The dark curve is a shape-preserving PCHIP interpolant through the observed means and forms the boundary between the solid light rose area to its left and the solid light blue area to its right; it is visual guidance only. All markers are circles, and colours identify the selected configurations from panel~(a), with the remaining points in grey. No standard-deviation bars are shown. The rose BEM region is before break-even; the blue BEM+DL region is after break-even under the stated cost assumptions. The MSE axis is logarithmic; MSE is measured on sym-log force after reversing standardization. "
        r"Both panels use the same illustrative scenario: serial BEM execution, negligible inference time, and $C_{\mathrm{other}}=0$. Panel~(b)'s x-axis maximum matches panel~(a)'s 20,000 subsequent queries. The offline surrogate costs are estimates, the spline is not used for selection or extrapolation, and the break-even counts are not guarantees for future data.")
    (OUT / "figure_G2_amortization.caption.tex").write_text(pair_caption+"\n",encoding="utf-8")
    (OUT / "figure_G2_amortization.caption-values.json").write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    example = [choose(table, e) for e in [0.01, 0.002, 0.0006]]
    interpretation = (r"For example, an allowed mean test MSE of $10^{-2}$ selects the "
        rf"${example[0].fraction_pct:g}\%$ setting and gives $n_{{\mathrm{{BE}}}}\approx {example[0].break_even_queries/1000:.2f}\times10^3$ queries; "
        rf"requiring $2\times10^{{-3}}$ selects ${example[1].fraction_pct:g}\%$ and gives ${example[1].break_even_queries/1000:.2f}\times10^3$, "
        rf"while $6\times10^{{-4}}$ requires the full-data setting and gives ${example[2].break_even_queries/1000:.2f}\times10^3$. "
        r"These are estimates for one preselected architecture with $C_{\mathrm{other}}=0$, not a reconstruction of the total research campaign. "
        r"Panel~(b) connects the observed break-even query counts and mean test MSE values with a shape-preserving spline; the curve is visual guidance and is not used to infer unobserved accuracy levels.")
    (OUT / "accuracy_amortization.examples.tex").write_text(interpretation+"\n",encoding="utf-8")
    output_files = [OUT / "accuracy_amortization.table.tex", OUT / "accuracy_amortization.examples.tex",
                   OUT / "figure_G2_amortization.caption.tex", OUT / "figure_G2_amortization.caption-values.json",
                   METRICS / "m1_accuracy_cost_estimates.tsv", METRICS / "m1_accuracy_cost_run_estimates.tsv",
                   OUT / "figure_G2_amortization.preview.png"]
    aggregate = {"plot_script": {"path":SCRIPT.relative_to(ROOT).as_posix(),"sha256":sha256(SCRIPT)},
        "panel_provenance": ["figure_G2_cost_queries.provenance.json", "figure_G2_accuracy_break_even.provenance.json"],
        "outputs": [{"path":p.relative_to(ROOT).as_posix(),"sha256":sha256(p)} for p in output_files]}
    (OUT / "figure_G2_amortization.provenance.json").write_text(json.dumps(aggregate,indent=2)+"\n",encoding="utf-8")
    print(table[["fraction_pct","stopped_epochs_mean","estimated_fit_hours_mean","test_mse_mean","break_even_queries"]].to_string(index=False))


if __name__ == "__main__":
    main()
