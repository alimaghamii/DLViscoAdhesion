"""Assemble H.12: relabel the existing resolution panel and colour Figure 7(c)
errors by unloading-speed quartile. No training or modification of Figure 7.

Reproduce the evaluation with:
  v/Scripts/python.exe code/Seq2Seq4Adhesion/plot_error_distribution_and_quartiles.py --audit-only --export-sample-metrics results/metrics/figure_H12_reference_metrics.tsv
Then run this script from the repository root.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from figure_bundle import apply_style, add_panel_label, figure_size, save_figure_bundle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures/generated"
METRICS = ROOT / "results/metrics/figure_H12_reference_metrics.tsv"
MANIFEST = METRICS.with_suffix(".evaluation.json")
PRESET = "0.5x0.5"
AUTHORIZATION = "User explicitly approved regeneration from the existing local Figure 7 CSVs and saved reference model, with hashes and quartile assignments recorded."
CAPTION_A = (
    r"Panel~(a): For representative BEM sample~(8), the black curve shows the "
    r"force--indentation trajectory and the coloured markers show predictions "
    r"from the same M1-concat weights, trained at $N=120$, evaluated at "
    r"$N=100$, $N=120$, and $N=140$ FMS points without retraining. Agreement "
    r"is closest at the training resolution; the nearby resolutions follow the "
    r"overall trend with visible deviations, showing resolution-dependent accuracy."
)


def record(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def relabel_existing_panel():
    """Preserve the original SVG scientific marks; append only a panel letter.

    The PNG is the original raster with the same label overlaid by Matplotlib.
    No values are extracted from either asset.
    """
    source = OUT / "figure_B8.svg"
    source_png = source.with_suffix(".png")
    destination = OUT / "figure_H12a.svg"
    fig = plt.figure(figsize=figure_size(PRESET), dpi=300)
    fig.text(0.926, 0.862, "(a)", ha="right", va="top", fontsize=13)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", transparent=True, metadata={"Date": None})
    original = ET.fromstring(source.read_text(encoding="utf-8"))
    overlay = ET.fromstring(buffer.getvalue())
    if original.attrib["viewBox"] != overlay.attrib["viewBox"]:
        raise ValueError("Panel-letter canvas does not match the original SVG")
    ids = {el.attrib["id"]: "h12a_" + el.attrib["id"] for el in overlay.iter() if "id" in el.attrib}
    for element in overlay.iter():
        for key, value in list(element.attrib.items()):
            if key == "id":
                element.set(key, ids[value])
            else:
                for old, new in ids.items():
                    value = value.replace("#" + old + ")", "#" + new + ")")
                    if value == "#" + old:
                        value = "#" + new
                element.set(key, value)
    # Merge the label's definitions and drawing group directly into the
    # original SVG root. A nested <svg> can be dropped by the LaTeX SVG
    # conversion path, so keep this standalone panel as one SVG document.
    for element in list(overlay):
        if element.tag.rsplit("}", 1)[-1] != "metadata":
            original.append(element)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    ET.ElementTree(original).write(destination, encoding="utf-8", xml_declaration=True)
    raster = np.asarray(Image.open(source_png).convert("RGBA"))
    fig.figimage(raster, origin="upper", zorder=0)
    fig.savefig(destination.with_suffix(".png"), dpi=300)
    plt.close(fig)
    destination.with_suffix(".caption.tex").write_text(CAPTION_A + "\n", encoding="utf-8")
    write_json(destination.with_suffix(".caption-values.json"), {
        "panel": "a",
        "representative_bem_sample": 8,
        "reference_curve": "BEM force--indentation trajectory",
        "trained_fms_resolution": 120,
        "evaluated_fms_resolutions": [100, 120, 140],
        "retraining_between_evaluations": False,
        "qualitative_comparison": "Agreement is closest at N=120; N=100 and N=140 follow the overall trend with visible deviations, as discussed in the manuscript text.",
        "source": record(source),
        "operation": "Original scientific content preserved; panel label and panel-specific caption added",
    })
    write_json(destination.with_suffix(".provenance.json"), {
        "operation": "Existing standalone vector panel relabelled by merging the panel-letter group into its SVG root; no data values recovered from images",
        "sources": [record(source), record(source_png)],
        "plot_script": record(Path(__file__)),
        "preset": PRESET, "size_inches": list(figure_size(PRESET)), "dpi": 300,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "command": [sys.executable, str(Path(__file__).relative_to(ROOT))],
        "outputs": [record(destination), record(destination.with_suffix(".png"))],
    })


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for expected in [manifest["output"], manifest["script"], *manifest["inputs"]]:
        if record(ROOT / expected["path"])["sha256"] != expected["sha256"]:
            raise ValueError("Source changed since evaluation: " + expected["path"])
    frame = pd.read_csv(METRICS, sep="\t")
    required = ["filtered_sample_index", "csv_row_zero_based", "unloading_speed_dimensionless",
                "pull_off_error_percent", "hysteresis_error_percent", "force_mse_symlog"]
    if list(frame.columns) != required or len(frame) != manifest["population"]:
        raise ValueError("Unexpected schema or population")
    if not np.isfinite(frame.to_numpy()).all() or frame.csv_row_zero_based.duplicated().any():
        raise ValueError("Nonfinite values or duplicate samples")
    if not (frame[required[2:]] > 0).all().all():
        raise ValueError("Logarithmic plotting requires strictly positive errors and rates; no samples may be silently dropped")
    if len(frame) % 4:
        raise ValueError("Population cannot be divided into four equal groups")
    # Remove endpoint-roundoff noise before ranking nominally equal protocol rates.
    # Preserve the unrounded physical rates in the exported assignments.
    frame["unloading_speed_rank_value"] = frame.unloading_speed_dimensionless.map(lambda value: float(f"{value:.8g}"))
    order = frame.sort_values(["unloading_speed_rank_value", "csv_row_zero_based"], kind="stable").index
    frame.loc[order, "unloading_quartile"] = np.repeat(np.arange(1, 5), len(frame) // 4)
    frame["unloading_quartile"] = frame.unloading_quartile.astype(int)
    assignment_file = OUT / "figure_H12b.quartiles.tsv"
    frame.to_csv(assignment_file, sep="\t", index=False, float_format="%.17g")
    groups = {}
    for quartile, group in frame.groupby("unloading_quartile"):
        groups[f"Q{quartile}"] = {
            "count": len(group),
            "speed_min": float(group.unloading_speed_dimensionless.min()),
            "speed_max": float(group.unloading_speed_dimensionless.max()),
            "median_pull_off_error_percent": float(group.pull_off_error_percent.median()),
            "median_hysteresis_error_percent": float(group.hysteresis_error_percent.median()),
        }
    values = {
        "population": len(frame), "quartiles": groups,
        "rate_definition": manifest["unloading_speed_definition"],
        "rate_units": manifest["units"]["unloading_speed_dimensionless"],
        "quartile_colors": {"Q1_slowest": "blue", "Q2_Q3": "grey", "Q4_fastest": "red"},
        "quartile_policy": "Equal-count ranking by positive unloading-speed magnitude rounded to 8 significant digits to suppress numerical noise; ties ordered by original CSV row",
        "display": "Only trajectories whose pull-off-force and hysteresis errors lie within the exact Figure 7(c) log-log bounds are displayed",
        "original_population_exclusion": manifest["exclusion_reason"],
        "legacy_population": manifest["csv_population_note"],
    }
    apply_style(PRESET)
    fig, ax = plt.subplots(figsize=figure_size(PRESET))
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Match the exact bounds used by the existing Figure 7(c) renderer.
    # Figure 7(c) uses the 0.1% lower bound and the 95th percentile of
    # pull-off-force error, expanded by 5%, for both axes.
    lower = 1.0e-1
    upper = float(np.percentile(frame["pull_off_error_percent"], 95)) * 1.05
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    values["axis_limits_percent"] = [float(lower), float(upper)]
    x_error = frame["pull_off_error_percent"]
    y_error = frame["hysteresis_error_percent"]
    in_range = x_error.between(lower, upper) & y_error.between(lower, upper)
    values["trajectories_displayed"] = int(in_range.sum())
    values["trajectories_omitted_outside_axis_limits"] = int((~in_range).sum())
    values["displayed_by_quartile"] = {
        f"Q{quartile}": int((frame.unloading_quartile.eq(quartile) & in_range).sum())
        for quartile in range(1, 5)
    }
    for quartile, color in [(1, "#1f77b4"), (2, "#aaaaaa"), (3, "#aaaaaa"), (4, "#d62728")]:
        visible = frame.unloading_quartile.eq(quartile) & in_range
        ax.scatter(x_error.loc[visible], y_error.loc[visible],
                   color=color, s=14, alpha=0.60 if quartile in (2, 3) else 0.70,
                   linewidths=0, clip_on=True)
    values["points_plotted"] = sum(len(collection.get_offsets()) for collection in ax.collections)
    assert values["points_plotted"] == values["trajectories_displayed"]
    ax.set_xlabel("Pull-off force error (%)")
    ax.set_ylabel("Hysteresis error (%)")
    add_panel_label(ax, "(b)", PRESET)
    caption_b = (
        r"Panel~(b): Relative pull-off-force error versus relative hysteresis error for "
        r"the evaluated trajectories, using the same error definitions as Figure~\ref{fig:error_distribution}(c). "
        r"Trajectories are ranked by the magnitude of the dimensionless unloading rate and divided into four equal-count quartiles ("
        + str(groups["Q1"]["count"]) + r" trajectories each): Q1, the slowest, is blue; Q4, the fastest, is red; and Q2--Q3 are grey. "
        r"Only points within the shared axis limits are displayed. Both axes are logarithmic and use the same $0.1\%$ lower bound and upper bound as Figure~\ref{fig:error_distribution}(c), namely $1.05$ times the 95th percentile of the pull-off-force error. The original Figure~\ref{fig:error_distribution} exclusion of one trajectory with near-zero BEM loop area is retained."
    )
    bundle = save_figure_bundle(
        fig, OUT / "figure_H12b.png", preset=PRESET, plot_script=Path(__file__),
        result_files=[METRICS, assignment_file, *[ROOT / item["path"] for item in manifest["inputs"]]],
        run_sources={manifest["source_id"]: MANIFEST}, caption_text=caption_b,
        caption_values=values, command=[sys.executable, str(Path(__file__).relative_to(ROOT))],
        repo_root=ROOT, local_input_authorization=AUTHORIZATION,
    )
    plt.close(fig)
    relabel_existing_panel()
    caption = (
        r"FMS-resolution transfer and prediction errors of the M1-concat surrogate. "
        + CAPTION_A + r"\par " + caption_b
    )
    (OUT / "figure_H12.caption.tex").write_text(caption + "\n", encoding="utf-8")
    write_json(OUT / "figure_H12.caption-values.json", {
        "panel_a": json.loads((OUT / "figure_H12a.caption-values.json").read_text(encoding="utf-8")),
        "panel_b": values,
    })
    # Side-by-side review image; LaTeX uses the separate SVG panels.
    panels = [Image.open(OUT / f"figure_H12{letter}.png").convert("RGB") for letter in "ab"]
    preview = Image.new("RGB", (sum(p.width for p in panels) + 24, max(p.height for p in panels)), "white")
    preview.paste(panels[0], (0, 0))
    preview.paste(panels[1], (panels[0].width + 24, 0))
    preview.save(OUT / "figure_H12.png", dpi=(300, 300))
    # A standalone vector assembly accompanies the raster review image.
    namespace = "http://www.w3.org/2000/svg"
    svg_panels = [ET.parse(OUT / f"figure_H12{letter}.svg").getroot() for letter in "ab"]
    width = float(svg_panels[0].attrib["viewBox"].split()[2])
    height = float(svg_panels[0].attrib["viewBox"].split()[3])
    gap = 24 * 72 / 300
    total_width = 2 * width + gap
    assembled = ET.Element(f"{{{namespace}}}svg", {"width": f"{total_width}pt", "height": f"{height}pt", "viewBox": f"0 0 {total_width} {height}"})
    for index, panel in enumerate(svg_panels):
        serialized = ET.tostring(panel, encoding="unicode")
        # Prefix IDs to prevent font, marker and clipping-path collisions.
        import re
        ids = re.findall(r'\bid="([^"]+)"', serialized)
        for identifier in sorted(set(ids), key=len, reverse=True):
            replacement = f"panel{index}_" + identifier
            serialized = serialized.replace(f'id="{identifier}"', f'id="{replacement}"')
            serialized = serialized.replace(f'#{identifier}"', f'#{replacement}"')
            serialized = serialized.replace(f'#{identifier})', f'#{replacement})')
        panel = ET.fromstring(serialized)
        panel.set("x", str(index * (width + gap)))
        panel.set("y", "0")
        assembled.append(panel)
    ET.ElementTree(assembled).write(OUT / "figure_H12.svg", encoding="utf-8", xml_declaration=True)
    write_json(OUT / "figure_H12.provenance.json", {
        "operation": "Assembly of labelled original panel and new unloading-quartile diagnostic",
        "plot_script": record(Path(__file__)),
        "panels": [record(OUT / f"figure_H12{letter}.provenance.json") for letter in "ab"],
        "caption": record(OUT / "figure_H12.caption.tex"),
        "caption_values": record(OUT / "figure_H12.caption-values.json"),
        "size_inches": [total_width / 72, height / 72], "dpi": 300,
        "outputs": [record(OUT / "figure_H12.svg"), record(OUT / "figure_H12.png")],
    })
    print(json.dumps(values, indent=2))
    print("Saved panels (a), (b), combined review image, captions, assignments, and provenance.")


if __name__ == "__main__":
    main()
