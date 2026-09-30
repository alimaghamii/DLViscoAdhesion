"""DL4Adhesion-compatible figure styling and provenance bundles.

Copy this module into a repository's figure-script directory and import it from
stored plotting scripts. The plotting script remains the owner of data loading,
computations, plot construction, and caption prose.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence


FONT_FAMILY = "Times New Roman"
FALLBACK_SERIF_FONTS = [FONT_FAMILY, "Times", "DejaVu Serif"]
DEFAULT_DPI = 300
TEXT_WIDTH_CM = 17.4
TEXT_WIDTH_IN = TEXT_WIDTH_CM / 2.54

SIZE_PRESETS: dict[str, dict[str, float | int]] = {
    "0.2x0.3": dict(height_fraction=0.2, width_fraction=0.3, font_size=8,
                    tick_font_size=7, label_font_size=8, legend_font_size=7,
                    panel_label_font_size=9, annotation_font_size=7,
                    layout_left_in=0.60, layout_right_in=0.12,
                    layout_bottom_in=0.38, layout_top_in=0.12,
                    label_pad=4, tick_pad=2, dpi=DEFAULT_DPI),
    "0.3x0.3": dict(height_fraction=0.3, width_fraction=0.3, font_size=8,
                    tick_font_size=7, label_font_size=9, legend_font_size=7,
                    panel_label_font_size=10, annotation_font_size=7,
                    layout_left_in=0.66, layout_right_in=0.14,
                    layout_bottom_in=0.46, layout_top_in=0.16,
                    label_pad=5, tick_pad=2, dpi=DEFAULT_DPI),
    "0.3x1.0": dict(height_fraction=0.3, width_fraction=1.0, font_size=10,
                    tick_font_size=9, label_font_size=11, legend_font_size=9,
                    panel_label_font_size=12, annotation_font_size=9,
                    layout_left_in=0.76, layout_right_in=0.18,
                    layout_bottom_in=0.46, layout_top_in=0.16,
                    label_pad=5, tick_pad=2, dpi=DEFAULT_DPI),
    "0.5x0.5": dict(height_fraction=0.5, width_fraction=0.5, font_size=11,
                    tick_font_size=10, label_font_size=12, legend_font_size=8,
                    panel_label_font_size=13, annotation_font_size=10,
                    layout_left_in=0.78, layout_right_in=0.18,
                    layout_bottom_in=0.56, layout_top_in=0.20,
                    label_pad=5, tick_pad=2, dpi=DEFAULT_DPI),
    "0.5x1.0": dict(height_fraction=0.5, width_fraction=1.0, font_size=11,
                    tick_font_size=10, label_font_size=12, legend_font_size=10,
                    panel_label_font_size=13, annotation_font_size=8,
                    layout_left_in=0.78, layout_right_in=0.18,
                    layout_bottom_in=0.56, layout_top_in=0.20,
                    label_pad=5, tick_pad=2, dpi=DEFAULT_DPI),
}


def get_style(preset: str) -> dict[str, float | int]:
    if preset not in SIZE_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose one of {sorted(SIZE_PRESETS)}")
    style = deepcopy(SIZE_PRESETS[preset])
    style["height_in"] = TEXT_WIDTH_IN * float(style["height_fraction"])
    style["width_in"] = TEXT_WIDTH_IN * float(style["width_fraction"])
    return style


def figure_size(preset: str) -> tuple[float, float]:
    style = get_style(preset)
    return float(style["width_in"]), float(style["height_in"])


def apply_style(preset: str = "0.5x0.5") -> dict[str, float | int]:
    import matplotlib.pyplot as plt
    import seaborn as sns

    style = get_style(preset)
    sns.set_theme(context="paper", style="ticks")
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": FALLBACK_SERIF_FONTS,
        "mathtext.fontset": "stix",
        "font.size": style["font_size"],
        "axes.labelsize": style["label_font_size"],
        "xtick.labelsize": style["tick_font_size"],
        "ytick.labelsize": style["tick_font_size"],
        "legend.fontsize": style["legend_font_size"],
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.grid": False,
        "svg.hashsalt": "figure-and-caption",
    })
    return style


def add_panel_label(ax: Any, label: str, preset: str = "0.5x0.5") -> None:
    style = get_style(preset)
    ax.text(0.98, 0.98, label, transform=ax.transAxes, ha="right", va="top",
            fontsize=style["panel_label_font_size"], fontweight="normal")


def _axes_rect(preset: str, square: bool) -> list[float]:
    style = get_style(preset)
    width = float(style["width_in"])
    height = float(style["height_in"])
    axes_width = max(0.1, width - float(style["layout_left_in"]) - float(style["layout_right_in"]))
    axes_height = max(0.1, height - float(style["layout_bottom_in"]) - float(style["layout_top_in"]))
    if square:
        axes_width = axes_height = min(axes_width, axes_height)
    return [float(style["layout_left_in"]) / width,
            float(style["layout_bottom_in"]) / height,
            axes_width / width, axes_height / height]


def apply_fixed_layout(fig: Any, ax: Any, preset: str, square: bool | None = None) -> None:
    style = get_style(preset)
    if square is None:
        square = abs(float(style["width_in"]) - float(style["height_in"])) < 1e-9
    ax.set_position(_axes_rect(preset, square))
    ax.tick_params(axis="both", which="major", pad=float(style["tick_pad"]))
    ax.xaxis.labelpad = float(style["label_pad"])
    ax.yaxis.labelpad = float(style["label_pad"])
    if square:
        ax.set_box_aspect(1)
    for _ in range(4):
        fig.canvas.draw()
        tight = ax.get_tightbbox(fig.canvas.get_renderer())
        canvas = fig.bbox
        pos = ax.get_position()
        pad = 6.0
        left = max(0.0, pad - tight.x0) / canvas.width
        bottom = max(0.0, pad - tight.y0) / canvas.height
        right = max(0.0, tight.x1 - (canvas.width - pad)) / canvas.width
        top = max(0.0, tight.y1 - (canvas.height - pad)) / canvas.height
        if max(left, bottom, right, top) <= 1e-4:
            break
        new_width = max(0.1, pos.width - left - right)
        new_height = max(0.1, pos.height - bottom - top)
        if square:
            new_width = new_height = min(new_width, new_height)
        ax.set_position([pos.x0 + left, pos.y0 + bottom, new_width, new_height])
        if square:
            ax.set_box_aspect(1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo_root: Path, *args: str, check: bool = True) -> str:
    process = subprocess.run(["git", "-C", str(repo_root), *args], check=check,
                             capture_output=True, text=True)
    return process.stdout.strip()


def _repo_relative(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def require_clean_versioned(paths: Sequence[Path], repo_root: Path) -> None:
    failures: list[str] = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_file():
            failures.append(f"missing: {resolved}")
            continue
        try:
            relative = _repo_relative(resolved, repo_root)
        except ValueError:
            failures.append(f"outside repository: {resolved}")
            continue
        tracked = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--error-unmatch", "--", relative],
            capture_output=True, text=True,
        ).returncode == 0
        dirty = bool(_git(repo_root, "status", "--porcelain", "--", relative, check=False))
        if not tracked:
            failures.append(f"not Git-tracked: {relative}")
        elif dirty:
            failures.append(f"not clean at HEAD: {relative}")
    if failures:
        raise RuntimeError("Figure inputs must be clean, versioned artifacts:\n- " + "\n- ".join(failures))


def lint_plot_script(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else "")
            if name in {"set_title", "suptitle", "title"}:
                problems.append(f"line {node.lineno}: plot titles are not allowed ({name})")
            for keyword in node.keywords:
                if (keyword.arg == "bbox_inches" and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value == "tight"):
                    problems.append(f"line {node.lineno}: bbox_inches='tight' changes the fixed canvas")
    if problems:
        raise RuntimeError("Plot-script lint failed:\n- " + "\n- ".join(problems))


def _validate_caption_values(value: Any, path: str = "caption_values") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _validate_caption_values(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_caption_values(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite value at {path}: {value}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def save_figure_bundle(
    fig: Any,
    output_png: Path,
    *,
    preset: str,
    plot_script: Path,
    result_files: Sequence[Path],
    run_sources: Mapping[str, Path],
    caption_text: str,
    caption_values: Mapping[str, Any],
    command: Sequence[str],
    repo_root: Path,
    fixed_layout: bool = True,
    square: bool | None = None,
    local_input_authorization: str | None = None,
) -> dict[str, Path]:
    """Save PNG/SVG, caption values/text, and a traceable provenance sidecar."""
    output_png = output_png.resolve()
    plot_script = plot_script.resolve()
    repo_root = repo_root.resolve()
    result_files = [path.resolve() for path in result_files]
    run_sources = {str(run_id).strip(): path.resolve() for run_id, path in run_sources.items()}
    if output_png.suffix.lower() != ".png":
        raise ValueError("output_png must end in .png")
    if not run_sources or any(not run_id for run_id in run_sources):
        raise ValueError("At least one explicit, non-empty source run ID is required")
    if not caption_text.strip() or any(token in caption_text.lower() for token in ("todo", "tbd", "\\pending")):
        raise ValueError("Caption draft is empty or contains an unfinished placeholder")
    caption_values = _jsonable(caption_values)
    _validate_caption_values(caption_values)
    lint_plot_script(plot_script)
    if local_input_authorization:
        for path in [*result_files, *run_sources.values()]:
            if not path.is_file():
                raise FileNotFoundError(path)
    else:
        require_clean_versioned([*result_files, *run_sources.values()], repo_root)
    for ax in fig.axes:
        if ax.get_title().strip():
            raise ValueError("Plot titles are not allowed; use a panel label annotation and caption")
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        raise ValueError("Figure suptitles are not allowed")

    style = get_style(preset)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    if fixed_layout and len(fig.axes) == 1:
        apply_fixed_layout(fig, fig.axes[0], preset, square=square)
    output_svg = output_png.with_suffix(".svg")
    caption_path = output_png.with_suffix(".caption.tex")
    values_path = output_png.with_suffix(".caption-values.json")
    provenance_path = output_png.with_suffix(".provenance.json")

    fig.savefig(output_png, dpi=int(style["dpi"]), metadata={"Software": "figure-and-caption"})
    fig.savefig(output_svg, metadata={"Creator": "figure-and-caption", "Date": None})
    values_path.write_text(json.dumps(caption_values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    caption_path.write_text(caption_text.strip() + "\n", encoding="utf-8")

    commit = _git(repo_root, "rev-parse", "HEAD")
    script_rel = _repo_relative(plot_script, repo_root)
    git_status = _git(repo_root, "status", "--short")
    bundle = {
        "schema_version": 1,
        "local_input_authorization": local_input_authorization,
        "figure_id": output_png.stem,
        "style": {
            "source": "DL4Adhesion/code/Seq2Seq4Adhesion/fig_sizes.py",
            "source_commit": "d4e371bea193da149d5f9df1986f69e475c42fd1",
            "preset": preset,
            "width_in": style["width_in"],
            "height_in": style["height_in"],
            "dpi": style["dpi"],
            "font_family": FONT_FAMILY,
        },
        "plot_script": {"path": script_rel, "sha256": _sha256(plot_script)},
        "source_results": [
            {"path": _repo_relative(path, repo_root), "sha256": _sha256(path)}
            for path in result_files
        ],
        "source_runs": [
            {"run_id": run_id, "manifest_path": _repo_relative(path, repo_root),
             "manifest_sha256": _sha256(path)}
            for run_id, path in sorted(run_sources.items())
        ],
        "caption_values": {"path": _repo_relative(values_path, repo_root), "sha256": _sha256(values_path)},
        "caption": {"path": _repo_relative(caption_path, repo_root), "sha256": _sha256(caption_path)},
        "command": list(command),
        "git": {"commit": commit, "dirty": bool(git_status), "status": git_status.splitlines()},
        "outputs": [
            {"path": _repo_relative(path, repo_root), "sha256": _sha256(path)}
            for path in (output_png, output_svg)
        ],
    }
    provenance_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"png": output_png, "svg": output_svg, "caption": caption_path,
            "caption_values": values_path, "provenance": provenance_path}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lint a stored manuscript plotting script.")
    parser.add_argument("plot_script", type=Path)
    args = parser.parse_args()
    lint_plot_script(args.plot_script)
    print(f"OK: {args.plot_script}")
