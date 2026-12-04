"""Render the source-count and loss/LPIPS diagnostic figure from stored CSVs.

CPU-only reporting: no models, tensors, training, reconstruction, or raw-data writes.
Run with the established scientific Python environment from any working directory.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
from scipy.stats import spearmanr


OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[1]
AUDIT = PROJECT / "results" / "m7_consistency_audit"
BLUE = "#0072B2"
ORANGE = "#D55E00"
EXCLUDED_FP32_INDICES = {22, 24, 32, 36}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_data() -> tuple[list[dict], list[dict], dict]:
    prediction = read_csv(AUDIT / "beff_cells.csv")
    images = read_csv(AUDIT / "spearman_per_image.csv")
    assert len(prediction) == 96
    pred = np.array([int(row["predicted_B_eff"]) for row in prediction])
    measured = np.array([int(row["measured_recovered_cos09"]) for row in prediction])
    assert all(int(row["predicted_from_saved_eigenvalue_ratios"]) == int(row["predicted_B_eff"])
               and int(row["measured_from_saved_source_cosines"]) == int(row["measured_recovered_cos09"])
               for row in prediction)
    stats = {"exact": int((pred == measured).sum()),
             "mae": float(np.abs(pred - measured).mean()),
             "max_error": int(np.abs(pred - measured).max())}
    assert stats["exact"] == 81 and stats["mae"] == 0.21875
    exported = []
    for row in prediction:
        steps = int(row["T"])
        exported.append({
            "panel": "a", "method": f"CPA source-count diagnostic / {'FedSGD' if steps == 1 else 'FedAvg'}",
            "condition_index": row["condition_index"], "T": steps,
            "client_size": row["n"], "seed": row["seed"],
            "bits": row["bits"], "scale_granularity": row["scale_granularity"],
            "bucket_size": row["bucket_size"], "c_mp": row["c_mp"],
            "predicted_source_count": int(row["predicted_B_eff"]),
            "measured_source_count": int(row["measured_recovered_cos09"]),
            "absolute_prediction_error": abs(int(row["predicted_B_eff"]) - int(row["measured_recovered_cos09"])),
            "source_csv": row["source_csv"], "source_csv_line": row["source_csv_line"],
        })
    for steps, expected_exact in [(1, 39), (10, 42)]:
        chosen = [row for row in prediction if int(row["T"]) == steps]
        exact = sum(int(row["predicted_B_eff"]) == int(row["measured_recovered_cos09"]) for row in chosen)
        assert len(chosen) == 48 and exact == expected_exact
        stats[f"T{steps}_exact"] = exact
    for key, method, expected_indices in [
        ("gia_fp32_pure36", "CPA + FIA (FP32)", set(range(40)) - EXCLUDED_FP32_INDICES),
        ("gia_4bit_all40", "CPA + FIA (4-bit observation model)", set(range(40))),
    ]:
        chosen = [row for row in images if row["condition"] == key]
        assert len(chosen) == len(expected_indices)
        assert {int(row["global_index"]) for row in chosen} == expected_indices
        loss = np.array([float(row["per_sample_loss"]) for row in chosen])
        lpips = np.array([float(row["lpips"]) for row in chosen])
        assert np.isfinite(loss).all() and np.isfinite(lpips).all() and (loss > 0).all()
        rho, pvalue = spearmanr(loss, lpips)
        stats[key] = {"n": len(chosen), "rho": float(rho), "pvalue": float(pvalue),
                      "lpips_mean": float(lpips.mean())}
        for row in chosen:
            exported.append({
                "panel": "b", "method": method, "T": 1, "client_size": 8,
                "bits": "fp32" if "fp32" in key else 4,
                "scale_granularity": "not applicable" if "fp32" in key else "per_row",
                "global_index": row["global_index"], "batch_index": row["batch_index"],
                "source_index": row["source_index"], "label": row["label"],
                "per_sample_cross_entropy": float(row["per_sample_loss"]),
                "lpips": float(row["lpips"]), "oracle_fill": False,
                "sample_count": len(chosen), "spearman_rho": float(rho),
                "spearman_pvalue_two_sided": float(pvalue),
                "source_csv": row["source_csv"], "source_csv_line": row["source_csv_line"],
            })
    assert np.isclose(stats["gia_fp32_pure36"]["rho"], 0.03088803088803089)
    assert np.isclose(stats["gia_4bit_all40"]["rho"], -0.5906191369606004)
    write_csv(OUTPUT / "fig04_data.csv", exported)
    return prediction, images, stats


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#61666B")
    ax.tick_params(direction="out", length=3, width=0.7, color="#61666B")
    ax.grid(True, color="#E6E9EC", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def render(prediction: list[dict], images: list[dict], stats: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.linewidth": 0.7, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "prediction-and-leakage-v1",
        "mathtext.fontset": "dejavusans",
    })
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.65, 4.85))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.30, top=0.92, wspace=0.37)
    for ax in (ax_a, ax_b):
        style_axes(ax)
        ax.set_box_aspect(1)

    ax_a.plot([0, 64], [0, 64], color="#7B8289", lw=1.0, ls=(0, (3, 3)), zorder=1)
    for steps, color, marker in [(1, BLUE, "o"), (10, ORANGE, "x")]:
        chosen = [row for row in prediction if int(row["T"]) == steps]
        x = [int(row["predicted_B_eff"]) for row in chosen]
        y = [int(row["measured_recovered_cos09"]) for row in chosen]
        # Preserve exact integer positions. Coincident conditions overlap; no jitter.
        if marker == "o":
            ax_a.scatter(x, y, s=38, marker=marker, facecolors="white",
                         edgecolors=color, linewidths=1.0, alpha=0.95, zorder=3)
        else:
            ax_a.scatter(x, y, s=25, marker=marker, color=color,
                         linewidths=1.0, alpha=0.95, zorder=4)
    ax_a.set(xlim=(0, 64), ylim=(0, 64), xticks=[0, 16, 32, 48, 64], yticks=[0, 16, 32, 48, 64],
             xlabel=r"Predicted source count, $\widehat{B}_{\mathrm{eff}}$",
             ylabel=r"Measured source count, $B_{\mathrm{eff}}$")
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_title("(a) Source-count prediction", loc="left", pad=10)
    ax_a.text(0.045, 0.955, f"Exact: {stats['exact']}/96 conditions\nMAE: {stats['mae']:.3f} sources",
              ha="left", va="top", transform=ax_a.transAxes, linespacing=1.5)
    handles = [
        Line2D([], [], color=BLUE, marker="o", markerfacecolor="white", linestyle="none", markersize=5,
               label="FedSGD (T = 1; 48)"),
        Line2D([], [], color=ORANGE, marker="x", linestyle="none", markersize=5,
               label="FedAvg (T = 10; 48)"),
        Line2D([], [], color="#7B8289", linestyle=(0, (3, 3)), lw=1, label="Exact prediction"),
    ]
    ax_a.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="none",
                framealpha=0.94, handlelength=1.5, borderpad=0.4, labelspacing=0.45)
    ax_a.text(0.0, -0.30, "Exact by protocol\nFedSGD: 39/48; FedAvg: 42/48",
              transform=ax_a.transAxes, va="top", ha="left", linespacing=1.55)

    for key, label, color, marker in [
        ("gia_fp32_pure36", "CPA + FIA (FP32)", BLUE, "o"),
        ("gia_4bit_all40", "CPA + FIA (4-bit observation model)", ORANGE, "^"),
    ]:
        chosen = [row for row in images if row["condition"] == key]
        x = [float(row["per_sample_loss"]) for row in chosen]
        y = [float(row["lpips"]) for row in chosen]
        s = stats[key]
        label += f"\nn = {s['n']}, Spearman $\\rho$ = {s['rho']:+.3f}"
        ax_b.scatter(x, y, s=27, marker=marker, color=color, edgecolors="white", linewidths=0.45,
                     alpha=0.9, label=label, zorder=3)
    ax_b.set_xscale("log")
    ax_b.set(xlim=(3e-6, 12), ylim=(0.30, 0.92), yticks=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
             xlabel="Per-image cross-entropy loss (log scale)", ylabel="LPIPS (lower is better)")
    ax_b.xaxis.set_major_locator(FixedLocator([1e-5, 1e-3, 1e-1, 1e1]))
    ax_b.xaxis.set_major_formatter(LogFormatterMathtext())
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_title("(b) Training loss and reconstruction", loc="left", pad=10)
    ax_b.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.275), frameon=False,
                borderpad=0.4, labelspacing=0.6,
                handletextpad=0.45, handlelength=1.0)

    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT / f"fig04_prediction_and_leakage.{extension}", dpi=300,
                    bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_caption(stats: dict) -> None:
    fp32, quantized = stats["gia_fp32_pure36"], stats["gia_4bit_all40"]
    caption = f"""Figure 4. Source-count prediction and the association between training loss and reconstruction quality.

**(a)** Predicted versus measured recoverable source count across all 96 stored diagnostic conditions, with different markers for FedSGD (T = 1, 48 conditions) and FedAvg (T = 10, 48 conditions). The grid includes client sizes 16, 32 and 64, bit widths 2, 3, 4 and 8, and per-row, per-bucket and per-tensor scale conditions; it is not a fully crossed factorial design across all axes. Measured counts use matched source absolute cosine strictly greater than 0.9. The dashed line denotes exact prediction. Coordinates are the original integer counts: coincident conditions overlap, with no jitter or omitted rows. Predictions are exact for **{stats['exact']}/96 conditions**, with mean absolute error **{stats['mae']:.6f} sources** (displayed as 0.219) and maximum absolute error {stats['max_error']}. The complete T = 1 subset is exact in 39/48 conditions, and the complete T = 10 subset in 42/48. These mechanism diagnostics use the archived factorized cumulative-gradient observations; they are distinct from reconstruction experiments using actual FP32 client parameter differences.

**(b)** Per-image cross-entropy loss versus LPIPS for gradient CPA + FIA on VGG-16/ImageNet (FedSGD, client size 8). Every included image is plotted. FP32 contains **36 images**, excluding the four historical oracle-supplemented reconstructions (global indices 22, 24, 32 and 36); the 4-bit observation model contains **all 40 images**, with no oracle supplementation. The horizontal axis is logarithmic; correlations are calculated from the original values. Spearman correlation is **rho = {fp32['rho']:+.12f}** for FP32 (two-sided asymptotic p = {fp32['pvalue']:.12f}) and **rho = {quantized['rho']:+.12f}** for the 4-bit observation model (p = {quantized['pvalue']:.12g}). These are descriptive image-level correlations from different sample scopes; the displayed coefficients are not a statistical test of their difference or evidence of a causal precision effect. No regression line or causal trend is fitted.

The 4-bit condition retains the repository's stochastic per-row subtractive-dither observation model, Y_hat = Y + Uniform(-delta/2, delta/2), with delta = 2 max(abs(row)) / (2^4 - 1). It does not evaluate an integer transmission codec. FP32 has no applicable quantization scale granularity. LPIPS uses the existing VGG perceptual-distance implementation; lower is better.

All plotted values and source-row provenance are supplied in [fig04_data.csv](fig04_data.csv). The figure is reproduced without model execution by [render_prediction_diagnostics.py](render_prediction_diagnostics.py). Exports use DejaVu Sans, a white background, 300 dpi PNG and vector PDF/SVG.
"""
    (OUTPUT / "fig04_caption.md").write_text(caption, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prediction, images, stats = collect_data()
    render(prediction, images, stats)
    write_caption(stats)
    print(f"Saved figure 4: {len(prediction)} prediction conditions; {len(images)} image rows.")
    print(f"Exact {stats['exact']}/96; MAE {stats['mae']:.6f}; "
          f"FP32 rho {stats['gia_fp32_pure36']['rho']:+.12f}; "
          f"4-bit observation model rho {stats['gia_4bit_all40']['rho']:+.12f}.")


if __name__ == "__main__":
    main()
