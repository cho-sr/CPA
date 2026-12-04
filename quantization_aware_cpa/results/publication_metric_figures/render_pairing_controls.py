"""Render saved assignment-sensitivity and empirical-reference metrics on CPU.

This script reads existing CSVs; it performs no training, inversion, or metric
evaluation. Run with any Python environment containing NumPy and Matplotlib.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
PROJECT = RESULTS.parent
WORKSPACE = PROJECT.parent
STEM = "fig03_pairing_and_reference_controls"


def read_csv(relative: str) -> list[dict[str, str]]:
    with (RESULTS / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def source_path(relative: str) -> str:
    return f"quantization_aware_cpa/results/{relative}"


def main() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from qacpa.result_validity import require_valid_no_cpa_control
    require_valid_no_cpa_control()
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {r["condition"]: r for r in read_csv("m7_shuffle_control/summary.csv")}
    seeds = read_csv("m7_shuffle_control/per_seed_summary.csv")
    normalized = {r["condition"]: r for r in read_csv("m7_normalized_metrics/normalized_metrics.csv")}
    exports: list[dict] = []
    paired_conditions = [
        ("gia_fp32", "CPA + FIA: gradients, FP32", "CPA + FIA: gradients\nFP32; 36 images", "fp32 CPA (pure36)"),
        ("gia_4bit", "CPA + FIA: gradients, 4-bit observation model", "CPA + FIA: gradients\n4-bit observation model\n40 images", "4-bit CPA"),
        ("uia_fp32", "CPA + FIA: client updates, FP32", "CPA + FIA: client updates\nFP32; 80 images", None),
    ]
    pair_data = []
    for key, label, axis_label, normalized_key in paired_conditions:
        row = summaries[key]
        n_images = int(row["n_images"])
        matched = float(row["matched_lpips_mean"])
        seed_rows = sorted((r for r in seeds if r["condition"] == key), key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in seed_rows] == list(range(20))
        assert all(int(r["n_images"]) == n_images for r in seed_rows)
        values = np.array([float(r["mean"]) for r in seed_rows])
        assert np.isclose(values.mean(), float(row["seed_means_mean"]), rtol=0, atol=1e-12)
        if normalized_key:
            assert np.isclose(matched, float(normalized[normalized_key]["lpips"]), rtol=0, atol=1e-12)
        exports.append(dict(panel="a", method=label, statistic="correct_assignment_mean", replicate="", n_images=n_images,
                            lpips=matched, source=source_path("m7_shuffle_control/summary.csv")))
        exports.append(dict(panel="a", method=label, statistic="mean_of_permutation_means", replicate="", n_images=n_images,
                            lpips=float(values.mean()), source=source_path("m7_shuffle_control/per_seed_summary.csv")))
        for seed_row in seed_rows:
            exports.append(dict(panel="a", method=label, statistic="permutation_mean", replicate=int(seed_row["seed"]), n_images=n_images,
                                lpips=float(seed_row["mean"]), source=source_path("m7_shuffle_control/per_seed_summary.csv")))
        pair_data.append((axis_label, matched, values))

    references = [
        ("FIA on observed gradient rows (FP32)", "FIA on observed\ngradient rows (FP32)", "no-CPA fp32", "m7_no_cpa_control/fp32/per_image_metrics.csv", None),
        ("FIA on observed gradient rows (4-bit observation model)", "FIA on observed gradient rows\n(4-bit observation model)", "no-CPA 4-bit (floor)", "m7_no_cpa_control/4bit/per_image_metrics.csv", None),
        ("FIA on random embeddings", "FIA on random\nembeddings", "prior-only", "m7_prior_only/prior_only/per_image_metrics.csv", None),
        ("Full-validation mean image", "Full-validation\nmean image", "constant: full-val mean", "m7_recompute_controls/per_image_metrics.csv", "dataset_mean"),
        ("Constant gray image (RGB 0.5)", "Constant gray image\n(RGB 0.5)", "constant: gray0.5", "m7_recompute_controls/per_image_metrics.csv", "gray_0.5"),
        ("Uniform random image", "Uniform random\nimage", "constant: uniform noise", "m7_recompute_controls/per_image_metrics.csv", "uniform_noise"),
    ]
    reference_data = []
    for label, axis_label, normalized_key, relative, control in references:
        per_image = read_csv(relative)
        if control:
            per_image = [r for r in per_image if r["control"] == control]
            for row in per_image:
                row["batch_index"] = str(int(row["target_global_index"]) // 8)
        assert len(per_image) == 40
        assert len({int(r["global_index"]) for r in per_image}) == 40
        values = np.array([float(r["lpips"]) for r in per_image])
        mean = float(normalized[normalized_key]["lpips"])
        assert np.isfinite(values).all()
        assert np.isclose(values.mean(), mean, rtol=0, atol=1e-12)
        batches = []
        for batch in range(5):
            batch_values = [float(r["lpips"]) for r in per_image if int(r["batch_index"]) == batch]
            assert len(batch_values) == 8
            batch_mean = float(np.mean(batch_values))
            batches.append(batch_mean)
            exports.append(dict(panel="b", method=label, statistic="victim_batch_mean", replicate=batch, n_images=8,
                                lpips=batch_mean, source=source_path(relative)))
        exports.append(dict(panel="b", method=label, statistic="all_image_mean", replicate="", n_images=40,
                            lpips=mean, source=source_path("m7_normalized_metrics/normalized_metrics.csv")))
        assert np.isclose(np.mean(batches), mean, rtol=0, atol=1e-12)
        reference_data.append((axis_label, mean, np.array(batches)))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.linewidth": 0.65,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    blue = "#256A8A"
    orange = "#BE7632"
    gray = "#7D8286"
    fig = plt.figure(figsize=(12.8, 4.8))
    ax_a = fig.add_axes([0.210, 0.205, 0.285, 0.665])
    ax_b = fig.add_axes([0.710, 0.205, 0.280, 0.665])
    for ax in (ax_a, ax_b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#72777B")
        ax.set_xlim(0.35, 0.94)
        ax.set_xticks(np.arange(0.4, 1.0, 0.1))
        ax.grid(axis="x", color="#E3E5E7", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", width=0.65, length=3)
        ax.set_xlabel("Mean LPIPS (lower is better)", labelpad=8)

    for y, (label, matched, values) in zip([2, 1, 0], pair_data):
        shuffled_mean = float(values.mean())
        ax_a.plot([matched, shuffled_mean], [y, y], color="#BFC4C7", linewidth=0.85, zorder=1)
        # Fixed visual offsets separate repeated permutation means; offsets are
        # decoration only and are not another measured variable.
        order = np.argsort(values)
        offsets = np.zeros(20)
        offsets[order] = np.tile(np.array([-.14, -.07, 0., .07, .14]), 4)
        ax_a.scatter(values, y + offsets, s=19, facecolors="white", edgecolors=orange,
                     linewidths=0.75, alpha=0.95, zorder=3)
        ax_a.scatter([shuffled_mean], [y], marker="D", s=34, c=orange, edgecolors="white", linewidths=0.5, zorder=5)
        ax_a.scatter([matched], [y], s=48, c=blue, edgecolors="white", linewidths=0.6, zorder=5)
        ax_a.text(matched, y + .23, f"{matched:.3f}", ha="center", va="bottom", color=blue, fontsize=9)
        ax_a.text(shuffled_mean, y + .23, f"{shuffled_mean:.3f}", ha="center", va="bottom", color=orange, fontsize=9)
    ax_a.set_ylim(-.44, 2.65)
    ax_a.set_yticks([2, 1, 0], [row[0] for row in pair_data])
    ax_a.set_title("(a) Sensitivity to image assignment", loc="left", pad=13)
    ax_a.legend(handles=[
        Line2D([], [], marker="o", color="none", markerfacecolor=blue, markeredgecolor="white", markersize=6, label="Correct assignment"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=orange, markersize=4.5, label="20 permutation means"),
        Line2D([], [], marker="D", color="none", markerfacecolor=orange, markeredgecolor="white", markersize=5.5, label="Mean across permutations"),
    ], loc="upper left", bbox_to_anchor=(-.54, -.23), frameon=False, ncol=1, handletextpad=.55, borderaxespad=0, labelspacing=.35)

    for y, (label, mean, batches) in zip(range(5, -1, -1), reference_data):
        ax_b.scatter(batches, y + np.linspace(-.11, .11, 5), s=22, facecolors="white", edgecolors=gray, linewidths=.8, zorder=3)
        ax_b.scatter([mean], [y], s=48, c=blue, edgecolors="white", linewidths=.6, zorder=5)
        ax_b.text(mean, y + .24, f"{mean:.3f}", ha="center", va="bottom", color=blue, fontsize=9)
    ax_b.set_ylim(-.50, 5.8)
    ax_b.set_yticks(list(range(5, -1, -1)), [row[0] for row in reference_data])
    ax_b.set_title("(b) Empirical reference reconstructions", loc="left", pad=13)
    ax_b.legend(handles=[
        Line2D([], [], marker="o", color="none", markerfacecolor=blue, markeredgecolor="white", markersize=6, label="All-image mean (40 images)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=gray, markersize=4.5, label="5 victim-batch means (8 images each)"),
    ], loc="upper left", bbox_to_anchor=(-.50, -.23), frameon=False, handletextpad=.55, borderaxespad=0, labelspacing=.35)

    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{STEM}.{extension}", dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)

    with (OUT / "fig03_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["panel", "method", "statistic", "replicate", "n_images", "lpips", "source"])
        writer.writeheader()
        writer.writerows(exports)

    source_relatives = [
        "m7_shuffle_control/summary.csv", "m7_shuffle_control/per_seed_summary.csv",
        "m7_normalized_metrics/normalized_metrics.csv",
        "m7_no_cpa_control/fp32/per_image_metrics.csv", "m7_no_cpa_control/4bit/per_image_metrics.csv",
        "m7_prior_only/prior_only/per_image_metrics.csv", "m7_recompute_controls/per_image_metrics.csv",
    ]
    source_lines = []
    for relative in source_relatives:
        digest = hashlib.sha256((RESULTS / relative).read_bytes()).hexdigest()
        source_lines.append(f"- `{source_path(relative)}` — SHA-256 `{digest}`")
    caption = """# Figure 3. Image-assignment sensitivity and empirical reconstruction references

**(a)** Correctly assigned reconstructions from the cocktail party attack (CPA)
followed by feature inversion (FIA), compared with 20 fixed random permutations
of their image assignments. Each orange open circle is the mean LPIPS for one
permutation; the orange diamond is the mean across the 20 permutations. Blue
circles are the original, correctly assigned means. Gradient observations use
batch size 8: FP32 includes only the 36 CPA-derived targets after excluding the
four oracle-target supplements, and the 4-bit observation model includes all 40 images.
Client-update observations use 16 images per independent round-0 update, 10
local steps, and 80 images in total. These are different experimental settings,
so comparisons across rows do not isolate a gradient-versus-update effect.
Permutations retain fixed points and are not rematched; the 720, 800, and 1,600
pairs reuse 36, 40, and 80 originals, respectively. The plotted permutation means
describe sensitivity to assignment, not independent replications or confidence
intervals. Connecting segments compare assignment conditions within each row.

**(b)** LPIPS for FIA applied to preselected observed gradient rows (FP32 and
4-bit observation model), FIA applied to independent random embeddings, and three image
references. Blue circles are means over the same 40 gradient-victim images;
gray open circles are the five victim-batch means (eight images each). No
confidence intervals or significance tests are inferred from the point spread.
Observed rows receive only row L2 normalization; selected zero rows are
retained. Random embedding targets are sampled independently of observations
and true embeddings and are row-normalized. The FIA controls use the original
25,000-iteration objective and budget. Their primary scores use an oracle,
within-batch, absolute-embedding-cosine assignment after FIA; this permutation
does not change the signed targets supplied to FIA. Historical CPA target
alignment is preserved. Thus excluding oracle supplements does not mean
evaluation is free of known-reference source matching.

The full-validation mean image averages all 50,000 transformed ImageNet
validation images, gray is RGB 0.5, and uniform random images are sampled from
Uniform[0,1). These references are empirical controls, not mathematical LPIPS
floors. The 4-bit condition uses the existing stochastic per-row
subtractive-dither observation model, not an integer transmission-codec test.
LPIPS uses the VGG backbone and is lower for closer image pairs. Both panels
use the same horizontal scale. Marker displacement in the vertical direction
only separates overlapping points. Numbers above the main markers are rounded
to three decimals; full precision and every displayed replicate are in
`fig03_data.csv`. No published GMA reference, hybrid FP32 mean, or reconstruction
success count is included in this figure.

## Sources

The figure reads saved CSVs only. No training, reconstruction, or LPIPS
re-evaluation was performed. Scientific scope follows
`codex/docs/QACPA_SPEC.md` section 0.8 and
`codex/docs/M7_FOLLOWUP_ANALYSIS_PROTOCOL.json`.

""" + "\n".join(source_lines) + "\n"
    (OUT / "fig03_caption.md").write_text(caption, encoding="utf-8")
    print(f"Wrote {STEM}.png/.pdf/.svg, fig03_data.csv ({len(exports)} rows), and fig03_caption.md")
    print("Verified all reference means against per-image CSVs and all pairing means against the 20 stored permutations.")


if __name__ == "__main__":
    main()
