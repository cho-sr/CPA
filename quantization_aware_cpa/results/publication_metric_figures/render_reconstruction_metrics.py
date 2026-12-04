"""Publication figures from archived metrics; no reconstruction or model execution."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
METRICS = [("lpips", "LPIPS (lower is better)"),
           ("psnr", "PSNR (dB; higher is better)"),
           ("ssim", "SSIM (higher is better)")]
SOURCE_FILES = set()


def csv_rows(path):
    SOURCE_FILES.add(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_data(path):
    SOURCE_FILES.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def metric_values(rows, metric):
    values = np.array([float(r[metric]) for r in rows])
    assert len(values) and np.isfinite(values).all()
    return values


def batch_values(rows, metric):
    return np.array([metric_values([r for r in rows if int(r['batch_index']) == b], metric).mean()
                     for b in range(5)])


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#626B73')
    ax.tick_params(direction='out', length=3, width=.7)
    ax.grid(axis='y', color='#E8EAED', lw=.6)
    ax.set_axisbelow(True)


def save(fig, stem):
    # No internal experiment identifiers appear in figure text.
    for item in fig.findobj(match=matplotlib.text.Text):
        label = item.get_text()
        assert not any(tag in label.lower() for tag in ('m7', 'm6', 'task ', 'run_tag')), label
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=300, facecolor='white', bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def paired_metric(ax, rows_by_condition, metric, colors, labels, title, limits=None):
    style(ax)
    means = [metric_values(rows, metric).mean() for rows in rows_by_condition]
    batches = np.stack([batch_values(rows, metric) for rows in rows_by_condition])
    for b in range(5):
        x = np.arange(len(rows_by_condition)) + np.linspace(-.11, .11, 5)[b]
        ax.plot(x, batches[:, b], color='#929BA3', alpha=.55, lw=.8, zorder=2)
    for j, rows in enumerate(rows_by_condition):
        vals = metric_values(rows, metric)
        # Deterministic visual jitter; no source selection or stochastic analysis.
        jitter = np.array([((int(r['global_index']) * 37) % 101) / 100 - .5 for r in rows]) * .33
        ax.scatter(j + jitter, vals, s=11, color=colors[j], alpha=.22, edgecolors='none', zorder=1)
        ax.scatter(j + np.linspace(-.11, .11, 5), batches[j], s=32, facecolors='white',
                   edgecolors=colors[j], linewidths=1.15, zorder=3)
        ax.scatter(j, means[j], marker='D', s=49, color='black', edgecolor='white', linewidth=.7, zorder=4)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.5, len(labels) - .5)
    if limits is not None:
        ax.set_ylim(*limits)
    ax.set_title(title, loc='left', fontweight='bold', pad=10)
    ax.set_ylabel(dict(METRICS)[metric])
    return means


def figure_client_updates():
    paths = [ROOT / 'm6_uia_fp32_B16_fia', ROOT / 'm7_uia_4bit_B16']
    sets, summaries = [], []
    for path in paths:
        summary = json_data(path / 'summary.json')
        assert summary['status'] == 'complete' and summary['n_images'] == 80
        rows = csv_rows(path / 'per_image_metrics.csv')
        assert len(rows) == len({r['global_index'] for r in rows}) == 80
        assert all(r['oracle_fill'].lower() == 'false' and r['missing_source'].lower() == 'false' for r in rows)
        for metric, _ in METRICS:
            assert np.isclose(metric_values(rows, metric).mean(), summary['metrics'][metric + '_mean'], atol=1e-12, rtol=0)
        recorded = summary['output_hashes']['per_image_metrics.csv']
        assert hashlib.sha256((path / 'per_image_metrics.csv').read_bytes()).hexdigest() == recorded
        sets.append(sorted(rows, key=lambda r: int(r['global_index'])))
        summaries.append(summary)
    assert [(r['global_index'], r['image_path']) for r in sets[0]] == [(r['global_index'], r['image_path']) for r in sets[1]]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.0))
    fig.subplots_adjust(left=.09, right=.985, top=.85, bottom=.105, wspace=.31, hspace=.47)
    fig.suptitle('Client-update inversion with Cocktail Party Attack and feature inversion', y=.984, fontsize=13)
    fig.text(.5, .941, 'VGG-16 / ImageNet; 16 images per client; 10 local steps; 5 independent updates; 80 paired images', ha='center', fontsize=9)
    handles = [Line2D([], [], marker='o', ls='', color='#9AA8B1', markersize=3, label='Individual image'),
               Line2D([], [], marker='o', ls='-', lw=.8, markerfacecolor='white', color='#657786', markersize=5, label='Paired client-batch means'),
               Line2D([], [], marker='D', ls='', color='black', markersize=5, label='Mean over all images')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .923), ncol=3, frameon=False, fontsize=8.7)
    limits = [(0, 1.0), None, (0, .85)]
    summary_rows = []
    for ax, (metric, _), letter, limit in zip(axes.flat, METRICS, 'abc', limits):
        means = paired_metric(ax, sets, metric, [BLUE, ORANGE], ['FP32', '4-bit observation model'],
                              f'({letter}) ' + {'lpips':'Perceptual distance', 'psnr':'Pixel fidelity', 'ssim':'Structural similarity'}[metric], limit)
        precision = 3 if metric == 'psnr' else 4
        ax.text(.5, 1.015, f'Means: {means[0]:.{precision}f} / {means[1]:.{precision}f}',
                transform=ax.transAxes, ha='center', fontsize=8.7, color='#424A51')
        for condition, rows, mean in zip(['FP32', '4-bit observation model'], sets, means):
            summary_rows.append(dict(observation='Client update', method='CPA + FIA', precision=condition,
                                     metric=metric, n_images=len(rows), mean=float(mean),
                                     batch_means=';'.join(f'{x:.12g}' for x in batch_values(rows, metric))))

    ax = axes[1, 1]
    style(ax)
    for rows, color, label in zip(sets, [BLUE, ORANGE], ['FP32', '4-bit observation model']):
        values = np.sort(metric_values(rows, 'source_abs_cosine'))
        ax.step(np.r_[0, values, 1], np.r_[0, np.arange(1, 81) / 80, 1], where='post', color=color, lw=1.8, label=label)
    ax.axvline(.9, color='#737373', ls='--', lw=1)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.03), xlabel='Matched absolute source cosine', ylabel='Empirical cumulative fraction')
    ax.set_title('(d) Embedding recovery', loc='left', fontweight='bold', pad=10)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    counts = [int((metric_values(rows, 'source_abs_cosine') > .9).sum()) for rows in sets]
    assert counts == [79, 53]
    ax.text(.05, .55, 'Recovered sources (|cosine| > 0.9)\n'
            f'FP32: {counts[0]}/80 ({counts[0]/80:.2%})\n4-bit observation model: {counts[1]}/80 ({counts[1]/80:.2%})',
            transform=ax.transAxes, fontsize=9, linespacing=1.6)
    fig.text(.5, .02, '4-bit observation model: per-row subtractive-dither observations. All 80 images retained; no ground-truth embedding supplementation.',
             ha='center', fontsize=8.5)
    save(fig, 'fig01_client_update_reconstruction')
    write_rows('fig01_summary.csv', summary_rows)
    write_rows('fig01_image_metrics.csv', [dict(observation='Client update', method='CPA + FIA', precision=condition,
               global_index=r['global_index'], batch_index=r['batch_index'], lpips=r['lpips'], psnr=r['psnr'],
               ssim=r['ssim'], source_abs_cosine=r['source_abs_cosine']) for condition, rows in zip(['FP32','4-bit observation model'], sets) for r in rows])
    (OUT / 'fig01_caption.md').write_text(
        '**Client-update inversion with Cocktail Party Attack and feature inversion.** '
        'Cocktail Party Attack (CPA) estimates source embeddings from the first fully connected layer observation; '
        'feature inversion attack (FIA) reconstructs images from those embeddings. '
        'A pretrained VGG-16 with frozen convolutional features is evaluated on ImageNet. '
        'Five independent client updates reset the model to round 0 and use 16 images each, ten FC-only SGD steps '
        '(learning rate 0.001), and the same 80 images in both precision conditions. '
        'The FP32 attack observes the actual parameter difference divided by the learning rate. '
        'The 4-bit condition uses the existing stochastic per-row subtractive-dither observation model, '
        'not an evaluated integer transmission codec. Both use all 16 CPA components and unchanged FIA '
        '(25,000 iterations, TV=0.1); no ground-truth embeddings supplement missing sources. '
        '(a–c) Small translucent points are individual image metrics, open circles are the five client-batch means, '
        'gray lines connect the same client batch across conditions, and black diamonds are means over all 80 images. '
        'These marks do not represent confidence intervals. (d) Empirical cumulative distributions of matched '
        'absolute source cosine; the dashed line is the strict recovery threshold of 0.9. '
        'Counts of 79/80 and 53/80 measure embedding recovery, not an image-level LPIPS success rule. '
        'The paired mean LPIPS increase is 0.10398628 (4-bit observation model minus FP32). '
        'Full source values and image metrics accompany the figure.\n', encoding='utf-8')


def figure_gradient_controls():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from qacpa.result_validity import require_valid_no_cpa_control
    require_valid_no_cpa_control()
    historical = csv_rows(ROOT / 'v7_m3_fallback_5batch' / 'per_image_metrics_aggregated.csv')
    exclusions = {22, 24, 32, 36}
    ids36 = set(range(40)) - exclusions
    control_root = ROOT / 'm7_no_cpa_control'
    controls = [csv_rows(control_root / p / 'per_image_metrics.csv') for p in ['fp32','4bit']]
    prior = csv_rows(ROOT / 'm7_prior_only' / 'prior_only' / 'per_image_metrics.csv')
    groups = []
    exported = []
    for precision, raw, selected, ctrl in zip(['FP32', '4-bit observation model'], ['fp32', 'naive'], [ids36, set(range(40))], controls):
        cpa = [r for r in historical if r['method'] == raw and int(r['global_index']) in selected]
        rows_by_method = [cpa, [r for r in ctrl if int(r['global_index']) in selected],
                          [r for r in prior if int(r['global_index']) in selected]]
        assert all(len(rows) == len(selected) and {int(r['global_index']) for r in rows} == selected for rows in rows_by_method)
        groups.append(rows_by_method)
        for label, rows in zip(['CPA + FIA', 'FIA on observed gradient rows', 'FIA on random embeddings'], rows_by_method):
            for r in rows:
                exported.append(dict(observation='Gradient', precision=precision, method=label,
                                     global_index=r['global_index'], batch_index=r['batch_index'],
                                     lpips=r['lpips'], psnr=r['psnr'], ssim=r['ssim']))
    expected = [0.4464729486240281, 0.5439403489232063]
    for rows, lpips in zip(groups, expected):
        assert np.isclose(metric_values(rows[0], 'lpips').mean(), lpips, rtol=0, atol=1e-12)
    original = json_data(control_root / 'summary.json')
    assert original['group_inference']['4bit']['iut_p'] == .03125

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.4))
    fig.subplots_adjust(left=.067, right=.985, top=.83, bottom=.13, wspace=.32, hspace=.56)
    fig.suptitle('Gradient inversion: contribution of source separation', y=.985, fontsize=13)
    fig.text(.5, .943, 'VGG-16 / ImageNet; B = 8; five victim batches; matched image sets within each row', ha='center', fontsize=9.3)
    legend = [Line2D([], [], marker='o', ls='', color='#9AA8B1', markersize=3, label='Individual image'),
              Line2D([], [], marker='o', ls='-', lw=.8, markerfacecolor='white', color='#657786', markersize=5, label='Paired victim-batch means'),
              Line2D([], [], marker='D', ls='', color='black', markersize=5, label='Mean over all images')]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .92), ncol=3, frameon=False, fontsize=8.7)
    summary_rows = []
    for row_id, (precision, n, rows) in enumerate(zip(['FP32', '4-bit observation model'], [36, 40], groups)):
        for col, (metric, _) in enumerate(METRICS):
            ax = axes[row_id, col]
            letter = 'abcdef'[row_id * 3 + col]
            title = f'({letter}) {precision}: {metric.upper()}'
            means = paired_metric(ax, rows, metric, [BLUE, ORANGE, GREEN],
                       ['CPA + FIA', 'FIA on observed\ngradient rows', 'FIA on random\nembeddings'], title,
                       (0, 1.25) if metric == 'lpips' else ((0, .85) if metric == 'ssim' else None))
            ax.tick_params(axis='x', labelsize=8)
            fmt = 3 if metric == 'psnr' else 4
            ax.text(.5, 1.015, 'Means: ' + ' / '.join(f'{v:.{fmt}f}' for v in means),
                    transform=ax.transAxes, ha='center', color='#424A51', fontsize=8.3)
            for label, method_rows, mean in zip(['CPA + FIA', 'FIA on observed gradient rows', 'FIA on random embeddings'], rows, means):
                summary_rows.append(dict(observation='Gradient', precision=precision, method=label, n_images=n,
                                         metric=metric, image_weighted_mean=float(mean),
                                         batch_means=';'.join(f'{v:.12g}' for v in batch_values(method_rows, metric))))
    fig.text(.5, .056, 'FP32: 36 matched images after excluding four ground-truth embedding supplements. 4-bit observation model: all 40 images.', ha='center', fontsize=8.6)
    fig.text(.5, .026, 'Primary 4-bit LPIPS comparison: CPA improves over both controls; exact five-batch intersection-union p = 0.03125.', ha='center', fontsize=8.6)
    save(fig, 'fig02_gradient_inversion_controls')
    write_rows('fig02_image_metrics.csv', exported)
    write_rows('fig02_summary.csv', summary_rows)
    (OUT / 'fig02_caption.md').write_text(
        '**Contribution of source separation to gradient inversion.** '
        'Cocktail Party Attack followed by feature inversion (CPA + FIA) is compared with FIA applied directly '
        'to fixed observed gradient rows and FIA applied to observation-independent random embeddings. '
        'All methods use pretrained round-0 VGG-16, ImageNet, victim batch size 8, and the existing FIA budget '
        '(25,000 iterations, TV=0.1, Adam learning rate 0.1). '
        'The direct-row control permits row L2 normalization only, including selected zero rows; it omits CPA source separation. '
        'Random-embedding FIA uses normalized IID uniform targets and is not a TV-only ablation. '
        'In the FP32 panels (a–c), the four historical ground-truth embedding supplements at global indices '
        '22, 24, 32 and 36 are excluded from all three methods, leaving the same 36 evaluation images. '
        'In the 4-bit panels (d–f), all methods use the same 40 images. '
        'Consequently the rows have different sample sets and are not a matched precision-effect comparison. '
        'The 4-bit CPA pipeline applies unchanged CPA + FIA to the per-row subtractive-dither observation model; '
        'this is not a validated integer transmission codec. '
        'Small translucent points show individual images, open circles show five victim-batch means, '
        'gray lines join the same batch across methods, and diamonds show image-weighted means. '
        'In the 36-image panels the batch sizes are 8, 8, 7, 7 and 6, so the diamond is not an unweighted '
        'average of the five batch means. The marks are descriptive, not confidence intervals. '
        'The control metrics use evaluation-only within-batch permutation matching after FIA; no sign or scale correction '
        'is applied to control targets. Historical FP32 FIA invocation sizes differ from those of the controls. '
        'The original prespecified confirmatory LPIPS comparison uses 40 images in the 4-bit condition, '
        'enumerates all 32 sign flips of five batch-mean differences, and assumes sign symmetry. '
        'Both control comparisons have positive effects and one-sided p=0.03125; their intersection-union p is 0.03125. '
        'No additional significance test is implied for PSNR, SSIM or the FP32 sensitivity panels.\n', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10,
        'axes.labelsize':9, 'xtick.labelsize':9, 'ytick.labelsize':8.5, 'axes.linewidth':.75,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none', 'savefig.facecolor':'white'})
    figure_client_updates()
    # The no-CPA gradient-control figure is withdrawn; render the current comparison only.
    (OUT / 'reconstruction_figures.sources.json').write_text(json.dumps({
        'inputs_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE_FILES)},
        'PNG_dpi':300, 'vector_formats':['pdf','svg'],
        'no_experiments_executed':True}, indent=2) + '\n', encoding='utf-8')
    print('Created fig01_client_update_reconstruction (PNG, PDF, SVG); no-CPA control figure withdrawn.')


if __name__ == '__main__':
    main()
