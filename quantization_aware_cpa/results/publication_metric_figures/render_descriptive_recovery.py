"""Plot existing normalized LPIPS and fixed-cutoff analyses without new thresholds."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from render_reconstruction_metrics import OUT, ROOT, csv_rows, json_data, write_rows, style, save


def main():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from qacpa.result_validity import require_valid_no_cpa_control
    require_valid_no_cpa_control()
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10,
                         'axes.labelsize':9, 'pdf.fonttype':42, 'svg.fonttype':'none'})
    normalized = json_data(ROOT / 'm7_normalized_metrics' / 'summary.json')
    threshold = json_data(ROOT / 'm7_perimage_distribution' / 'threshold.json')['threshold']
    counts = {r['condition']:r for r in csv_rows(ROOT / 'm7_perimage_distribution' / 'success_counts.csv')}
    ratios = [normalized['fourbit_retained_percent'], normalized['matched36_sensitivity']['retained_ratio'] * 100]
    fourbit = next(r['lpips'] for r in normalized['table'] if r['condition'] == '4-bit CPA')
    assert np.isclose(ratios[0], 100 * (normalized['floor'] - fourbit) / (normalized['floor'] - normalized['fp32_reference']))
    control = csv_rows(ROOT / 'm7_no_cpa_control' / '4bit' / 'per_image_metrics.csv')
    assert np.isclose(np.quantile([float(r['lpips']) for r in control], .05, method='linear'), threshold, atol=1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    fig.subplots_adjust(left=.08, right=.99, top=.87, bottom=.24, wspace=.40)
    ax = axes[0]
    style(ax)
    ax.bar([0,1], ratios, color=['#0072B2','#56B4E9'], width=.52, zorder=2)
    for i, ratio in enumerate(ratios):
        ax.text(i, ratio + 2.8, f'{ratio:.2f}%', ha='center', fontweight='bold', fontsize=10)
    ax.axhline(100, color='#6D757D', ls='--', lw=.8)
    ax.set_xticks([0,1], ['Reported image sets\nFP32: 36; 4-bit: 40', 'Matched-image sensitivity\n36 images per condition'])
    ax.set_ylim(0, 114)
    ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel('Normalized LPIPS improvement (%)')
    ax.set_title('(a) 4-bit gradient inversion with CPA + FIA', loc='left', fontweight='bold', pad=12)
    ax.text(.01, .99, r'$100(F-L)/(F-P)$', transform=ax.transAxes, va='top', fontsize=10)

    ax = axes[1]
    style(ax)
    keys = ['gia_fp32', 'gia_4bit', 'uia_fp32']
    labels = ['Gradient\nFP32', 'Gradient\n4-bit observation\nmodel', 'Client update\nFP32']
    percentages = [float(counts[k]['success_fraction']) * 100 for k in keys]
    ax.bar(range(3), percentages, color=['#0072B2','#D55E00','#0072B2'], width=.52, zorder=2)
    for i,k in enumerate(keys):
        ax.text(i, percentages[i] + 3.5, f"{counts[k]['success_count']}/{counts[k]['success_denominator']}",
                ha='center', fontweight='bold', fontsize=10)
    ax.set_xticks(range(3), labels)
    ax.set(ylim=(0,119), yticks=[0,25,50,75,100], ylabel='Images below the LPIPS cutoff (%)')
    ax.set_title('(b) Fixed-cutoff image counts for CPA + FIA', loc='left', fontweight='bold', pad=12)
    ax.text(.5, .975, f'Strict cutoff: LPIPS < {threshold:.7f}', transform=ax.transAxes,
            ha='center', va='top', fontsize=8.5)
    fig.text(.5, .071, 'F: observed-gradient-row FIA reference; P: FP32 CPA + FIA; L: 4-bit CPA + FIA. This is an LPIPS gap measure, not information recovery.',
             ha='center', fontsize=8)
    fig.text(.5, .027, 'Cutoff counts are descriptive. Applying the gradient-derived cutoff to client updates is exploratory; no individual-image significance is implied.',
             ha='center', fontsize=8)
    save(fig, 'fig05_normalized_lpips_and_cutoff_counts')
    write_rows('fig05_data.csv', [dict(panel='normalized_improvement', condition=label, value=float(value), numerator='', denominator='')
               for label,value in zip(['Reported sets: FP32 36 / 4-bit 40','Matched 36'],ratios)] +
               [dict(panel='fixed_cutoff_fraction_percent', condition=label.replace('\n',' '), value=float(p),
                     numerator=counts[k]['success_count'], denominator=counts[k]['success_denominator'])
                for k,label,p in zip(keys,labels,percentages)])
    (OUT / 'fig05_caption.md').write_text(
        '**Descriptive LPIPS normalization and fixed-cutoff image counts.** '
        '(a) The relative improvement of CPA + FIA under the 4-bit per-row subtractive-dither observation model '
        'is defined as 100(F-L)/(F-P), where F is mean LPIPS for FIA on the observed 4-bit gradient rows, '
        'P is the FP32 CPA + FIA mean, and L is the 4-bit CPA + FIA mean. '
        'The reported-set analysis uses F=0.7538226299 over 40 images, P=0.4464729486 over 36 images '
        '(four ground-truth embedding supplements excluded), and L=0.5439403489 over 40 images, giving 68.2878%. '
        'The matched-36 sensitivity recomputes all three quantities on the same 36 images '
        '(F=0.7519503211, P=0.4464729486, L=0.5176888704), giving 76.6870%. '
        'The dashed 100% line denotes the corresponding FP32 reference. This normalization is descriptive, '
        'not an information-theoretic recovery fraction or a universally calibrated signal-retention rate. '
        '(b) The unchanged follow-up rule counts images with LPIPS strictly below 0.570428904891014, '
        'the linear-interpolated fifth percentile of the 40-image observed-gradient-row FIA control under '
        'the 4-bit observation model. This numeric threshold was recorded before applying it to candidates. '
        'Counts are 36/36 for FP32 gradient inversion, 29/40 for 4-bit gradient inversion, '
        'and 79/80 for FP32 client-update inversion. They are descriptive lower-tail counts, '
        'not individual-image significance tests or the |source cosine|>0.9 embedding criterion. '
        'The client-update application transfers a gradient-derived threshold and is exploratory. '
        'The 4-bit client-update condition is not part of this archived fixed-cutoff analysis. '
        'The dated follow-up amendment was fixed after historical results were available; '
        'it is not a retroactive preregistration. These counts must not be mixed with the earlier '
        'precision-specific leave-batch-out rank counts. No error bars or additional tests are inferred.\n', encoding='utf-8')
    print('Created fig05_normalized_lpips_and_cutoff_counts (PNG, PDF, SVG).')


if __name__ == '__main__':
    main()
