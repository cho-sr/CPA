# Baseline table source audit — 2026-09-20

User request: replace the invented values in `test.tex` with measured results,
remove layerwise rows, and use the FP32/compression baseline attacks rather
than randomized-decoding trial averages (confirmed in this conversation).

This is an audit of archived results and a manuscript edit. No training,
attack, reconstruction, or new evaluation was run. Experimental constraints
and archived measurements were not changed.

## Exact values used

| Setting | Protocol | Evaluated images | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|
| FP32 | A | 160 | 22.76059181690216 | 0.18323244616622106 | 0.5213106673210859 |
| 8-bit naive dequantization | B | 24 | 12.552693009376526 | 0.3336642834668358 | 0.559551939368248 |
| 4-bit naive dequantization | A | 160 | 22.149712884426116 | 0.1410268684499897 | 0.6486153248697519 |
| Global Top-k 80%, zero fill | C | 24 | 12.159703532854715 | 0.3031679078315695 | 0.7671564171711603 |
| Global Top-k 50%, zero fill | C | 24 | 12.162511150042215 | 0.3051564966638883 | 0.7687525103489558 |
| Global Top-k 10%, zero fill | D | 80 | 21.53053867816925 | 0.263121826434508 | 0.6323260389268398 |

Table formatting rounds PSNR to two decimal places and SSIM/LPIPS to three.
These are archived image-metric means, not success rates, best-case images,
or randomized member averages. The table is an inventory of measured results,
not a controlled six-arm comparison.

## Sources and protocol differences

All paths below are relative to the project root.

### A — historical Tiny-ImageNet/VGG16 quantization experiment

- `quantized_update_cpa/randomized_dequant_analysis/randomized_summary.csv`:
  rows `FP32` and `Naive int4`; `psnr_mean`, `ssim_mean`, `lpips_mean`.
  Both rows record 1280 source-summary entries and 160 image-metric entries.
- `quantized_update_cpa/naive_fastica_png_report/metric_summary.csv` repeats
  the same baseline values.
- `exp/tiny_imagenet/vgg16/attack/cp_direct/nodef/01_fp32_update_cpa_uia/128.log`
  records CPA batch size 128, CPA 5000 iterations, and FIA 5000 iterations.
- `exp/tiny_imagenet/vgg16/attack/cp_direct/nodef/01_fp32_update_cpa_uia/graphs_128/final_metrics_by_batch.csv`
  provides the ten FP32 batch means.

The supplied FC-2/single-image description is not the protocol supporting
these measurements and was replaced. Do not substitute newer signed-int4,
rowwise, packed4, or same80 experiments for these historical rows.

### B — ImageNet/VGG16 8-bit FedAvg experiment

- `int 8 fedavg/imagenet/vgg16/clients3_rounds20_spc8_seed42/metric_comparison_graphs/metric_summary.csv`:
  row `Naive dequant`, n=24. The `Randomized R8` row is not used.
- The exact means also occur in
  `int 8 fedavg/imagenet/vgg16/clients3_rounds20_spc8_seed42/fastica_dequantized_aggregate/direct_fia_oracle/fia_metrics.json`,
  under `metrics_summary`. That file records `n_sample=24` and `n_iter_fi=25000`.
- The experiment manifest records three clients, eight samples per client,
  round 20, local batch size 8, local epochs 10, SGD lr=0.001, and signed
  symmetric nearest-rounding int8 quantization.
- This historical FIA artifact uses `embedding_source=oracle`. The matching
  implementation in `int 8 fedavg/fastica_dequantized_aggregate.py`,
  `hungarian_match`, reorders recovered embeddings by ground-truth cosine
  assignment (`matched = recovered[order]`); it does not replace them with
  true embeddings. The pre-FIA assignment policy is another protocol
  distinction and must be retained when describing this historical run.

This row does not share protocol A's images, checkpoint, or attack budget.
It cannot establish an 8-bit versus 4-bit degradation curve with protocol A.

### C — ImageNet/VGG16 full-model client global Top-k

- `sparsified_update_cpa/outputs_v1/png_report/client_topk_n64_steps10_trials3_fia8/png_report_summary.csv`:
  `keep_ratio=0.8` and `0.5`, fields `psnr`, `ssim`, `lpips`.
- Raw image metrics were checked in the respective directories beneath
  `sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/`:
  `01_naive_sparse_cpa_client_topk_global_topk_keep0p8_n64_steps10_trials3_fia8_uia/image_metrics_by_sample.csv`
  and
  `01_naive_sparse_cpa_client_topk_global_topk_keep0p5_n64_steps10_trials3_fia8_uia/image_metrics_by_sample.csv`.
  Each contains 24 rows; their arithmetic means match the report.
- Manifests record 64 one-sample clients per attack batch, three attack
  batches, ten local SGD steps, eight evaluated images per batch, full-model
  global Top-k before uniform aggregation, and zero filling.
- The matching FP32 control (`keep_ratio=1`) is
  PSNR=12.160619457562765, SSIM=0.3034498201062282,
  LPIPS=0.7658600211143494. It is stated in the manuscript text so that
  protocol A's FP32 row is not mistaken for this protocol's control.

The randomized-desparsification ensemble report is a different result and
was deliberately not used for the requested baseline rows.

### D — ImageNet/VGG16 same80 single-client FC1 Top-k

- `quantization_aware_cpa/results/cpa_fia_topk30_20_10_same80_B16/comparison_metrics.csv`:
  `keep_percent=10` row.
- `quantization_aware_cpa/results/cpa_fia_topk10_same80_B16/per_image_metrics.csv`:
  80 individual image metrics; arithmetic means match the comparison CSV.
- `quantization_aware_cpa/results/cpa_fia_topk10_same80_B16/summary.json`
  and `report.md` establish five batches of 16, ten local SGD steps,
  frozen VGG16 convolutional parameters, classifier training, global
  magnitude Top-k within `classifier.0.weight`, and CPA/FIA 25000 each.
- Only the zero-fill baseline is used. The separate random-fill/search
  result is not substituted.

Here “global” refers to the attacked FC1 tensor. It does not mean the
full-model, per-client compression scope of protocol C. The 10% row
therefore cannot be interpreted as the next point in protocol C's curve.

## Associated manuscript corrections

- Deleted all three unperformed layerwise rows and removed layerwise from
  the stated scope and future experiment list, per the user's instruction.
- Replaced the unsupported FC-2 caption and the placeholder-derived cliff
  interpretation. Removed the associated unsupported cliff figure block.
- Used protocol identifiers in the table and updated dependent references.
- The adjacent randomized quantization table uses the same archived CSV:
  `Rand k00` is 11.304873299598693 / 0.1054050661274232 /
  0.7380363021045924. The saved ensemble has members k00–k07 (K=8), not K=10.
  Corrected that member's rounding and the ensemble size in table and text.

Other claims in the manuscript have not been comprehensively audited. In
particular, an image-level success fraction must not automatically be
interpreted as a probability of success per independent restart. No new
success criterion or probability estimate is established by this edit.

No LaTeX compiler (`pdflatex` or `latexmk`) was available on PATH at the
time of this edit; validation covers sources, numeric transcription,
table structure, and references rather than a compiled PDF.
