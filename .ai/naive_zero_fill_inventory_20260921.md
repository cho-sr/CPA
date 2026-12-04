# Confirmed naive-dequantization and zero-fill results (2026-09-21)

Existing result files and manifests were inspected; no training, reconstruction, metric recomputation, or new experiment was run. This is an inventory of confirmed substantive result families, not an assertion that every pilot artifact in the workspace is listed.

Attack input count is the number of image entries forming the attacked updates (sum over batches), not local-step repetitions or the size of the full dataset. Evaluated image count is the denominator of the reported image-metric means. Cross-family rows are not a controlled comparison. All families listed use VGG16.

PSNR is in dB (higher is better), SSIM higher is better, LPIPS lower is better. Each row uses its archived metric implementation and matching policy; those differ across families. CSV preserves source floating-point values.

## Q1

ImageNet / VGG16, matched 16-image bit sweep. Quantization centers are q*s; no randomized decoding is used in these rows. The randomized experiment directory also contains other arms, which are excluded. FastICA (max 200) plus gradient refinement (4000), then Direct FIA. These are not original-CPA 25000-step results. All five bit arms share the same private-truth SHA256. The 5000 rows are earlier checkpoints of the 25000 trajectories, not independent observations.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| 8-bit center, FIA 25000 | 16 | 16 | 12.056906 | 0.292355 | 0.559406 |
| 8-bit center, FIA 5000 | 16 | 16 | 11.382946 | 0.166010 | 0.567942 |
| 7-bit center, FIA 25000 | 16 | 16 | 11.795458 | 0.276423 | 0.611827 |
| 7-bit center, FIA 5000 | 16 | 16 | 11.081099 | 0.141304 | 0.616844 |
| 6-bit center, FIA 25000 | 16 | 16 | 11.639736 | 0.259638 | 0.696121 |
| 6-bit center, FIA 5000 | 16 | 16 | 10.833013 | 0.121531 | 0.669566 |
| 5-bit center, FIA 25000 | 16 | 16 | 11.552430 | 0.261998 | 0.782630 |
| 5-bit center, FIA 5000 | 16 | 16 | 10.600515 | 0.107671 | 0.763378 |
| 4-bit center, FIA 25000 | 16 | 16 | 11.519656 | 0.292093 | 0.807073 |
| 4-bit center, FIA 5000 | 16 | 16 | 10.416964 | 0.092721 | 0.787376 |

Source files:

- [quantization_aware_cpa/results_private/signed_int8_screen3_repair_B16_T10_20260918/evaluation_final_20260918/results.json](<../quantization_aware_cpa/results_private/signed_int8_screen3_repair_B16_T10_20260918/evaluation_final_20260918/results.json>)
- [quantization_aware_cpa/results_private/signed_int7_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json](<../quantization_aware_cpa/results_private/signed_int7_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json>)
- [quantization_aware_cpa/results_private/signed_int6_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json](<../quantization_aware_cpa/results_private/signed_int6_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json>)
- [quantization_aware_cpa/results_private/signed_int5_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json](<../quantization_aware_cpa/results_private/signed_int5_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json>)
- [quantization_aware_cpa/results_private/signed_int4_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json](<../quantization_aware_cpa/results_private/signed_int4_randomized8_screen3_fia_B16_T10_20260918_sweep/evaluation_recovery_20260918/results.json>)

## Q2

ImageNet / VGG16, one matched B16/T10 observation, frozen convolution and trained FC layers. Original CPA 25000 plus Direct FIA 25000. Per-tensor signed INT4 nearest-even decoding. Pixel-MSE Hungarian matching after reconstruction; all 16 images evaluated. Q2 and Q1 have different separators.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| FP32 reference | 16 | 16 | 12.391145 | 0.346884 | 0.459648 |
| 4-bit naive | 16 | 16 | 11.517332 | 0.284894 | 0.822925 |

Source files:

- [quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10/evaluation/comparison.json](<../quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10/evaluation/comparison.json>)

## Q3

Tiny-ImageNet / VGG16 historical FP32/naive INT4 comparison. Logs show 10 attack batches of 128 inputs; image summaries cover 160 reconstructions (16 per batch). Source-summary entries (1280) must not be reported as the number of image-metric observations.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| FP32 | 1280 | 160 | 22.760592 | 0.183232 | 0.521311 |
| Naive int4 | 1280 | 160 | 22.149713 | 0.141027 | 0.648615 |

Source files:

- [quantized_update_cpa/randomized_dequant_analysis/randomized_summary.csv](<../quantized_update_cpa/randomized_dequant_analysis/randomized_summary.csv>)

## Q4

ImageNet / VGG16 historical 8-bit FedAvg result. Three clients with eight images each (24 total), 20 rounds, final-round attack, FIA 25000. The historical artifact labels the embedding source oracle: source audit identifies ground-truth reordering of recovered embeddings before FIA, not replacement with true embeddings. This protocol differs from Q1-Q3.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| 8-bit naive | 24 | 24 | 12.552693 | 0.333664 | 0.559552 |

Source files:

- [int 8 fedavg/imagenet/vgg16/clients3_rounds20_spc8_seed42/fastica_dequantized_aggregate/direct_fia_oracle/fia_metrics.json](<../int 8 fedavg/imagenet/vgg16/clients3_rounds20_spc8_seed42/fastica_dequantized_aggregate/direct_fia_oracle/fia_metrics.json>)

## S1

ImageNet / VGG16, exactly the same 80 unique dataset indices, five batches of 16, T10. Top-k within the attacked first-FC weight tensor; retained values preserved, discarded values filled with zero, no rescaling. Original CPA 25000 and FIA 25000. Per-image CSV counts and unique indices checked for every retained fraction. The 50% run records numerically lossless compression for these inputs.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| Top-k retain 50%, zero fill | 80 | 80 | 22.287759 | 0.334436 | 0.486383 |
| Top-k retain 30%, zero fill | 80 | 80 | 22.137132 | 0.314084 | 0.509832 |
| Top-k retain 20%, zero fill | 80 | 80 | 21.871998 | 0.290602 | 0.553605 |
| Top-k retain 10%, zero fill | 80 | 80 | 21.530539 | 0.263122 | 0.632326 |

Source files:

- [quantization_aware_cpa/results/cpa_fia_topk50_same80_B16/summary.json](<../quantization_aware_cpa/results/cpa_fia_topk50_same80_B16/summary.json>)
- [quantization_aware_cpa/results/cpa_fia_topk30_same80_B16/summary.json](<../quantization_aware_cpa/results/cpa_fia_topk30_same80_B16/summary.json>)
- [quantization_aware_cpa/results/cpa_fia_topk20_same80_B16/summary.json](<../quantization_aware_cpa/results/cpa_fia_topk20_same80_B16/summary.json>)
- [quantization_aware_cpa/results/cpa_fia_topk10_same80_B16/summary.json](<../quantization_aware_cpa/results/cpa_fia_topk10_same80_B16/summary.json>)

## S2

ImageNet / VGG16, 64 one-image clients per attack batch, three batches. Full-model global Top-k at each client before aggregation. 192 total attack-input entries; image metrics cover 24 images (8 per batch). The matching FP32 control is included. This is not a layerwise experiment.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| FP32 control | 192 | 24 | 12.160619 | 0.303450 | 0.765860 |
| Top-k retain 80%, zero fill | 192 | 24 | 12.159704 | 0.303168 | 0.767156 |
| Top-k retain 50%, zero fill | 192 | 24 | 12.162511 | 0.305156 | 0.768753 |

Source files:

- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep1_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep1_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep0p8_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep0p8_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep0p5_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_client_topk_global_topk_keep0p5_n64_steps10_trials3_fia8_uia/metric_summary.csv>)

## S3

ImageNet / VGG16, 64-image local-update batch, three batches, T10. Dense zero-filled global Top-k observation. 192 total attack-input entries and 24 image-metric entries. This is a separate protocol from S2; do not merge their retention curves.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| Top-k retain 80%, zero fill | 192 | 24 | 12.053472 | 0.275101 | 0.787415 |
| Top-k retain 20%, zero fill | 192 | 24 | 12.074531 | 0.289974 | 0.786859 |
| Top-k retain 10%, zero fill | 192 | 24 | 12.037462 | 0.284131 | 0.791129 |
| Top-k retain 5%, zero fill | 192 | 24 | 12.016695 | 0.275375 | 0.791259 |
| Top-k retain 1%, zero fill | 192 | 24 | 11.985641 | 0.272922 | 0.781099 |

Source files:

- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p8_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p8_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p2_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p2_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p1_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p1_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p05_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p05_n64_steps10_trials3_fia8_uia/metric_summary.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p01_n64_steps10_trials3_fia8_uia/metric_summary.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/01_naive_sparse_cpa_global_topk_keep0p01_n64_steps10_trials3_fia8_uia/metric_summary.csv>)

## S4

ImageNet / VGG16, one attacked client with 24 images in a three-client FedAvg training run (72 training images), round20, T1. All 24 attacked images evaluated. Only manifest desparse_sampler=zero_fill, attack_variant=zero_fill_sparse_baseline included. metric_summary_direct.csv selected; oracle_embedding metrics excluded. The compression fractions have separate round checkpoints, so this inventory does not establish a fixed-checkpoint sweep.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| Top-k retain 80%, zero fill | 24 | 24 | 11.937440 | 0.340091 | 0.782384 |
| Top-k retain 50%, zero fill | 24 | 24 | 11.814170 | 0.322161 | 0.780488 |
| Top-k retain 30%, zero fill | 24 | 24 | 11.694511 | 0.302888 | 0.780847 |

Source files:

- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p8_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p8_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p5_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p5_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv>)
- [sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p3_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv](<../sparsified_update_cpa/outputs_v1/author_runs/imagenet/vgg16/attack/cp_direct/nodef/cora_fedavg_single_client_cpa_cora_obs_zero_fill_keep80_50_30_keep0p3_n24_steps1_trials1_R1_seed1234_m000_uia/metric_summary_direct.csv>)

## Q5-qualified

ImageNet / VGG16, same80 packed INT4 result. Stored integer codes are decoded once without random filling. The encoder uses stochastic per-row 16-level rounding, so keep this separate if the intended restriction is a deterministic quantizer as well as deterministic decoding.

| Setting | Attack inputs | Evaluated images | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|
| 4-bit packed packet deterministic decode | 80 | 80 | 21.830916 | 0.288919 | 0.573202 |

Source files:

- [quantization_aware_cpa/results/m10_cpa_fia_packed4_same80_B16/summary.json](<../quantization_aware_cpa/results/m10_cpa_fia_packed4_same80_B16/summary.json>)

## Excluded / qualification notes

- Names containing naive_desparse or R1 are insufficient: the cora_shared_naive_desparse_r1 and cora_obs_naive_r1_keep10 manifests specify retained_rescaled rather than zero_fill. They are not included as deterministic zero-fill baselines.
- m8_fedavg_naive_cpa_dither4_B16 uses an interval-uniform dither observation, not a transmitted integer-code naive-dequantization baseline, and is excluded.
- Randomized members, randomized means, top-ranked randomized candidates, oracle-embedding image metrics, quantization-aware refinements and non-image cosine statistics are excluded from the core tables.
- Q1 5000-step and 25000-step rows reuse the same 16 images; never sum these as independent images. The five bit rows also reuse the same 16 images. The four S1 rows reuse the same 80 images.
- Some temporary upstream cache directories were inaccessible during file discovery. All source result/manifest files cited in this inventory were readable; no claim of exhaustive cache coverage is made.
