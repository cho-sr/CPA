from __future__ import annotations

"""Run the registered B=2, E=3 FC1 INT4 scale comparison once."""

import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantized_update_cpa import cell_utils
from quantization_aware_cpa.qacpa import fc_replay, signed_baseline, upstream_naive
from quantization_aware_cpa.qacpa.full_update_pipeline import load_starting_vgg16
from quantization_aware_cpa.qacpa.signed_baseline_observation import (
    CHECKPOINT_SHA, FC_SHAPES, digest,
)


OUT = Path(__file__).resolve().parent
TRUTH_PATH = (ROOT / "quantization_aware_cpa/results_private/signed_int4_baseline_B16_T10"
              / "observation/evaluation_truth.pt")
CHECKPOINT = Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth"
ATTACK_LAYER = "classifier.0.weight"
SEED = 42
STEPS = 3
LR = 0.001
ARM_NAMES = ("fp32", "int4_per_tensor", "int4_per_channel")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def tensor_error_stats(reference: torch.Tensor, decoded: torch.Tensor) -> dict:
    if reference.shape != decoded.shape or not torch.isfinite(reference).all() or not torch.isfinite(decoded).all():
        raise ValueError("nonfinite or shape-mismatched tensor in quantization statistics")
    a = reference.reshape(-1)
    b = decoded.reshape(-1)
    error_sq = norm_a_sq = norm_b_sq = dot = 0.0
    maximum = 0.0
    for start in range(0, a.numel(), 1_000_000):
        x = a[start:start + 1_000_000].double()
        y = b[start:start + 1_000_000].double()
        delta = y - x
        error_sq += float(delta.square().sum())
        norm_a_sq += float(x.square().sum())
        norm_b_sq += float(y.square().sum())
        dot += float((x * y).sum())
        maximum = max(maximum, float(delta.abs().max()))
    if norm_a_sq == 0.0:
        raise ValueError("FC1 update has zero norm")
    return {
        "relative_l2_error": math.sqrt(error_sq / norm_a_sq),
        "cosine_similarity": dot / math.sqrt(norm_a_sq * norm_b_sq) if norm_b_sq else None,
        "max_absolute_error": maximum,
    }


def quantize_per_channel(update: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if update.device.type != "cpu" or update.dtype != torch.float32 or update.ndim != 2:
        raise ValueError("per-channel quantization requires a CPU FP32 matrix")
    absmax = update.abs().amax(dim=1)
    scales = torch.where(absmax == 0, torch.ones_like(absmax), absmax / 7.0)
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("invalid per-channel scale")
    codes = torch.round(update / scales[:, None]).clamp(-7, 7).to(torch.int8)
    decoded = codes.to(torch.float32) * scales[:, None]
    if not bool(torch.isfinite(decoded).all()):
        raise ValueError("nonfinite per-channel decoded update")
    return codes.contiguous(), scales.contiguous(), decoded.contiguous()


def quantiles(values: torch.Tensor) -> dict:
    values = values.detach().cpu().double().reshape(-1)
    qs = torch.tensor([0, .01, .05, .25, .50, .75, .95, .99, 1], dtype=torch.float64)
    result = torch.quantile(values, qs).tolist()
    return {f"p{int(q * 100):02d}": float(value) for q, value in zip(qs.tolist(), result)}


def top_singular_values(matrix: torch.Tensor) -> list[float]:
    device = torch.device("cuda")
    values = torch.linalg.svdvals(matrix.to(device=device, dtype=torch.float32))
    torch.cuda.synchronize(device)
    result = values[:3].detach().cpu().double().tolist()
    del values
    torch.cuda.empty_cache()
    if len(result) != 3 or any(not math.isfinite(float(v)) for v in result):
        raise ValueError("top-three singular value diagnostic failed")
    return [float(v) for v in result]


def compute_training_updates() -> tuple[dict[str, torch.Tensor], dict]:
    """Sender-side local training; no truth object is passed into either attack."""
    signed_baseline.configure()
    signed_baseline.verify_checkpoint(CHECKPOINT)
    payload = torch.load(TRUTH_PATH, map_location="cpu", weights_only=True)
    if set(payload) != {"x", "labels", "z"}:
        raise ValueError("unexpected evaluation_truth fields")
    images = payload["x"][:2].contiguous()
    labels = payload["labels"][:2].to(torch.long).contiguous()
    saved_z = payload["z"][:2].contiguous()
    if (tuple(images.shape) != (2, 3, 224, 224) or tuple(labels.shape) != (2,)
            or tuple(saved_z.shape) != (2, 25088)
            or not all(bool(torch.isfinite(v).all()) for v in (images, saved_z))
            or bool(((labels < 0) | (labels >= 1000)).any())):
        raise ValueError("invalid fixed two-image training/evaluation source")

    model = load_starting_vgg16(CHECKPOINT, torch.device("cuda"))
    model.eval()
    model.features.requires_grad_(False)
    model.classifier.requires_grad_(True)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p != 0:
            raise ValueError("dropout must be disabled")

    x = images.to("cuda")
    y = labels.to("cuda")
    with torch.no_grad():
        features = torch.flatten(model.avgpool(model.features(x)), 1).contiguous()
    if tuple(features.shape) != (2, 25088) or not bool(torch.isfinite(features).all()):
        raise ValueError("invalid frozen VGG feature matrix")
    feature_max_abs_difference = float((features.detach().cpu() - saved_z).abs().max())

    initial = {name: parameter.detach().cpu().clone()
               for name, parameter in model.classifier.named_parameters()}
    ordinary = copy.deepcopy(model.classifier).train(False)
    optimizer = torch.optim.SGD(ordinary.parameters(), lr=LR, momentum=0.0,
                                weight_decay=0.0, foreach=False)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(ordinary(features.detach()), y, reduction="mean")
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite local SGD loss")
        loss.backward()
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in ordinary.parameters()):
            raise ValueError("missing or nonfinite local SGD gradient")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    ordinary_updates = {
        "classifier." + name: (parameter.detach().cpu() - initial[name]).contiguous()
        for name, parameter in ordinary.named_parameters()
    }

    replay_model = copy.deepcopy(model.classifier).train(False)
    replay_updates = fc_replay.fc_sgd_updates(
        replay_model, features.detach(), y, steps=STEPS, lr=LR,
        create_graph=False, checkpoint_forward=False,
    )
    if set(ordinary_updates) != set(replay_updates):
        raise ValueError("ordinary SGD and FC replay parameter sets differ")
    comparisons = {
        name: {
            "torch_equal": bool(torch.equal(ordinary_updates[name], replay_updates[name].cpu())),
            "shape": list(ordinary_updates[name].shape),
            "max_abs_difference": float((ordinary_updates[name] - replay_updates[name].cpu()).abs().max()),
        }
        for name in sorted(ordinary_updates)
    }
    if not all(item["torch_equal"] for item in comparisons.values()):
        raise ValueError("FC replay differs from ordinary 3-step SGD")
    if set(ordinary_updates) != set(FC_SHAPES) or any(
            tuple(ordinary_updates[name].shape) != FC_SHAPES[name] for name in FC_SHAPES):
        raise ValueError("local training did not produce all six registered FC updates")

    metadata = {
        "training": {"optimizer": "SGD", "lr": LR, "momentum": 0.0,
                     "weight_decay": 0.0, "foreach": False, "reduction": "mean",
                     "batch_size": 2, "epoch": 3, "steps": STEPS, "seed": SEED,
                     "conv_frozen": True, "all_six_fc_parameters_trainable": True,
                     "dropout": 0.0, "model_eval": True,
                     "delta_convention": "theta_after_step3_minus_theta_start"},
        "truth_file_sha256": digest(TRUTH_PATH),
        "feature_source": "flatten(avgpool(features(x))), no_grad",
        "saved_feature_max_abs_difference": feature_max_abs_difference,
        "training_losses": losses,
        "ordinary_vs_fc_replay": comparisons,
        "all_six_updates_torch_equal": True,
    }
    del payload, images, labels, saved_z, x, y, features, model, ordinary, replay_model, optimizer
    torch.cuda.empty_cache()
    return ordinary_updates, metadata


def make_update_stats(updates: dict[str, torch.Tensor]) -> tuple[dict, dict[str, torch.Tensor]]:
    G = updates[ATTACK_LAYER].detach().cpu().to(torch.float32).contiguous()
    if tuple(G.shape) != FC_SHAPES[ATTACK_LAYER] or not bool(torch.isfinite(G).all()):
        raise ValueError("invalid FC1 weight update")
    q_pt, s_pt = cell_utils.encode(G)
    G_pt = cell_utils.dequantize(q_pt, s_pt)
    q_pc, s_pc, G_pc = quantize_per_channel(G)
    if q_pt.dtype != torch.int8 or q_pc.dtype != torch.int8:
        raise ValueError("INT4 code dtype mismatch")

    ratios = s_pc.double() / s_pt.double()
    stats = {
        "layer": ATTACK_LAYER, "shape": list(G.shape), "numel": G.numel(),
        "original_update": {"l2_norm": float(torch.linalg.vector_norm(G.double())),
                            "max_abs": float(G.abs().max()),
                            "nonzero_fraction": float(G.ne(0).double().mean())},
        "per_tensor": {"scale": float(s_pt), "scale_count": 1, "scale_bytes_fp32": 4,
                       "nonzero_code_fraction": float(q_pt.ne(0).double().mean()),
                       **tensor_error_stats(G, G_pt)},
        "per_channel": {"scale_count": int(s_pc.numel()), "scale_bytes_fp32": int(s_pc.numel() * 4),
                        "zero_scale_rows": int(s_pc.eq(0).sum()),
                        "zero_absmax_rows_using_scale_one_convention": int(G.abs().amax(dim=1).eq(0).sum()),
                        "scale_quantiles": quantiles(s_pc),
                        "scale_ratio_to_per_tensor_quantiles": quantiles(ratios),
                        "nonzero_code_fraction": float(q_pc.ne(0).double().mean()),
                        **tensor_error_stats(G, G_pc)},
        "top_three_singular_values": {
            "method": "torch.linalg.svdvals FP32 CUDA (top 3; exact SVD routine)",
            "fp32": top_singular_values(G),
            "per_tensor": top_singular_values(G_pt),
            "per_channel": top_singular_values(G_pc),
        },
        "quantization": {"scheme": "symmetric signed INT4", "code_min": -7, "code_max": 7,
                         "rounding": "torch.round nearest-even", "dequantization": "FP32 code * scale",
                         "device": "CPU FP32", "per_channel_axis": 0,
                         "zero_row_scale": 1.0},
    }
    inputs = {"fp32": G, "int4_per_tensor": G_pt, "int4_per_channel": G_pc}
    return stats, inputs


def run_arm(name: str, Y: torch.Tensor, update_sha: str) -> dict:
    arm_dir = OUT / name
    if arm_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing arm: {arm_dir}")
    arm_dir.mkdir()
    signed_baseline.configure()
    source_before = upstream_naive.source_hashes()
    input_hash = upstream_naive._tensor_hash(Y)
    started = time.perf_counter()
    print(f"ARM {name}: CPA start; input_sha256={input_hash}", flush=True)
    cpa = upstream_naive.run_upstream_cpa(
        Y_hat=Y, n_components=2, device="cuda", config=copy.deepcopy(signed_baseline.CPA_CONFIG),
        output_dir=arm_dir / "cpa", seed=SEED,
    )
    S_hat = cpa.pop("S_hat").detach().cpu().contiguous()
    target_z = S_hat.abs().contiguous()
    if tuple(S_hat.shape) != (2, 25088) or not bool(torch.isfinite(S_hat).all()):
        raise ValueError(f"{name}: invalid CPA sources")
    torch.save({"S_hat": S_hat, "target_z": target_z,
                "input_update_sha256": input_hash, "source_hashes": source_before},
               arm_dir / "sources.pt")
    cpa_elapsed = float(cpa["wall_time_sec"])
    write_json(arm_dir / "cpa_result.json", jsonable(cpa))
    del Y
    torch.cuda.empty_cache()

    print(f"ARM {name}: FIA start; abs(S_hat) input_sha256={upstream_naive._tensor_hash(target_z)}", flush=True)
    fia = upstream_naive.run_upstream_fia(
        target_z=target_z, device="cuda", config=copy.deepcopy(signed_baseline.FIA_CONFIG),
        output_dir=arm_dir / "fia", seed=SEED,
    )
    pixels = fia.pop("rec").detach().cpu().contiguous()
    if (tuple(pixels.shape) != (2, 3, 224, 224) or not bool(torch.isfinite(pixels).all())
            or bool(((pixels < 0) | (pixels > 1)).any())):
        raise ValueError(f"{name}: invalid final FIA pixels")
    torch.save({"pixels": pixels, "source_sha256": digest(arm_dir / "sources.pt")},
               arm_dir / "candidate.pt")
    fia_elapsed = float(fia["wall_time_sec"])
    write_json(arm_dir / "fia_result.json", jsonable(fia))
    if source_before != upstream_naive.source_hashes():
        raise RuntimeError("official CPA/upstream source hashes changed during arm")
    result = {
        "status": "COMPLETED", "arm": name, "seed": SEED,
        "input_update_sha256": input_hash,
        "original_fc1_update_sha256": update_sha,
        "sources_sha256": digest(arm_dir / "sources.pt"),
        "candidate_sha256": digest(arm_dir / "candidate.pt"),
        "cpa_iterations": 25000, "fia_iterations": 25000,
        "cpa_last_logged_iteration": cpa["log"][-1]["iter"],
        "fia_last_logged_iteration": fia["log"][-1]["iter"],
        "cpa_wall_seconds": cpa_elapsed, "fia_wall_seconds": fia_elapsed,
        "wall_seconds": time.perf_counter() - started,
        "source_hashes_before": source_before,
        "source_hashes_after": upstream_naive.source_hashes(),
        "selection": "final iteration only; no oracle selection or early stop",
        "attack_image_inputs": False, "attack_labels_used": False,
        "runtime": signed_baseline.runtime(), "completed_at_utc": now(),
    }
    write_json(arm_dir / "result.json", result)
    print(f"ARM {name}: completed CPA={cpa_elapsed:.1f}s FIA={fia_elapsed:.1f}s total={result['wall_seconds']:.1f}s",
          flush=True)
    return result


def evaluate_all(arm_results: dict[str, dict], stats: dict) -> dict:
    """Read original images only after all three final candidates exist."""
    from quantization_aware_cpa.qacpa.full_update_evaluation import evaluate_candidate
    from quantization_aware_cpa.qacpa.report_full_update_iterations import _make_lpips_metric
    from quantization_aware_cpa.qacpa.signed_baseline_evaluation import embedding_evaluation

    payload = torch.load(TRUTH_PATH, map_location="cpu", weights_only=True)
    evaluation_truth = {"x": payload["x"][:2].contiguous()}
    evaluation_path = OUT / "evaluation_truth_B2_private.pt"
    torch.save(evaluation_truth, evaluation_path)
    original = evaluation_truth["x"].float()
    mean = original.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)
    std = original.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
    original_pixels = (original * std + mean).clamp(0, 1)
    truth_z = payload["z"][:2].float().contiguous()
    del payload

    metric, lpips_provenance = _make_lpips_metric()
    arm_comparisons = {}
    candidate_pixels = {}
    for name in ARM_NAMES:
        arm_dir = OUT / name
        if not (arm_dir / "result.json").is_file():
            raise RuntimeError("offline evaluation requested before all three arms completed")
        result_on_disk = json.loads((arm_dir / "result.json").read_text(encoding="utf-8"))
        if result_on_disk.get("status") != "COMPLETED":
            raise RuntimeError(f"arm is incomplete: {name}")
        image_metrics = evaluate_candidate(arm_dir / "candidate.pt", evaluation_path, include_labels=False)
        cand = torch.load(arm_dir / "candidate.pt", map_location="cpu", weights_only=True)["pixels"].float()
        sources = torch.load(arm_dir / "sources.pt", map_location="cpu", weights_only=True)
        lpips_values = []
        for pair in image_metrics["per_image"]:
            i, j = pair["candidate_index"], pair["truth_index"]
            metric.reset()
            value = metric((cand[i:i+1] - .5) * 2, (original_pixels[j:j+1] - .5) * 2)
            if value.numel() != 1 or not bool(torch.isfinite(value)):
                raise ValueError(f"nonfinite LPIPS for {name} pair {i}->{j}")
            pair["lpips"] = float(value)
            lpips_values.append(float(value))
        image_metrics["mean_lpips"] = sum(lpips_values) / len(lpips_values)
        image_metrics["lpips_definition"] = "TorchMetrics VGG LPIPS; [0,1] mapped to [-1,1]; pixel-MSE Hungarian pairs"
        embedding = embedding_evaluation(sources["target_z"], truth_z)
        arm_comparisons[name] = {
            "image_metrics": image_metrics,
            "embedding_cosine": embedding,
            "candidate_sha256": result_on_disk["candidate_sha256"],
            "sources_sha256": result_on_disk["sources_sha256"],
        }
        candidate_pixels[name] = cand
        write_json(arm_dir / "result.json", {**result_on_disk,
                   "offline_evaluation": {"pixel_mse_hungarian_once": True,
                                          "mean_psnr_db": image_metrics["mean_psnr_db"],
                                          "mean_ssim": image_metrics["mean_ssim"],
                                          "mean_lpips": image_metrics["mean_lpips"],
                                          "mean_embedding_cosine": embedding["mean_cosine"]}})

    # Arrange each candidate by the single declared pixel-MSE Hungarian match.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    display_names = (("Original", None), ("FP32", "fp32"),
                     ("INT4 per-tensor", "int4_per_tensor"),
                     ("INT4 per-channel", "int4_per_channel"))
    for row in range(2):
        for col, (title, arm) in enumerate(display_names):
            ax = axes[row, col]
            if arm is None:
                image = original_pixels[row]
                candidate_label = ""
            else:
                pairs = arm_comparisons[arm]["image_metrics"]["per_image"]
                pair = next(item for item in pairs if item["truth_index"] == row)
                image = candidate_pixels[arm][pair["candidate_index"]]
                candidate_label = f" (candidate {pair['candidate_index']})"
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
            ax.set_title(f"{title}{candidate_label}" if row == 0 else title, fontsize=9)
            ax.axis("off")
    fig.suptitle("CPA → FIA reconstruction; original pairing by pixel-MSE Hungarian match", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)

    deltas = {}
    base = arm_comparisons["fp32"]
    for name in ARM_NAMES[1:]:
        current = arm_comparisons[name]
        deltas[name + "_minus_fp32"] = {
            key: current["image_metrics"][key] - base["image_metrics"][key]
            for key in ("mean_psnr_db", "mean_ssim", "mean_lpips", "mean_mse")
        }
        deltas[name + "_minus_fp32"]["mean_embedding_cosine"] = (
            current["embedding_cosine"]["mean_cosine"] - base["embedding_cosine"]["mean_cosine"]
        )
    comparison = {
        "status": "COMPLETED", "arms": arm_comparisons, "deltas_vs_fp32": deltas,
        "update_statistics": stats, "lpips_provenance": lpips_provenance,
        "matching": {"image_metrics": "pixel-MSE Hungarian 2x2 once per arm; same pairs for PSNR/SSIM/LPIPS",
                      "embedding": "absolute CPA sources vs original saved z; Hungarian max cosine, offline only"},
        "sample_size": {"images": 2, "seed": 1, "statistical_claim": "descriptive only; no generalization"},
        "success_threshold": None, "candidate_selection": "none; final iteration only",
        "evaluation_truth_sha256": digest(evaluation_path),
        "completed_at_utc": now(),
    }
    write_json(OUT / "comparison.json", comparison)

    lines = ["# INT4 per-tensor / per-channel FC1 비교 (B=2, SGD 3 steps)", "",
             "세 arm 모두 VGG16 IMAGENET1K_V1에서 Conv를 고정하고 FC 6개 텐서를 SGD로 3 step 학습했습니다. "
             "공식 CPA 25,000회 뒤 abs(S_hat)를 Direct FIA에 넣어 25,000회 실행했습니다.", "",
             "| Arm | FC1 update 상대 L2 | update cosine | PSNR (dB) | SSIM | VGG LPIPS | 임베딩 cosine |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    error_by_arm = {"fp32": {"relative_l2_error": 0.0, "cosine_similarity": 1.0}}
    error_by_arm["int4_per_tensor"] = stats["per_tensor"]
    error_by_arm["int4_per_channel"] = stats["per_channel"]
    for name in ARM_NAMES:
        item = arm_comparisons[name]
        image = item["image_metrics"]
        error = error_by_arm[name]
        lines.append(f"| {name} | {error['relative_l2_error']:.6g} | {error['cosine_similarity']:.6g} | "
                     f"{image['mean_psnr_db']:.5f} | {image['mean_ssim']:.6f} | {image['mean_lpips']:.6f} | "
                     f"{item['embedding_cosine']['mean_cosine']:.6f} |")
    lines += ["", "[FACT] Per-tensor scale은 1개(4 B), per-channel scale은 4,096개(16,384 B)입니다.",
              "[FACT] 그림은 원본 이미지별 pixel-MSE Hungarian 대응을 사용합니다. 공격 최적화에는 원본 이미지·label을 전달하지 않았습니다.",
              "[LIMIT] 이미지 2장과 seed 1개에 대한 서술 비교입니다. 유의성, 성공 기준, 일반화 또는 방법 전체의 우위를 주장하지 않습니다.",
              "[LIMIT] INT4 arm은 FC1 weight update만 양자화했습니다. 나머지 다섯 FC update는 CPA 입력으로 사용하지 않았습니다.",
              "", "비교 수치와 전체 매칭은 `comparison.json`, 그림은 `comparison.png`에 있습니다."]
    (OUT / "summary_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if OUT.exists():
        existing = {path.resolve() for path in OUT.iterdir()}
        if existing != {Path(__file__).resolve()}:
            raise FileExistsError(f"Refusing to overwrite existing task output: {OUT}")
    if not TRUTH_PATH.is_file() or not CHECKPOINT.is_file():
        raise FileNotFoundError("fixed input truth or checkpoint is missing")
    signed_baseline.verify_checkpoint(CHECKPOINT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        raise RuntimeError(f"less than 8 GiB free CUDA memory: {free}")

    if not OUT.exists():
        OUT.mkdir(parents=False, exist_ok=False)
    with (OUT / ".run.lock").open("x", encoding="utf-8") as lock:
        lock.write(json.dumps({"pid": os.getpid(), "started_at_utc": now()}))
    source_before = upstream_naive.source_hashes()
    own_source_hashes = {
        str(path.relative_to(ROOT)): file_sha(path)
        for path in (Path(__file__).resolve(),
                     ROOT / "quantization_aware_cpa/qacpa/signed_baseline.py",
                     ROOT / "quantization_aware_cpa/qacpa/upstream_naive.py",
                     ROOT / "quantization_aware_cpa/qacpa/fc_replay.py",
                     ROOT / "quantized_update_cpa/cell_utils.py",
                     ROOT / "quantization_aware_cpa/qacpa/signed_baseline_observation.py",
                     ROOT / "quantization_aware_cpa/qacpa/full_update_pipeline.py",
                     ROOT / "quantization_aware_cpa/qacpa/full_update_replay.py")
    }
    manifest = {
        "task_id": "CPA_INT4_PERTENSOR_VS_PERCHANNEL_B2_E3_20261012",
        "plan_version": 1, "status": "RUNNING", "started_at_utc": now(),
        "execution_authorization": "Explicit current-user instruction in this session; direct execution override for this exact handoff.",
        "executor_role": "CODEX_EXECUTOR", "actual_runtime_model": "GPT-6-based Codex per current session; not verified as the separate Luna CLI",
        "actual_reasoning_effort": "UNKNOWN; not exposed in current session metadata",
        "inputs": {"evaluation_truth": str(TRUTH_PATH), "evaluation_truth_sha256": digest(TRUTH_PATH),
                   "checkpoint": str(CHECKPOINT), "checkpoint_sha256": file_sha(CHECKPOINT)},
        "checkpoint_expected_sha256": CHECKPOINT_SHA,
        "official_upstream_source_hashes_before": source_before,
        "local_implementation_hashes": own_source_hashes,
        "scientific_conditions": {
            "model": "VGG16 IMAGENET1K_V1", "conv_frozen": True,
            "trainable": "all six FC parameters", "dropout": 0.0, "model_eval": True,
            "training_images": [0, 1], "batch_size": 2, "epoch": 3, "steps": 3,
            "optimizer": {"name": "SGD", "lr": LR, "momentum": 0.0,
                          "weight_decay": 0.0, "foreach": False, "loss": "mean cross-entropy"},
            "seed": SEED, "attacked_parameter": {"name": ATTACK_LAYER, "shape": [4096, 25088]},
            "quantization": {"scheme": "symmetric signed INT4", "codes": [-7, 7],
                             "rounding": "nearest-even", "per_tensor_scale_count": 1,
                             "per_channel_scale_count": 4096, "per_channel_axis": "output row"},
            "arms": list(ARM_NAMES),
            "cpa": {**signed_baseline.CPA_CONFIG, "n_components": 2, "seed": SEED},
            "fia": {**signed_baseline.FIA_CONFIG, "seed": SEED, "target": "abs(S_hat)"},
            "original_image_evaluation": "after all three arms complete; no attack input",
        },
        "runtime_before": signed_baseline.runtime(),
        "initial_cuda_free_bytes": int(free), "initial_cuda_total_bytes": int(total),
        "output_directory": str(OUT),
    }
    write_json(OUT / "run_manifest.json", manifest)
    try:
        print("Training the fixed two-image local update and checking FC replay...", flush=True)
        updates, training_metadata = compute_training_updates()
        fc1_hash = upstream_naive._tensor_hash(updates[ATTACK_LAYER])
        write_json(OUT / "training_validation.json", training_metadata)
        stats, inputs = make_update_stats(updates)
        write_json(OUT / "update_stats.json", stats)

        arm_results = {}
        first_arm_runtime = None
        overall_started = time.perf_counter()
        for name in ARM_NAMES:
            if upstream_naive.source_hashes() != source_before:
                raise RuntimeError("upstream sources changed before an arm")
            arm_result = run_arm(name, inputs[name], fc1_hash)
            arm_results[name] = arm_result
            if first_arm_runtime is None:
                first_arm_runtime = arm_result["wall_seconds"]
                manifest["first_arm_runtime_seconds"] = first_arm_runtime
                manifest["initial_total_runtime_estimate_seconds"] = first_arm_runtime * len(ARM_NAMES)
            manifest["completed_arms"] = arm_results
            manifest["status"] = "ARMS_RUNNING" if len(arm_results) < 3 else "ARMS_COMPLETED"
            write_json(OUT / "run_manifest.json", manifest)

        if upstream_naive.source_hashes() != source_before:
            raise RuntimeError("official CPA/upstream source hashes changed after all arms")
        print("All three arms completed; starting offline image and embedding evaluation...", flush=True)
        comparison = evaluate_all(arm_results, stats)
        manifest["status"] = "COMPLETED"
        manifest["official_upstream_source_hashes_after"] = upstream_naive.source_hashes()
        manifest["source_hashes_unchanged"] = manifest["official_upstream_source_hashes_after"] == source_before
        manifest["completed_at_utc"] = now()
        manifest["total_arm_runtime_seconds"] = sum(x["wall_seconds"] for x in arm_results.values())
        manifest["pipeline_runtime_seconds"] = time.perf_counter() - overall_started
        manifest["comparison_status"] = comparison["status"]
        manifest["runtime_after"] = signed_baseline.runtime()
        write_json(OUT / "run_manifest.json", manifest)
        print(f"COMPLETED: {OUT / 'summary_ko.md'}", flush=True)
        return 0
    except BaseException as error:
        manifest["status"] = "FAILED"
        manifest["failed_at_utc"] = now()
        manifest["failure"] = {"type": type(error).__name__, "message": str(error),
                                "traceback": traceback.format_exc()}
        try:
            manifest["official_upstream_source_hashes_after_failure"] = upstream_naive.source_hashes()
            manifest["source_hashes_unchanged_at_failure"] = (
                manifest["official_upstream_source_hashes_after_failure"] == source_before)
        except Exception as hash_error:
            manifest["source_hash_check_error"] = str(hash_error)
        write_json(OUT / "run_manifest.json", manifest)
        write_json(OUT / "failure.json", manifest["failure"])
        print(f"FAILED: {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
