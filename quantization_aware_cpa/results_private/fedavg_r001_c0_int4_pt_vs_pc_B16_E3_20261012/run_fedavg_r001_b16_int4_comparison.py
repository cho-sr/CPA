from __future__ import annotations

"""Execute the registered FedAvg round-001 client-0 B16 INT4 comparison."""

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
BASE_CANDIDATES = list(Path("C:/Users").glob(
    "*/Desktop/fedavg_cora_transfer_20261006/fedavg_cora_transfer_20261006"))
if len(BASE_CANDIDATES) != 1:
    raise RuntimeError(f"Expected one FedAvg base directory, found {len(BASE_CANDIDATES)}")
BASE = BASE_CANDIDATES[0]
CHECKPOINT = BASE / "imagenet-fedavg/runs/imagenet_pretrained_full_reset_fc_E5_R20/rounds/round_001.pt"
INPUTS = ROOT / "quantization_aware_cpa/results/m6_uia_fp32_B16_fia/batch00/inputs.pt"
TRUTH = BASE / "imagenet-fedavg/runs/cora_full_r1357_c3_b16_bits84_c100_full25k/private/round001/client00/truth.pt"
OUT = Path(__file__).resolve().parent
HANDOFF = ROOT / ".ai/execution-handoffs/CPA_FEDAVG_R001_C0_INT4_PT_VS_PC_B16_E3_20261012_v1.md"

EXPECTED_CHECKPOINT_SHA = "0a1e344b0835884dd450a48bb7db3439262b6c3f1ffa2d4e387a07143a3defad"
EXPECTED_INPUT_SHA = "24995487511a3e9d8d4665fdcd704f7a0f792249a9ba79880638d13bc4740141"
ATTACK_LAYER = "classifier.0.weight"
SEED = 42
BATCH_SIZE = 16
STEPS = 3
LR = 0.001
ARM_NAMES = ("fp32", "int4_per_tensor", "int4_per_channel")
QUANTILES = (0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantized_update_cpa import cell_utils
from quantization_aware_cpa.qacpa import fc_replay, signed_baseline, upstream_naive
from quantization_aware_cpa.qacpa.signed_baseline_observation import digest


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(value: torch.Tensor) -> str:
    return upstream_naive._tensor_hash(value)


def runtime() -> dict:
    import numpy
    import torchvision
    return {
        "python": sys.version, "torch": str(torch.__version__),
        "numpy": str(numpy.__version__), "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_peak_allocated": torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
        "cuda_peak_reserved": torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
    }


def validate_checkpoint_and_inputs():
    if file_sha(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA:
        raise ValueError("round_001 global checkpoint SHA256 mismatch")
    if file_sha(INPUTS) != EXPECTED_INPUT_SHA:
        raise ValueError("fixed batch00 inputs SHA256 mismatch")
    if not TRUTH.is_file():
        raise FileNotFoundError(TRUTH)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    if (checkpoint.get("round") != 1 or checkpoint.get("config", {}).get("smoke")
            or checkpoint.get("config", {}).get("trainable_scope") != "all"
            or len(checkpoint.get("client_counts", [])) != 3):
        raise ValueError("checkpoint failed round-001 three-client full-model checks")
    from torchvision.models import vgg16
    model = vgg16(weights=None)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    if tuple(model.classifier[0].weight.shape) != (4096, 25088):
        raise ValueError("unexpected FC1 shape")

    payload = torch.load(INPUTS, map_location="cpu", weights_only=True)
    truth = torch.load(TRUTH, map_location="cpu", weights_only=True)
    x, metadata = payload.get("x"), payload.get("metadata")
    if (not isinstance(x, torch.Tensor) or x.dtype != torch.float32
            or tuple(x.shape) != (BATCH_SIZE, 3, 224, 224)
            or not bool(torch.isfinite(x).all()) or not isinstance(metadata, list)
            or len(metadata) != BATCH_SIZE):
        raise ValueError("fixed client-0 batch00 must be finite FP32 [16,3,224,224]")
    labels = []
    for index, row in enumerate(metadata):
        if (int(row.get("batch_index", -1)), int(row.get("source_index", -1)),
                int(row.get("global_index", -1))) != (0, index, index):
            raise ValueError(f"input order/client batch mismatch at row {index}")
        label = int(row["label"])
        if not 0 <= label < 1000:
            raise ValueError(f"invalid ImageNet label at row {index}")
        labels.append(label)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    if "x" not in truth or truth["x"].shape != x.shape or not torch.equal(truth["x"], x):
        raise ValueError("CoRA round001/client00 original input differs from the registered batch")
    if "labels" in truth and not torch.equal(truth["labels"].to(torch.long), labels_tensor):
        raise ValueError("registered labels differ from client00 truth labels")
    return model, payload, labels_tensor, checkpoint


class Round001FeatureAdapter(torch.nn.Module):
    """CoRA RoundFeatureModel behavior backed by the round_001 VGG features."""
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.features = model.features
        self.avgpool = model.avgpool
        self.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor, return_z: bool = False):
        if not return_z:
            raise ValueError("round_001 feature adapter requires return_z=True")
        conv = self.features(x)
        size = self.avgpool.output_size
        size = (size, size) if isinstance(size, int) else tuple(size)
        pooled = conv if tuple(conv.shape[-2:]) == size else self.avgpool(conv)
        return None, pooled.flatten(1)


def module_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def compute_training_updates(model: torch.nn.Module, payload: dict,
                             labels: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict]:
    """Round-001 client-local FC SGD; inputs/labels never enter the attacks."""
    model.eval()
    relu_modules = [module for module in model.modules() if isinstance(module, torch.nn.ReLU)]
    for module in relu_modules:
        module.inplace = False
    if any(module.inplace for module in relu_modules):
        raise ValueError("all round_001 VGG ReLU modules must be out-of-place")
    model.features.requires_grad_(False)
    model.classifier.requires_grad_(True)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.training:
            raise ValueError("VGG dropout modules must be in eval mode")
    device = torch.device("cuda")
    x = payload["x"].to(device)
    y = labels.to(device)
    with torch.no_grad():
        features = torch.flatten(model.avgpool(model.features(x)), 1).contiguous()
    if tuple(features.shape) != (BATCH_SIZE, 25088) or not bool(torch.isfinite(features).all()):
        raise ValueError("invalid round_001 frozen convolution features")

    feature_adapter = Round001FeatureAdapter(model).to(device).eval()
    with torch.no_grad():
        _, adapter_features = feature_adapter(x, return_z=True)
    if adapter_features.shape != features.shape or not torch.equal(adapter_features, features):
        max_diff = float((adapter_features - features).abs().max())
        if max_diff != 0:
            raise ValueError(f"RoundFeatureModel-equivalent adapter changed features: {max_diff}")
    truth_z = features.detach().cpu().contiguous()

    initial = {name: parameter.detach().cpu().clone()
               for name, parameter in model.classifier.named_parameters()}
    # Only the frozen feature extractor needs to remain on CUDA for later FIA.
    model.classifier.to("cpu")
    torch.cuda.empty_cache()
    ordinary = copy.deepcopy(model.classifier).to(device).eval()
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

    replay_model = copy.deepcopy(model.classifier).to(device).eval()
    replay_updates = fc_replay.fc_sgd_updates(
        replay_model, features.detach(), y, steps=STEPS, lr=LR,
        create_graph=False, checkpoint_forward=False,
    )
    if set(ordinary_updates) != set(replay_updates):
        raise ValueError("ordinary SGD and registered FC replay parameter sets differ")
    comparisons = {
        name: {
            "torch_equal": bool(torch.equal(ordinary_updates[name], replay_updates[name].cpu())),
            "shape": list(ordinary_updates[name].shape),
            "max_abs_difference": float((ordinary_updates[name] - replay_updates[name].cpu()).abs().max()),
        }
        for name in sorted(ordinary_updates)
    }
    expected_shapes = {
        "classifier.0.weight": (4096, 25088), "classifier.0.bias": (4096,),
        "classifier.3.weight": (4096, 4096), "classifier.3.bias": (4096,),
        "classifier.6.weight": (1000, 4096), "classifier.6.bias": (1000,),
    }
    if set(ordinary_updates) != set(expected_shapes) or any(
            tuple(ordinary_updates[name].shape) != shape for name, shape in expected_shapes.items()):
        raise ValueError("local training did not produce the registered six FC updates")
    if not all(item["torch_equal"] for item in comparisons.values()):
        raise ValueError("FC replay differs from ordinary 3-step SGD")
    feature_hash_before = module_hash(feature_adapter)
    del x, y, features, adapter_features, ordinary, replay_model, optimizer
    torch.cuda.empty_cache()

    metadata = {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": file_sha(CHECKPOINT),
        "round": 1, "trainable_scope": "all", "client_count": 3,
        "client_id": 0, "input_batch": 0, "input_file": str(INPUTS),
        "input_file_sha256": file_sha(INPUTS), "truth_file": str(TRUTH),
        "truth_file_sha256": file_sha(TRUTH), "input_truth_torch_equal": True,
        "training": {"optimizer": "SGD", "lr": LR, "momentum": 0.0,
                     "weight_decay": 0.0, "foreach": False, "reduction": "mean",
                     "batch_size": BATCH_SIZE, "epoch": STEPS, "steps": STEPS,
                     "seed": SEED, "conv_frozen": True,
                     "all_six_fc_parameters_trainable": True,
                     "dropout": 0.0, "model_eval": True,
                     "relu_modules": len(relu_modules), "all_relu_inplace_false": True,
                     "delta_convention": "theta_after_step3_minus_theta_start"},
        "feature_source": "round_001 flatten(avgpool(features(x))), no_grad",
        "feature_adapter": "CoRA RoundFeatureModel-equivalent round_001 features/avgpool; identity pooling bypass on 7x7",
        "round_001_feature_adapter_state_sha256": feature_hash_before,
        "feature_shape": list(truth_z.shape), "training_losses": losses,
        "ordinary_vs_fc_replay": comparisons, "all_six_updates_torch_equal": True,
        "update_sign_relation_to_cora": "CoRA (W_before-W_after)/lr differs by sign and scalar only; CPA whitening and abs(S_hat)/absmax scaling remove that difference",
    }
    return ordinary_updates, truth_z, metadata


def quantize_per_channel(update: torch.Tensor):
    if update.device.type != "cpu" or update.dtype != torch.float32 or update.ndim != 2:
        raise ValueError("per-channel quantization requires a CPU FP32 matrix")
    absmax = update.abs().amax(dim=1)
    active = absmax.gt(0)
    scales = torch.where(active, absmax / 7.0, torch.ones_like(absmax))
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("invalid per-channel scale")
    codes = torch.round(update / scales[:, None]).clamp(-7, 7).to(torch.int8)
    decoded = codes.to(torch.float32) * scales[:, None]
    if not bool(torch.isfinite(decoded).all()):
        raise ValueError("nonfinite per-channel decoded update")
    return codes.contiguous(), scales.contiguous(), decoded.contiguous(), active


def quantiles(values: torch.Tensor) -> dict:
    values = values.detach().cpu().double().reshape(-1)
    if values.numel() == 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("quantiles require nonempty finite values")
    qs = torch.tensor(QUANTILES, dtype=torch.float64)
    result = torch.quantile(values, qs).tolist()
    return {f"p{int(q * 100):02d}": float(value)
            for q, value in zip(QUANTILES, result)}


def tensor_error_stats(reference: torch.Tensor, decoded: torch.Tensor) -> dict:
    if reference.shape != decoded.shape or not bool(torch.isfinite(reference).all() & torch.isfinite(decoded).all()):
        raise ValueError("nonfinite or shape-mismatched tensor in quantization statistics")
    a, b = reference.reshape(-1), decoded.reshape(-1)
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
    if norm_a_sq == 0:
        raise ValueError("FC1 update has zero norm")
    return {
        "relative_l2_error": math.sqrt(error_sq / norm_a_sq),
        "cosine_similarity": dot / math.sqrt(norm_a_sq * norm_b_sq) if norm_b_sq else None,
        "max_absolute_error": maximum,
    }


def row_quantization_stats(reference: torch.Tensor, codes: torch.Tensor,
                           decoded: torch.Tensor, active: torch.Tensor) -> dict:
    row_relative_errors = []
    for start in range(0, reference.shape[0], 128):
        stop = min(start + 128, reference.shape[0])
        original = reference[start:stop].double()
        reconstruction = decoded[start:stop].double()
        denom = original.square().sum(dim=1).sqrt()
        numer = (reconstruction - original).square().sum(dim=1).sqrt()
        valid = active[start:stop]
        row_relative_errors.append((numer[valid] / denom[valid]).cpu())
    active_relative = torch.cat(row_relative_errors)
    nonzero_fractions = codes.ne(0).double().mean(dim=1)
    active_nonzero = nonzero_fractions[active]
    return {
        "relative_l2_error_quantiles_active_rows_only": quantiles(active_relative),
        "relative_l2_error_zero_rows_excluded": int((~active).sum()),
        "nonzero_code_fraction_quantiles_all_rows": quantiles(nonzero_fractions),
        "nonzero_code_fraction_quantiles_active_rows": quantiles(active_nonzero),
    }


def top_singular_values(matrix: torch.Tensor, count: int = 17) -> list[float]:
    device = torch.device("cuda")
    values = torch.linalg.svdvals(matrix.to(device=device, dtype=torch.float32))
    torch.cuda.synchronize(device)
    result = values[:count].detach().cpu().double().tolist()
    del values
    torch.cuda.empty_cache()
    if len(result) != count or any(not math.isfinite(float(v)) for v in result):
        raise ValueError("top-17 singular value diagnostic failed")
    return [float(v) for v in result]


def make_update_stats(updates: dict[str, torch.Tensor]):
    G = updates[ATTACK_LAYER].detach().cpu().to(torch.float32).contiguous()
    if tuple(G.shape) != (4096, 25088) or not bool(torch.isfinite(G).all()):
        raise ValueError("invalid FC1 weight update")
    q_pt, s_pt = cell_utils.encode(G)
    G_pt = cell_utils.dequantize(q_pt, s_pt)
    q_pc, s_pc, G_pc, active = quantize_per_channel(G)
    if q_pt.dtype != torch.int8 or q_pc.dtype != torch.int8:
        raise ValueError("INT4 code dtype mismatch")
    zero_rows = int((~active).sum())
    if zero_rows != int(s_pc.eq(1).logical_and(~active).sum()):
        raise ValueError("per-channel zero-row scale-one convention mismatch")
    ratios = s_pc[active].double() / s_pt.double()
    low = active & (s_pc < (s_pt / 14.0))
    total_energy = float(G.double().square().sum())
    low_energy = float(G[low].double().square().sum())
    fp32_nz = G.ne(0).double().mean(dim=1)
    stats = {
        "layer": ATTACK_LAYER, "shape": list(G.shape), "numel": G.numel(),
        "quantization": {"scheme": "symmetric signed INT4", "codes": [-7, 7],
                         "rounding": "torch.round nearest-even", "dequantization": "FP32 code * scale",
                         "device": "CPU FP32", "per_channel_axis": "output row",
                         "zero_row_scale": 1.0},
        "original_update": {
            "l2_norm": float(torch.linalg.vector_norm(G.double())),
            "max_abs": float(G.abs().max()),
            "nonzero_fraction": float(G.ne(0).double().mean()),
            "zero_rows": zero_rows, "active_rows": int(active.sum()),
            "row_nonzero_value_fraction_all_rows": quantiles(fp32_nz),
            "row_nonzero_value_fraction_active_rows": quantiles(fp32_nz[active]),
        },
        "per_tensor": {
            "scale": float(s_pt), "scale_count": 1, "scale_bytes_fp32": 4,
            "nonzero_code_fraction": float(q_pt.ne(0).double().mean()),
            **tensor_error_stats(G, G_pt),
            **row_quantization_stats(G, q_pt, G_pt, active),
        },
        "per_channel": {
            "scale_count": int(s_pc.numel()), "active_scale_count": int(active.sum()),
            "scale_bytes_fp32": int(s_pc.numel() * 4), "zero_rows_excluded_from_scale_quantiles": zero_rows,
            "zero_absmax_rows_using_scale_one_convention": zero_rows,
            "active_row_scale_quantiles": quantiles(s_pc[active]),
            "active_scale_ratio_to_per_tensor_quantiles": quantiles(ratios),
            "active_scale_min": float(s_pc[active].min()), "active_scale_max": float(s_pc[active].max()),
            "rows_below_per_tensor_scale_over_14": int(low.sum()),
            "rows_below_threshold_energy_fraction_of_total_update": low_energy / total_energy,
            "rows_below_threshold_energy": low_energy, "total_update_energy": total_energy,
            "nonzero_code_fraction": float(q_pc.ne(0).double().mean()),
            **tensor_error_stats(G, G_pc),
            **row_quantization_stats(G, q_pc, G_pc, active),
        },
        "top_17_singular_values": {
            "method": "torch.linalg.svdvals FP32 CUDA, exact SVD routine",
            "fp32": top_singular_values(G),
            "per_tensor": top_singular_values(G_pt),
            "per_channel": top_singular_values(G_pc),
        },
    }
    return (stats, {"fp32": G, "int4_per_tensor": G_pt, "int4_per_channel": G_pc},
            s_pc[active].clone())


def plot_scale_stats(stats: dict, active_scales: torch.Tensor, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pt = stats["per_tensor"]["scale"]
    scales = active_scales.detach().cpu().numpy().astype(np.float64)
    threshold = pt / 14.0
    order = np.argsort(scales)
    categories = stats["per_channel"]["rows_below_per_tensor_scale_over_14"]
    zero_rows = stats["per_channel"]["zero_rows_excluded_from_scale_quantiles"]
    non_low = len(scales) - categories

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    axes[0].hist(np.log10(scales), bins=64, color="#4C78A8", alpha=.82)
    axes[0].axvline(math.log10(pt), color="#E45756", linestyle="--", label="Per-tensor scale")
    axes[0].axvline(math.log10(threshold), color="#F2CF5B", linestyle=":", linewidth=2,
                    label="Per-tensor scale / 14")
    axes[0].set_xlabel("log10(active per-row scale)")
    axes[0].set_ylabel("Output row count")
    axes[0].set_title("Active row-scale distribution")
    axes[0].legend(fontsize=8)
    axes[1].plot(np.arange(len(order)), scales[order], color="#4C78A8", linewidth=1.3,
                 label="Sorted active row scales")
    axes[1].axhline(pt, color="#E45756", linestyle="--", label="Per-tensor scale")
    axes[1].axhline(threshold, color="#F2CF5B", linestyle=":", linewidth=2,
                    label="Per-tensor scale / 14")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Active row rank (sorted)")
    axes[1].set_ylabel("Scale (log axis)")
    axes[1].set_title("Sorted active per-row scales")
    axes[1].legend(fontsize=8)
    labels = ["Active < PT/14", "Active >= PT/14", "Zero rows"]
    counts = [categories, non_low, zero_rows]
    bars = axes[2].bar(labels, counts, color=["#F2CF5B", "#4C78A8", "#9D9D9D"])
    axes[2].bar_label(bars, fmt="%d", padding=3)
    axes[2].set_ylabel("Output row count")
    axes[2].set_title("4,096 output-row classes")
    axes[2].tick_params(axis="x", labelrotation=18)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def custom_round_fia(*, target_z: torch.Tensor, adapter: Round001FeatureAdapter,
                     output_dir: Path, seed: int) -> dict:
    """Call original Direct with the fixed round_001 convolutional feature model."""
    from types import SimpleNamespace

    device = torch.device("cuda")
    config = copy.deepcopy(signed_baseline.FIA_CONFIG)
    settings = {
        "seed": int(seed), "device": str(device), "n_iter": int(config["n_iter"]),
        "lr": float(config["lr"]), "tv": float(config["tv"]), "fi": float(config["fi"]),
        "optimizer": str(config["optimizer"]), "scheduler": str(config["scheduler"]),
        "log_every": max(1, int(config.get("log_every", 5000))),
        "backend": "official_cpa/src/feature_inversion.py:Direct",
        "feature_adapter": "FedAvg round_001 VGG16 features/avgpool; CoRA RoundFeatureModel-equivalent",
        "feature_adapter_sha256": module_hash(adapter), "evaluation_inputs": False,
        "cudnn_benchmark": True, "cudnn_deterministic": True,
    }
    if target_z.ndim != 2 or target_z.shape != (BATCH_SIZE, 25088) or not bool(torch.isfinite(target_z).all()):
        raise ValueError("invalid CPA abs(S_hat) target for round_001 FIA")
    output_dir, cache_root, hashes = upstream_naive._experiment(output_dir, "fia", target_z, settings)
    upstream_naive.seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    upstream = upstream_naive.load_upstream_modules()
    args = SimpleNamespace(tv=settings["tv"], opt_fi=settings["optimizer"],
                           sch_fi=settings["scheduler"], lr_fi=settings["lr"],
                           ds="imagenet", n_iter_fi=settings["n_iter"],
                           use_labels=False, gm=0.0, fi=settings["fi"])
    start = time.perf_counter()
    with upstream_naive._runtime_environment(upstream, device, cache_root):
        model = adapter.to(device).eval()
        # Keep original Direct's initialization stream independent of model construction.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        attack = upstream.feature_inversion.Direct(
            target_z.detach().to(device=device, dtype=torch.float32), model, args, None, None)
    torch.cuda.synchronize(device)
    setup_runtime = time.perf_counter() - start
    initial_sha = tensor_sha(attack.S_hat.detach())
    log, optimizer_runtime = upstream_naive._optimize(
        attack, settings["n_iter"], settings["log_every"], output_dir, "fia", device)
    rec = attack.get_rec().detach().cpu().contiguous()
    if (tuple(rec.shape) != (BATCH_SIZE, 3, 224, 224) or not bool(torch.isfinite(rec).all())
            or bool(((rec < 0) | (rec > 1)).any())):
        raise RuntimeError("round_001 Direct returned invalid reconstructed pixels")
    return {"rec": rec, "log": log, "wall_time_sec": setup_runtime + optimizer_runtime,
            "setup_wall_time_sec": setup_runtime, "optimizer_wall_time_sec": optimizer_runtime,
            "source_hashes": hashes, "settings": settings,
            "initialization_sha256": initial_sha}


def run_arm(name: str, Y: torch.Tensor, update_sha: str,
            feature_adapter: Round001FeatureAdapter) -> dict:
    arm_dir = OUT / name
    arm_dir.mkdir(exist_ok=False)
    signed_baseline.configure()
    source_before = upstream_naive.source_hashes()
    input_hash = tensor_sha(Y)
    started = time.perf_counter()
    print(f"ARM {name}: CPA start; input_sha256={input_hash}", flush=True)
    cpa = upstream_naive.run_upstream_cpa(
        Y_hat=Y, n_components=BATCH_SIZE, device="cuda",
        config=copy.deepcopy(signed_baseline.CPA_CONFIG),
        output_dir=arm_dir / "cpa", seed=SEED)
    S_hat = cpa.pop("S_hat").detach().cpu().contiguous()
    target_z = S_hat.abs().contiguous()
    if tuple(S_hat.shape) != (BATCH_SIZE, 25088) or not bool(torch.isfinite(S_hat).all()):
        raise ValueError(f"{name}: invalid CPA sources")
    source_bundle = {"S_hat": S_hat, "target_z": target_z,
                     "input_update_sha256": input_hash, "source_hashes": source_before}
    torch.save(source_bundle, arm_dir / "sources.pt")
    cpa_elapsed = float(cpa["wall_time_sec"])
    write_json(arm_dir / "cpa_result.json", jsonable(cpa))
    del Y, S_hat
    torch.cuda.empty_cache()

    print(f"ARM {name}: round_001 FIA start; abs(S_hat)_sha256={tensor_sha(target_z)}", flush=True)
    fia = custom_round_fia(target_z=target_z, adapter=feature_adapter,
                           output_dir=arm_dir / "fia", seed=SEED)
    pixels = fia.pop("rec").detach().cpu().contiguous()
    torch.save({"pixels": pixels, "source_sha256": file_sha(arm_dir / "sources.pt")},
               arm_dir / "candidate.pt")
    fia_elapsed = float(fia["wall_time_sec"])
    init_sha = fia["initialization_sha256"]
    write_json(arm_dir / "fia_result.json", jsonable(fia))
    if source_before != upstream_naive.source_hashes():
        raise RuntimeError("official CPA/upstream source hashes changed during arm")
    result = {
        "status": "COMPLETED", "arm": name, "seed": SEED,
        "input_update_sha256": input_hash, "original_fc1_update_sha256": update_sha,
        "sources_sha256": file_sha(arm_dir / "sources.pt"),
        "candidate_sha256": file_sha(arm_dir / "candidate.pt"),
        "fia_initialization_sha256": init_sha,
        "cpa_iterations": int(signed_baseline.CPA_CONFIG["cpa_ica_max_iter"]),
        "fia_iterations": int(signed_baseline.FIA_CONFIG["n_iter"]),
        "cpa_last_logged_iteration": cpa["log"][-1]["iter"],
        "fia_last_logged_iteration": fia["log"][-1]["iter"],
        "cpa_wall_seconds": cpa_elapsed, "fia_wall_seconds": fia_elapsed,
        "wall_seconds": time.perf_counter() - started,
        "source_hashes_before": source_before,
        "source_hashes_after": upstream_naive.source_hashes(),
        "selection": "final iteration only; no oracle selection or early stop",
        "attack_image_inputs": False, "attack_labels_used": False,
        "fia_feature_source": "FedAvg round_001 conv(features) and avgpool, CoRA RoundFeatureModel-equivalent",
        "runtime": runtime(), "completed_at_utc": now(),
    }
    write_json(arm_dir / "result.json", result)
    print(f"ARM {name}: completed CPA={cpa_elapsed:.1f}s FIA={fia_elapsed:.1f}s total={result['wall_seconds']:.1f}s",
          flush=True)
    del target_z, pixels, fia, cpa
    torch.cuda.empty_cache()
    return result


def evaluate_all(arm_results: dict[str, dict], stats: dict, truth_x: torch.Tensor,
                 truth_z: torch.Tensor) -> dict:
    """Offline only: run after all final CPA/FIA arms have completed."""
    from quantization_aware_cpa.qacpa.full_update_evaluation import evaluate_candidate
    from quantization_aware_cpa.qacpa.report_full_update_iterations import _make_lpips_metric
    from quantization_aware_cpa.qacpa.signed_baseline_evaluation import embedding_evaluation
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth_path = OUT / "evaluation_truth_private.pt"
    torch.save({"x": truth_x.detach().cpu().contiguous()}, truth_path)
    mean = truth_x.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)
    std = truth_x.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
    original_pixels = (truth_x * std + mean).clamp(0, 1).detach().cpu().float()
    metric, lpips_provenance = _make_lpips_metric()
    arm_comparisons, candidates = {}, {}
    for name in ARM_NAMES:
        arm_dir = OUT / name
        result_on_disk = json.loads((arm_dir / "result.json").read_text(encoding="utf-8"))
        if (result_on_disk.get("status") != "COMPLETED"
                or result_on_disk.get("cpa_last_logged_iteration") != 24999
                or result_on_disk.get("fia_last_logged_iteration") != 24999):
            raise RuntimeError("offline evaluation requested before three complete 25k arms")
        image_metrics = evaluate_candidate(arm_dir / "candidate.pt", truth_path, include_labels=False)
        pixels = torch.load(arm_dir / "candidate.pt", map_location="cpu", weights_only=True)["pixels"].float()
        sources = torch.load(arm_dir / "sources.pt", map_location="cpu", weights_only=True)
        lpips_values = []
        for pair in image_metrics["per_image"]:
            i, j = pair["candidate_index"], pair["truth_index"]
            metric.reset()
            value = metric((pixels[i:i + 1] - .5) * 2, (original_pixels[j:j + 1] - .5) * 2)
            if value.numel() != 1 or not bool(torch.isfinite(value)):
                raise ValueError(f"nonfinite LPIPS for {name} pair {i}->{j}")
            pair["lpips"] = float(value.detach().cpu())
            lpips_values.append(float(value.detach().cpu()))
        image_metrics["mean_lpips"] = sum(lpips_values) / len(lpips_values)
        image_metrics["lpips_definition"] = "TorchMetrics VGG LPIPS; [0,1] mapped to [-1,1]; same pixel-MSE Hungarian pairs"
        embedding = embedding_evaluation(sources["target_z"], truth_z.detach().cpu())
        arm_comparisons[name] = {
            "image_metrics": image_metrics, "embedding_cosine": embedding,
            "candidate_sha256": result_on_disk["candidate_sha256"],
            "sources_sha256": result_on_disk["sources_sha256"],
            "fia_initialization_sha256": result_on_disk["fia_initialization_sha256"],
        }
        candidates[name] = pixels
        result_on_disk["offline_evaluation"] = {
            "pixel_mse_hungarian_once": True,
            "mean_psnr_db": image_metrics["mean_psnr_db"],
            "mean_ssim": image_metrics["mean_ssim"],
            "mean_lpips": image_metrics["mean_lpips"],
            "mean_mse": image_metrics["mean_mse"],
            "mean_embedding_cosine": embedding["mean_cosine"],
        }
        write_json(arm_dir / "result.json", result_on_disk)
        print(f"offline {name}: PSNR={image_metrics['mean_psnr_db']:.6f}, "
              f"SSIM={image_metrics['mean_ssim']:.6f}, LPIPS={image_metrics['mean_lpips']:.6f}", flush=True)

    init_hashes = {arm_results[name]["fia_initialization_sha256"] for name in ARM_NAMES}
    if len(init_hashes) != 1:
        raise RuntimeError("FIA initialization differed across arms")

    fig, axes = plt.subplots(BATCH_SIZE, 4, figsize=(12, 3.0 * BATCH_SIZE), squeeze=False)
    display_names = ("Original", "FP32", "INT4 per-tensor", "INT4 per-channel")
    for row in range(BATCH_SIZE):
        images = [original_pixels[row], candidates["fp32"][row],
                  candidates["int4_per_tensor"][row], candidates["int4_per_channel"][row]]
        for col, (ax, image) in enumerate(zip(axes[row], images)):
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
            ax.axis("off")
            if row == 0:
                ax.set_title(display_names[col])
            if col == 0:
                ax.set_ylabel(f"Image {row:02d}", rotation=0, labelpad=35, va="center")
    fig.suptitle("FedAvg round_001 client 0: CPA to FIA reconstruction comparison", y=.999)
    fig.tight_layout(rect=(0, 0, 1, .998))
    fig.savefig(OUT / "comparison.png", dpi=100)
    plt.close(fig)

    baseline = arm_comparisons["fp32"]
    deltas = {}
    for name in ARM_NAMES[1:]:
        current = arm_comparisons[name]
        deltas[f"{name}_minus_fp32"] = {
            key: current["image_metrics"][key] - baseline["image_metrics"][key]
            for key in ("mean_psnr_db", "mean_ssim", "mean_lpips", "mean_mse")
        }
        deltas[f"{name}_minus_fp32"]["mean_embedding_cosine"] = (
            current["embedding_cosine"]["mean_cosine"] - baseline["embedding_cosine"]["mean_cosine"])
    comparison = {
        "status": "COMPLETED", "arms": arm_comparisons, "deltas_vs_fp32": deltas,
        "update_statistics": stats, "lpips_provenance": lpips_provenance,
        "matching": {
            "image_metrics": "pixel-MSE Hungarian 16x16 once per arm; same pairs for PSNR/SSIM/LPIPS",
            "embedding": "abs(S_hat) vs round_001 conv feature embeddings; Hungarian max cosine offline only",
        },
        "sample_size": {"images": BATCH_SIZE, "seed": 1, "statistical_claim": "descriptive only; no generalization"},
        "success_threshold": None, "candidate_selection": "none; final iteration only",
        "fia_initialization_sha256": next(iter(init_hashes)),
        "evaluation_truth_sha256": file_sha(truth_path), "completed_at_utc": now(),
    }
    write_json(OUT / "comparison.json", comparison)

    lines = [
        "# FedAvg round_001 client 0: FC1 INT4 scale 비교 (B=16, SGD 3 steps)", "",
        "round_001 global VGG16에서 client 0의 batch00 이미지 16장만 사용해 FC 6개 텐서를 SGD로 3 step 업데이트했습니다. ",
        "FP32, INT4 per-tensor, INT4 per-channel의 FC1 업데이트를 각각 CPA 25,000회 후 abs(S_hat)와 ",
        "round_001 convolution feature extractor를 쓰는 원본 Direct FIA 25,000회로 복원했습니다.", "",
        "| Arm | FC1 update 상대 L2 오차 | update cosine | PSNR (dB) | SSIM | VGG LPIPS | embedding cosine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    errors = {"fp32": {"relative_l2_error": 0.0, "cosine_similarity": 1.0},
              "int4_per_tensor": stats["per_tensor"],
              "int4_per_channel": stats["per_channel"]}
    for name in ARM_NAMES:
        image = arm_comparisons[name]["image_metrics"]
        lines.append(f"| {name} | {errors[name]['relative_l2_error']:.6g} | {errors[name]['cosine_similarity']:.6g} | "
                     f"{image['mean_psnr_db']:.5f} | {image['mean_ssim']:.6f} | {image['mean_lpips']:.6f} | "
                     f"{arm_comparisons[name]['embedding_cosine']['mean_cosine']:.6f} |")
    pc = stats["per_channel"]
    lines += [
        "", f"- Per-tensor scale: `{stats['per_tensor']['scale']:.8g}`; active/zero FC1 rows: "
        f"{stats['original_update']['active_rows']}/{stats['original_update']['zero_rows']}.",
        f"- Active row scales below `s_tensor/14`: {pc['rows_below_per_tensor_scale_over_14']}; "
        f"these rows contain {pc['rows_below_threshold_energy_fraction_of_total_update']:.4%} of total update energy.",
        "- Per-channel scale quantiles exclude zero rows; zero rows are reported separately and use stored scale 1.",
        "- Pixel metrics use one pixel-MSE Hungarian matching per arm, reused for PSNR, SSIM, and LPIPS. ",
        "  Embedding cosine uses Hungarian matching against round_001 convolution features. No success cutoff was applied.",
        "- This is a descriptive comparison of 16 images and one seed; it does not establish generalization.",
        "- INT4 is applied only to FC1 weight update; the other five FC updates remain FP32 inputs to their respective CPA runs.",
        "", "Numeric details: `comparison.json`, row-scale plot: `scale_only.png`, reconstruction grid: `comparison.png`.",
    ]
    (OUT / "summary_ko.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    existing_names = {path.name for path in OUT.iterdir()}
    attempt01_dir = OUT / "attempt01_failed"
    fresh_names = {Path(__file__).name}
    retry_names = {Path(__file__).name, attempt01_dir.name}
    prior_attempt = None
    if existing_names == fresh_names:
        pass
    elif existing_names == retry_names and attempt01_dir.is_dir():
        expected_archive = {"failure.json", "prelaunch_validation_failure.json", "run_manifest.json"}
        if {path.name for path in attempt01_dir.iterdir()} != expected_archive:
            raise RuntimeError("attempt01_failed archive is incomplete or contains unexpected files")
        previous_manifest = json.loads((attempt01_dir / "run_manifest.json").read_text(encoding="utf-8"))
        previous_failure = json.loads((attempt01_dir / "failure.json").read_text(encoding="utf-8"))
        if (previous_manifest.get("status") != "FAILED"
                or previous_failure.get("message") != "inplace module at classifier.1 is unsupported; use out-of-place activations"
                or previous_manifest.get("source_hashes_unchanged_at_failure") is not True
                or previous_manifest.get("completed_arms")):
            raise RuntimeError("attempt01_failed is not the authorized failed attempt; refusing restart")
        prior_attempt = {
            "directory": str(attempt01_dir), "status": "FAILED",
            "failure": previous_failure.get("message"),
            "failure_json_sha256": file_sha(attempt01_dir / "failure.json"),
            "prelaunch_validation_failure_sha256": file_sha(attempt01_dir / "prelaunch_validation_failure.json"),
            "run_manifest_sha256": file_sha(attempt01_dir / "run_manifest.json"),
            "completed_arms": [], "source_hashes_unchanged": True,
        }
    else:
        raise FileExistsError(f"Refusing to overwrite nonempty task output: {OUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        raise RuntimeError(f"less than 8 GiB free CUDA memory: {free}")
    model, payload, labels, checkpoint = validate_checkpoint_and_inputs()
    (OUT / ".run.lock").write_text(
        json.dumps({"pid": os.getpid(), "started_at_utc": now()}), encoding="utf-8")

    source_before = upstream_naive.source_hashes()
    manifest = {
        "task_id": "CPA_FEDAVG_R001_C0_INT4_PT_VS_PC_B16_E3_20261012",
        "plan_version": 1, "status": "RUNNING", "started_at_utc": now(),
        "execution_authorization": "Explicit current-user instruction directly authorizes this exact handoff scope.",
        "executor_role": "CODEX_EXECUTOR",
        "actual_runtime_model": "GPT-6-based Codex per current session; not verified as the separate Luna CLI",
        "actual_reasoning_effort": "UNKNOWN; not exposed in current session metadata",
        "attempt_number": 2 if prior_attempt else 1,
        "prior_attempt_archive": prior_attempt,
        "inputs": {"checkpoint": str(CHECKPOINT), "checkpoint_sha256": file_sha(CHECKPOINT),
                   "batch00": str(INPUTS), "batch00_sha256": file_sha(INPUTS),
                   "round001_client00_truth": str(TRUTH), "truth_sha256": file_sha(TRUTH)},
        "expected_input_sha256": {"checkpoint": EXPECTED_CHECKPOINT_SHA, "batch00": EXPECTED_INPUT_SHA},
        "official_upstream_source_hashes_before": source_before,
        "scientific_conditions": {
            "model": "FedAvg round_001 VGG16 global checkpoint, strict torchvision vgg16(weights=None) load",
            "round": 1, "client_id": 0, "input_batch": 0, "batch_size": BATCH_SIZE,
            "conv_frozen": True, "trainable": "all six FC parameters", "dropout": 0.0, "model_eval": True,
            "epoch": STEPS, "steps": STEPS,
            "optimizer": {"name": "SGD", "lr": LR, "momentum": 0.0,
                          "weight_decay": 0.0, "foreach": False, "loss": "mean cross-entropy"},
            "seed": SEED, "attacked_parameter": {"name": ATTACK_LAYER, "shape": [4096, 25088]},
            "quantization": {"scheme": "symmetric signed INT4", "codes": [-7, 7],
                             "rounding": "nearest-even", "per_tensor_scale_count": 1,
                             "per_channel_scale_count": 4096, "per_channel_axis": "output row",
                             "zero_row_scale": 1.0},
            "arms": list(ARM_NAMES),
            "cpa": {**signed_baseline.CPA_CONFIG, "n_components": BATCH_SIZE, "seed": SEED},
            "fia": {**signed_baseline.FIA_CONFIG, "seed": SEED, "target": "abs(S_hat)",
                    "feature_adapter": "round_001 conv(features) and avgpool; CoRA RoundFeatureModel-equivalent"},
            "original_image_evaluation": "after all three arms complete; images not passed to attacks",
        },
        "runtime_before": runtime(), "initial_cuda_free_bytes": int(free),
        "initial_cuda_total_bytes": int(total), "output_directory": str(OUT),
    }
    write_json(OUT / "run_manifest.json", manifest)
    try:
        signed_baseline.configure()
        print("Training client-0 batch00 local update and checking exact FC replay...", flush=True)
        model = model.to("cuda")
        updates, truth_z, training_metadata = compute_training_updates(model, payload, labels)
        fc1_hash = tensor_sha(updates[ATTACK_LAYER])
        write_json(OUT / "training_validation.json", training_metadata)

        stats, inputs, active_scales = make_update_stats(updates)
        write_json(OUT / "update_stats.json", stats)
        plot_scale_stats(stats, active_scales, OUT / "scale_only.png")

        feature_adapter = Round001FeatureAdapter(model).to("cuda").eval()
        feature_hash_before = module_hash(feature_adapter)
        arm_results, first_runtime = {}, None
        overall_started = time.perf_counter()
        for name in ARM_NAMES:
            if upstream_naive.source_hashes() != source_before:
                raise RuntimeError("upstream source hashes changed before arm")
            arm_results[name] = run_arm(name, inputs[name], fc1_hash, feature_adapter)
            if module_hash(feature_adapter) != feature_hash_before:
                raise RuntimeError("round_001 FIA feature extractor weights changed")
            if first_runtime is None:
                first_runtime = arm_results[name]["wall_seconds"]
                manifest["first_arm_runtime_seconds"] = first_runtime
                manifest["initial_total_runtime_estimate_seconds"] = first_runtime * len(ARM_NAMES)
            manifest["completed_arms"] = arm_results
            manifest["status"] = "ARMS_RUNNING" if len(arm_results) < len(ARM_NAMES) else "ARMS_COMPLETED"
            write_json(OUT / "run_manifest.json", manifest)

        if upstream_naive.source_hashes() != source_before:
            raise RuntimeError("official CPA/upstream source hashes changed after all arms")
        print("All three arms completed; starting offline pixel and embedding evaluation...", flush=True)
        comparison = evaluate_all(arm_results, stats, payload["x"], truth_z)
        manifest["status"] = "COMPLETED"
        manifest["official_upstream_source_hashes_after"] = upstream_naive.source_hashes()
        manifest["source_hashes_unchanged"] = manifest["official_upstream_source_hashes_after"] == source_before
        manifest["round_001_fia_feature_extractor_hash_before"] = feature_hash_before
        manifest["round_001_fia_feature_extractor_hash_after"] = module_hash(feature_adapter)
        manifest["round_001_fia_feature_extractor_unchanged"] = (
            manifest["round_001_fia_feature_extractor_hash_before"]
            == manifest["round_001_fia_feature_extractor_hash_after"])
        manifest["completed_at_utc"] = now()
        manifest["total_arm_runtime_seconds"] = sum(item["wall_seconds"] for item in arm_results.values())
        manifest["pipeline_runtime_seconds"] = time.perf_counter() - overall_started
        manifest["comparison_status"] = comparison["status"]
        manifest["runtime_after"] = runtime()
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
