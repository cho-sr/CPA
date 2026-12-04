"""Adapters that execute the local upstream CPA and Direct FIA implementations.

Only observed matrices and recovered features enter these functions. Original
images, labels, mixing matrices, and evaluation matching are deliberately absent.
The upstream constructor, whitening, optimizer steps, and reconstruction methods
are called without replacements. Device selection and a private whitening-cache
directory are runtime adapters; no upstream source files are edited.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import torch

from .seed import seed_all


UPSTREAM_SRC = Path(__file__).resolve().parents[2] / "official_cpa" / "src"
_MODULE_NAMES = ("datasets", "utils", "gradient_inversion_utils", "gradient_inversion", "feature_inversion")
_UPSTREAM: SimpleNamespace | None = None


def source_hashes() -> dict[str, str]:
    paths = [UPSTREAM_SRC / f"{name}.py" for name in _MODULE_NAMES]
    paths += [UPSTREAM_SRC / "vgg16.py", Path(__file__).resolve(), Path(__file__).with_name("seed.py")]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def load_upstream_modules() -> SimpleNamespace:
    """Load original modules while preserving unrelated top-level imports.

    Upstream uses unqualified imports such as ``from utils import get_opt``.
    Temporarily binding these names prevents an installed ``datasets`` package
    or another project's ``utils`` from being selected by mistake.
    """
    global _UPSTREAM
    if _UPSTREAM is not None:
        return _UPSTREAM
    previous = {name: sys.modules.get(name) for name in (*_MODULE_NAMES, "torchtext")}
    loaded = {}
    try:
        # ImageNet needs no text loaders. This optional native package is ABI
        # incompatible with torch on this Windows host; force the original
        # datasets.py ImportError fallback instead of loading its broken DLL.
        sys.modules["torchtext"] = None
        for name in _MODULE_NAMES:
            path = UPSTREAM_SRC / f"{name}.py"
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load local upstream file: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        _UPSTREAM = SimpleNamespace(**loaded)
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return _UPSTREAM


@contextmanager
def _runtime_environment(upstream: SimpleNamespace, device: torch.device, cache_root: Path):
    """Route upstream's automatic device and relative cache path explicitly."""
    gi, fi, util = upstream.gradient_inversion, upstream.feature_inversion, upstream.utils
    old = gi.get_device, fi.get_device, util.exp_path_base
    gi.get_device = lambda: device
    fi.get_device = lambda: device
    util.exp_path_base = str(cache_root.resolve())
    try:
        yield
    finally:
        gi.get_device, fi.get_device, util.exp_path_base = old


class _ObservedMatrixModel(torch.nn.Module):
    """Metadata only: upstream CPA reads grads[attack_index], never forward()."""
    model_type = "conv"
    attack_index = 0

    def forward(self, *args, **kwargs):
        raise RuntimeError("CPA must use the observed update directly, not a model forward pass")


class VGG16FeatureAdapter(torch.nn.Module):
    """The upstream VGG16 feature map, omitting unused classifier evaluation.

    official_cpa/src/vgg16.py defines z as flatten(avgpool(features(x))).
    Direct ignores the first return value, so no logits need to be calculated.
    The weights are the same vgg16-397923af.pth IMAGENET1K_V1 checkpoint.
    """
    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        pretrained = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = pretrained.features
        self.avgpool = pretrained.avgpool
        self.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor, return_z: bool = False):
        z = self.avgpool(self.features(x)).flatten(1)
        if not return_z:
            raise ValueError("Feature-only adapter requires return_z=True")
        return None, z


def _tensor_hash(value: torch.Tensor) -> str:
    arr = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _experiment(output_dir: Path, kind: str, value: torch.Tensor, settings: dict[str, Any]):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    fingerprint = {
        "kind": kind, "input_sha256": _tensor_hash(value),
        "settings": settings, "source_hashes": hashes,
    }
    manifest_path = output_dir / f"{kind}_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != fingerprint:
            raise RuntimeError(f"Refusing incompatible upstream checkpoint/cache: {manifest_path}")
        cache_root = Path(manifest["cache_root"])
        if not cache_root.is_relative_to(output_dir):
            raise RuntimeError("Upstream cache must remain within its private output directory")
        cache_root.mkdir(parents=True, exist_ok=True)
    else:
        cache_root = Path(tempfile.mkdtemp(prefix=f"upstream_{kind}_", dir=output_dir))
        _write_json(manifest_path, {"fingerprint": fingerprint, "cache_root": str(cache_root)})
    return output_dir, cache_root, hashes


def _optimize(attack, n_iter: int, log_every: int, output_dir: Path, kind: str, device: torch.device):
    """Drive original step/state methods; checkpoints preserve optimizer state."""
    checkpoint_path = output_dir / f"{kind}_checkpoint.pt"
    log, completed, previous_runtime = [], 0, 0.0
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        completed = int(state["completed_iterations"])
        if not 0 <= completed <= n_iter:
            raise RuntimeError(f"Invalid completed iteration count: {completed}")
        attack.set_attack_state(state["attack_state"])
        log = state["log"]
        previous_runtime = float(state["wall_time_sec"])
    start = time.perf_counter()
    for iteration in range(completed, n_iter):
        losses = attack.step()
        if iteration == 0 or (iteration + 1) % log_every == 0 or iteration + 1 == n_iter:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            runtime = previous_runtime + time.perf_counter() - start
            entry = {"iter": iteration, **losses, "time_sec": runtime}
            log.append(entry)
            _save_checkpoint(checkpoint_path, {
                "completed_iterations": iteration + 1,
                "attack_state": attack.get_attack_state(),
                "log": log, "wall_time_sec": runtime,
            })
            print(f"upstream {kind} iter={iteration + 1}/{n_iter} loss={losses['loss']:.6g} time={runtime:.1f}s", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return log, previous_runtime + time.perf_counter() - start


def _positive_iterations(config: dict[str, Any], key: str, default: int):
    n_iter = int(config.get(key, default))
    if n_iter <= 0:
        raise ValueError("Optimizer iteration count must be positive")
    return n_iter


def run_upstream_cpa(*, Y_hat: torch.Tensor, n_components: int, device: torch.device | str,
                     config: dict[str, Any], output_dir: str | Path, seed: int) -> dict[str, Any]:
    """Observed update -> original CocktailPartyAttack -> signed S_hat.

    No least-squares A is computed, returned, or needed. The original whitening
    computes cov = X_centered @ X_centered.T / (d - 1), then torch.linalg.eig.
    """
    device = torch.device(device)
    if Y_hat.ndim != 2 or Y_hat.shape[1] < 2 or not 0 < n_components <= min(Y_hat.shape):
        raise ValueError("CPA requires a rank-2 observation and a valid component count")
    if not torch.isfinite(Y_hat).all():
        raise ValueError("Observed update contains nonfinite values")
    for forbidden in ("debias", "mp_truncation", "refine_A", "stage2"):
        if config.get(forbidden, False):
            raise ValueError(f"Original naive CPA does not permit {forbidden}")
    if int(config.get("n_components", n_components)) != n_components:
        raise ValueError("Configuration and requested component count disagree")
    settings = {
        "n_components": int(n_components), "seed": int(seed), "device": str(device),
        "n_iter": _positive_iterations(config, "cpa_ica_max_iter", 25000),
        "lr": float(config.get("cpa_ica_lr", .001)),
        "opt": str(config.get("cpa_ica_optimizer", "adam")),
        "sch": str(config.get("cpa_ica_scheduler", "none")),
        "decor": float(config.get("cpa_ica_decor", 5.3)),
        "T": float(config.get("cpa_ica_T", 7.7)),
        "ne": float(config.get("cpa_ica_ne", 1.0)),
        "nv": float(config.get("cpa_ica_nv", .13)),
        "l1": float(config.get("cpa_ica_l1", 5.0)),
        "tv": float(config.get("cpa_ica_tv", .1)),
        "log_every": max(1, int(config.get("cpa_ica_log_every", 5000))),
        "whitening": "upstream cov/(d-1), torch.linalg.eig, top abs eigenvalues",
        "backend": "official_cpa/src/gradient_inversion.py:CocktailPartyAttack",
        "debias": False, "mp_truncation": False, "mixing_matrix_computed": False,
    }
    output_dir, cache_root, hashes = _experiment(Path(output_dir), "cpa", Y_hat, settings)
    seed_all(seed)
    upstream = load_upstream_modules()
    args = SimpleNamespace(**{key: settings[key] for key in (
        "n_iter", "lr", "opt", "sch", "decor", "T", "ne", "nv", "l1", "tv")},
        use_labels=False, batch_size=n_components, sigma=0.0, C=0.0, ds="imagenet",
        model="vgg16", defense="observed", exp_name="private", attack="cp",
        fi_method="direct", fl_alg="fedavg")
    started = time.perf_counter()
    with _runtime_environment(upstream, device, cache_root):
        Path(upstream.utils.get_attack_exp_path(args)).mkdir(parents=True, exist_ok=True)
        attack = upstream.gradient_inversion.CocktailPartyAttack(
            _ObservedMatrixModel(), [Y_hat.detach().to(device=device, dtype=torch.float32)],
            None, args, batch_id=0,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_runtime = time.perf_counter() - started
    log, optimizer_runtime = _optimize(attack, settings["n_iter"], settings["log_every"], output_dir, "cpa", device)
    recovered = attack.get_rec().detach().cpu().contiguous()
    if not torch.isfinite(recovered).all():
        raise RuntimeError("Upstream CPA returned nonfinite sources")
    return {
        "S_hat": recovered, "log": log, "wall_time_sec": setup_runtime + optimizer_runtime,
        "setup_wall_time_sec": setup_runtime, "optimizer_wall_time_sec": optimizer_runtime,
        "source_hashes": hashes, "settings": settings, "cache_path": str(attack.w_pkl_file),
    }


def run_upstream_fia(*, target_z: torch.Tensor, device: torch.device | str,
                     config: dict[str, Any], output_dir: str | Path, seed: int) -> dict[str, Any]:
    """Recovered features -> original Direct -> images, without true images."""
    device = torch.device(device)
    if target_z.ndim != 2 or target_z.shape[0] <= 0 or not torch.isfinite(target_z).all():
        raise ValueError("FIA requires finite recovered features with shape [n, d]")
    settings = {
        "seed": int(seed), "device": str(device),
        "n_iter": _positive_iterations(config, "n_iter", 25000),
        "lr": float(config.get("lr", .1)), "tv": float(config.get("tv", .1)),
        "fi": float(config.get("fi", 1.0)), "optimizer": str(config.get("optimizer", "adam")),
        "scheduler": str(config.get("scheduler", "cosine")),
        "log_every": max(1, int(config.get("log_every", 5000))),
        "backend": "official_cpa/src/feature_inversion.py:Direct",
        "feature_adapter": "VGG16 IMAGENET1K_V1 features/avgpool; unused classifier skipped",
        "evaluation_inputs": False,
        "cudnn_benchmark": device.type == "cuda", "cudnn_deterministic": True,
    }
    if settings["fi"] <= 0:
        raise ValueError("Direct feature inversion requires a positive feature loss weight")
    output_dir, cache_root, hashes = _experiment(Path(output_dir), "fia", target_z, settings)
    seed_all(seed)
    if device.type == "cuda":
        # Match the existing FIA runtime setting; upstream setup also enables this.
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    upstream = load_upstream_modules()
    args = SimpleNamespace(
        tv=settings["tv"], opt_fi=settings["optimizer"], sch_fi=settings["scheduler"],
        lr_fi=settings["lr"], ds="imagenet", n_iter_fi=settings["n_iter"],
        use_labels=False, gm=0.0, fi=settings["fi"],
    )
    started = time.perf_counter()
    with _runtime_environment(upstream, device, cache_root):
        model = VGG16FeatureAdapter().to(device)
        # Model construction must not determine the pixel initialization seed.
        # Avoid resetting the explicit FIA cudnn.benchmark runtime setting.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        attack = upstream.feature_inversion.Direct(
            target_z.detach().to(device=device, dtype=torch.float32), model, args, None, None,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    setup_runtime = time.perf_counter() - started
    log, optimizer_runtime = _optimize(attack, settings["n_iter"], settings["log_every"], output_dir, "fia", device)
    rec = attack.get_rec().detach().cpu().contiguous()
    if not torch.isfinite(rec).all():
        raise RuntimeError("Upstream Direct returned nonfinite images")
    return {
        "rec": rec, "log": log, "wall_time_sec": setup_runtime + optimizer_runtime,
        "setup_wall_time_sec": setup_runtime, "optimizer_wall_time_sec": optimizer_runtime,
        "source_hashes": hashes, "settings": settings,
    }
