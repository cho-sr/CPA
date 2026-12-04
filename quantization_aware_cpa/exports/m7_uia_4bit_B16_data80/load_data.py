"""Load the exact saved M7 inputs in their original batch/source order."""
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parent


def verify():
    hashes = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8-sig"))
    for relative, expected in hashes.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {relative}")
    return len(hashes)


def load_batch(batch_index, device="cpu"):
    import torch
    if batch_index not in range(5):
        raise ValueError("batch_index must be 0..4")
    data = torch.load(ROOT / f"batch{batch_index:02d}" / "inputs.pt",
                      map_location="cpu", weights_only=True)
    rows = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8-sig"))
    rows = [row for row in rows if row["batch_index"] == batch_index]
    assert [row["source_index"] for row in rows] == list(range(16))
    assert [row["label"] for row in rows] == [row["label"] for row in data["metadata"]]
    x = data["x"]
    assert tuple(x.shape) == (16, 3, 224, 224)
    y = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    return x.to(device), y.to(device)


if __name__ == "__main__":
    import sys
    print(f"Verified {verify()} files")
    if "--verify-only" not in sys.argv:
        for batch in range(5):
            x, y = load_batch(batch)
            print(f"batch{batch:02d}: x={tuple(x.shape)}, labels={y.tolist()}")
