"""Plot the recorded all-80 M8/M9 image metric means."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
summary = json.loads((HERE.parent / "summary.json").read_text(encoding="utf-8"))
assert summary["status"] == "complete" and summary["n_images"] == 80
font = Path("C:/Windows/Fonts/malgun.ttf")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"font.size": 12, "axes.unicode_minus": False, "svg.fonttype": "path"})

fig, axes = plt.subplots(1, 3, figsize=(14, 6))
fig.patch.set_facecolor("#ffffff")
colors = ["#2563eb", "#94a3b8"]
specs = [
    ("psnr_mean", "PSNR", "높을수록 좋음 ↑", "dB", 26),
    ("ssim_mean", "SSIM", "높을수록 좋음 ↑", "", 1),
    ("lpips_mean", "LPIPS", "낮을수록 좋음 ↓", "", 1),
]
for ax, (key, title, direction, unit, upper) in zip(axes, specs):
    values = [summary["reference_metrics"][key], summary["metrics"][key]]
    bars = ax.bar([0, 1], values, color=colors, width=0.57, zorder=3)
    ax.set_title(title + "\n" + direction, fontsize=15, pad=18)
    ax.set_xticks([0, 1], ["CPA 사용\nCPA + FIA", "CPA 미사용\n업데이트 행 + FIA"])
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_ylim(0, upper)
    if unit:
        ax.set_ylabel(unit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + upper * 0.022,
                f"{value:.4f}", ha="center", va="bottom", fontsize=15, fontweight="bold")

fig.suptitle("FedAvg: CPA 사용 여부에 따른 이미지 복원 성능", fontsize=21, fontweight="bold", y=0.975)
fig.text(0.5, 0.875, "동일한 80장 · 동일한 저장 관측값 · FIA 25,000회 · 전체 이미지 평균", ha="center", color="#475569", fontsize=12)
fig.text(0.07, 0.065, "CPA 미사용(M9): 사전에 선택한 업데이트 행의 절댓값을 FIA에 입력", fontsize=11, color="#475569")
fig.text(0.07, 0.025, "관측 조건: 행별 4-bit 간격 uniform dither 모델  |  CPA 사용: M8  |  정수 INT4 코덱 실험과 구분", fontsize=10, color="#64748b")
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.73, wspace=0.32)
for extension in ("png", "svg"):
    path = HERE / f"cpa_vs_no_cpa_metrics.{extension}"
    fig.savefig(path, dpi=180, facecolor="white")
    print(path)
plt.close(fig)
