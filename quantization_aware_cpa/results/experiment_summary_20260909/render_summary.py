"""Render completed UIA and M7 measurements as a Korean PNG, without experiments."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
UIA = RESULTS / "m6_uia_fp32_B16_fia"
M7 = RESULTS / "m7_no_cpa_control"
INK, MUTED = "#182D45", "#53667C"
BLUE, TEAL, AMBER = "#2563BA", "#147F75", "#AD6820"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from qacpa.result_validity import require_valid_no_cpa_control
    require_valid_no_cpa_control()
    uia, m7 = read_json(UIA / "summary.json"), read_json(M7 / "summary.json")
    assert uia["status"] == "complete" and m7["report_status"] == "complete"
    images = read_csv(UIA / "per_image_metrics.csv")
    batches = read_csv(UIA / "per_batch_summary.csv")
    assert len(images) == len({r["global_index"] for r in images}) == 80
    assert len(batches) == 5
    for metric in ("lpips", "psnr", "ssim"):
        values = np.array([float(r[metric]) for r in images])
        assert np.isfinite(values).all()
        assert np.isclose(values.mean(), uia["metrics"][metric + "_mean"], rtol=0, atol=1e-12)
    cells = {(r["precision"], r["cpa"]): r for r in m7["grid_2x2"]}
    primary = m7["group_inference"]["4bit"]
    sensitivity = m7["group_inference"]["fp32_same36_sensitivity"]["mean_lpips_by_condition"]
    cpa = cells[("4bit", "present")]["lpips_mean"]
    no_cpa = cells[("4bit", "absent")]["lpips_mean"]
    prior_rows = read_csv(RESULTS / "m7_prior_only" / "prior_only" / "per_image_metrics.csv")
    prior = float(np.mean([float(r["lpips"]) for r in prior_rows]))
    m7_rows = read_csv(M7 / "image_success.csv")
    for precision in ("fp32", "4bit"):
        for cpa_state, suffix in (("present", "cpa"), ("absent", "no_cpa")):
            vals = [float(r["lpips"]) for r in m7_rows if r["method"] == f"{precision}_{suffix}"]
            assert len(vals) == 40
            assert np.isclose(np.mean(vals), cells[(precision, cpa_state)]["lpips_mean"], atol=1e-12, rtol=0)

    for name in ("malgun.ttf", "malgunbd.ttf"):
        font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts") / name))
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                         "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(20, 15), dpi=180, facecolor="#F1F5FA")
    texts = []

    def text(x, y, value, size=11, color=INK, weight="normal", **kwargs):
        item = fig.text(x, y, value, fontsize=size, color=color, weight=weight,
                        va="top", **kwargs)
        texts.append(item)
        return item

    def card(x, y, w, h, color="white", edge="#D8E2EE", radius=.009):
        fig.add_artist(FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.008,rounding_size={radius}",
                       transform=fig.transFigure, facecolor=color, edgecolor=edge,
                       linewidth=.7, zorder=0))

    def table(rect, headers, rows, widths, highlight=None, font=11):
        ax = fig.add_axes(rect)
        ax.axis("off")
        tbl = ax.table(cellText=rows, colLabels=headers, colWidths=widths,
                       cellLoc="center", bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(font)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#DDE6F0")
            cell.set_linewidth(.7)
            cell.get_text().set_color(INK)
            cell.set_facecolor("#EAF0F8" if r == 0 else ("#F6F9FC" if r % 2 == 0 else "white"))
            if r == 0 or c == 0:
                cell.get_text().set_weight("bold")
            if highlight and (r, c) in highlight:
                cell.set_facecolor("#E5F3EF")
                cell.get_text().set_color(TEAL)
                cell.get_text().set_weight("bold")
        return tbl

    text(.043, .964, "실험 결과  |  UIA 기준선과 CPA 기여", 31, weight="bold")
    text(.044, .919, "2026.09.09  ·  VGG-16 / ImageNet  ·  완료된 원본 CSV·JSON 기준  ·  LPIPS는 낮을수록 좋음", 12, MUTED)
    text(.955, .958, "RESULTS\n2026.09.09", 11.5, MUTED, ha="right", linespacing=1.5)

    card(.043, .831, .909, .058, "#183C56", "#183C56")
    text(.060, .877, "UIA는 프로토콜 차이 설명 구간  ·  M7은 CPA의 복원 기여를 지지", 19, "white", "bold")
    text(.061, .848, "UIA 전체 80장 평가 완료  |  M7 4-bit CPA는 no-CPA·prior-only 두 대조군보다 낮은 평균 LPIPS", 11.1, "#D3E6F1")

    card(.043, .477, .909, .323)
    text(.059, .785, "01  UIA fp32  |  실제 클라이언트 업데이트에서 복원", 18, BLUE, "bold")
    text(.060, .755, "n=16 × 독립 round-0 업데이트 5개 = 80장  ·  T=10  ·  FC-only SGD lr=0.001  ·  FIA 25,000회 / TV=0.1", 11, MUTED)

    kpis = [
        ("평균 LPIPS ↓", f"{uia['metrics']['lpips_mean']:.4f}", "전체 80장 포함", BLUE),
        ("평균 PSNR ↑", f"{uia['metrics']['psnr_mean']:.3f}", "dB", INK),
        ("평균 SSIM ↑", f"{uia['metrics']['ssim_mean']:.4f}", "이미지 구조 유사도", INK),
        ("임베딩 복구", f"{uia['metrics']['measured_B_eff_cos09_total']} / 80", "matched |cosine| > 0.9", TEAL),
    ]
    for i, (label, value, detail, color) in enumerate(kpis):
        x = .060 + i * .221
        card(x, .643, .205, .082, "#F2F6FC", "#E4EBF4", .005)
        text(x + .012, .716, label, 10.5, MUTED)
        text(x + .012, .697, value, 26, color, "bold")
        text(x + .012, .659, detail, 9.6, MUTED)

    table([.060, .498, .445, .128],
          ["배치", "LPIPS ↓", "PSNR ↑", "SSIM ↑", "임베딩 복구"],
          [[str(r['batch_index']), f"{float(r['lpips_mean']):.4f}", f"{float(r['psnr_mean']):.3f}",
            f"{float(r['ssim_mean']):.4f}", f"{r['measured_B_eff_cos09']}/16"] for r in batches],
          [.12, .22, .21, .21, .24], font=10.5)

    text(.535, .625, "판정: 프로토콜 차이 검토 · FedAvg 유지", 15.5, AMBER, "bold")
    text(.535, .595, f"논문 n=16 참고값 0.410 대비 +{uia['metrics']['lpips_mean'] - .410:.4f}", 12.4, weight="bold")
    text(.535, .568, "표본 선택·FIA 초기화·whitening 구현 등의 조건 차이를 기록.\n각 차이가 격차에 기여한 정도는 현재 결과만으로 분리할 수 없음.",
         10.8, MUTED, linespacing=1.6)
    text(.535, .519, "누락·정답 임베딩 보충 0장. 복구되지 않은 1장도 평균에 포함.\n79/80은 임베딩 기준이며 이미지 복원 성공률과 다름.",
         10.5, MUTED, linespacing=1.6)

    card(.043, .155, .909, .293)
    text(.059, .433, "02  M7  |  CPA를 제거한 대조군과 비교", 18, TEAL, "bold")
    text(.060, .403, "동일한 B=8 × 5배치 = 원본 40장  ·  victim seed=0  ·  FIA 25,000회 / TV=0.1  ·  LPIPS 기준", 11, MUTED)

    rows = [["fp32*", f"{cells[('fp32', 'present')]['lpips_mean']:.4f}", f"{cells[('fp32', 'absent')]['lpips_mean']:.4f}"],
            ["4-bit", f"{cpa:.4f}", f"{no_cpa:.4f}"]]
    table([.060, .280, .435, .102], ["정밀도", "CPA 포함", "no-CPA (직접 FIA)"], rows,
          [.20, .34, .46], highlight={(2, 1)}, font=12.3)
    text(.061, .267, "* fp32 = CPA 36장 + 정답 임베딩 FIA 보충 4장 (보조 결과)", 10, MUTED)
    text(.061, .246, f"보충 4장 제외, 동일 36장: CPA {sensitivity['cpa']:.4f} / no-CPA {sensitivity['no_cpa']:.4f}", 10, MUTED)
    text(.061, .225, "4-bit CPA = 기존 CPA (미수정) + naive dequant, 40장 전부", 10, MUTED)

    text(.538, .380, "사전 등록한 주 비교: 4-bit CPA와 두 대조군", 11.5, weight="bold")
    ax = fig.add_axes([.660, .264, .258, .093])
    vals, labels = [cpa, no_cpa, prior], ["4-bit CPA", "4-bit no-CPA", "prior-only FIA"]
    ax.barh(range(3), vals, height=.54, color=[TEAL, "#8299B0", "#A8A0BC"])
    ax.set_yticks(range(3), labels, fontsize=10.7)
    ax.invert_yaxis()
    ax.set_xlim(0, .96)
    ax.set_xticks([0, .2, .4, .6, .8])
    ax.tick_params(length=0, labelsize=9.4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EBF2", linewidth=.7)
    for side in ax.spines.values():
        side.set_visible(False)
    for y, value in enumerate(vals):
        ax.text(value + .012, y, f"{value:.4f}", va="center", fontsize=11, weight="bold", color=INK)
    text(.538, .241, "prior-only: 관측·원본과 독립적인 random embedding의 FIA", 10, MUTED)

    card(.060, .174, .875, .028, "#E5F3EF", "#CEE6DB", .004)
    text(.074, .197, f"no-CPA 대비 {(no_cpa-cpa)/no_cpa*100:.1f}% 감소", 14.4, TEAL, "bold")
    text(.344, .197, f"prior-only 대비 {(prior-cpa)/prior*100:.1f}% 감소", 14.4, TEAL, "bold")
    text(.917, .197, f"IUT p = {primary['iut_p']:.5f}", 15, TEAL, "bold", ha="right")

    text(.044, .126, "검정  |  5개 배치 모두 두 대조군보다 개선. 정확 단측 sign-flip 32개 조합; 배치 효과의 부호 대칭을 가정하며 최소 p=1/32.", 10.1, MUTED)
    text(.044, .103, "평가  |  FIA 후 배치 내 순서만 매칭. UIA와 M7은 관측 방식·배치·평가 범위가 달라 평균값을 직접 비교할 수 없음.", 10.1, MUTED)
    text(.044, .080, "완료  |  M7 09:37:56 / UIA 12:21:04 KST. UIA 실행·산출물은 완료; 큐 failed 표시는 종료코드 확인 문제로 추정.", 10.1, MUTED)
    text(.044, .057, "검증  |  원본 CSV 평균 재계산, 완료 상태 및 저장 해시 확인. 기존 실험 결과만 시각화; 추가 학습·복원 실행 없음.", 10.1, MUTED)
    text(.044, .031, "출처  |  m6_uia_fp32_B16_fia · m7_no_cpa_control · m7_prior_only  /  상세 해석: codex/docs/EXPERIMENT_RESULTS_20260909.md", 9.5, "#74879C")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for item in texts:
        box = item.get_window_extent(renderer)
        assert bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1), item.get_text()

    output = OUT / "experiment_results_20260909.png"
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor(), metadata={
        "Title": "2026-09-09 UIA and M7 experiment results",
        "Description": "Completed measurements only; UIA and M7 have distinct protocols and populations."})
    plt.close(fig)
    sources = [UIA / "summary.json", UIA / "per_image_metrics.csv", UIA / "per_batch_summary.csv",
               M7 / "summary.json", M7 / "image_success.csv",
               RESULTS / "m7_prior_only" / "prior_only" / "per_image_metrics.csv"]
    manifest = {"output": output.name, "dimensions": [3600, 2700],
                "sources_sha256": {str(p.relative_to(RESULTS)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "uia_lpips": uia["metrics"]["lpips_mean"], "m7_cpa_4bit_lpips": cpa,
                "m7_no_cpa_4bit_lpips": no_cpa, "m7_prior_lpips": prior, "m7_iut_p": primary["iut_p"]}
    (OUT / "experiment_results_20260909.sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
