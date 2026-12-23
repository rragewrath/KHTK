"""
cox_hr_ph.py - Bang HAZARD RATIO (Cox PH) va KIEM TRA GIA DINH TI LE NGUY CO (PH) tren cohort lam sang.

Doc cohort (1 dong / benh nhan: time (thang), event (1 = chuyen AD), cac dac trung) va:
  1. Fit Cox PH (lifelines) tren cac dac trung lam sang (mac dinh AGE SEX EDU MMSE ADAS13 FAQ).
  2. Xuat bang hazard ratio: HR = exp(he so), khoang tin cay 95%, gia tri p. Mac dinh HR tinh cho +1 DO LECH CHUAN (SD) cua
     moi bien de cac bien so sanh duoc voi nhau; them --raw de tinh theo don vi goc (vd +1 diem FAQ, +1 tuoi).
  3. Kiem tra gia dinh PH bang scaled Schoenfeld residuals (lifelines proportional_hazard_test): p < 0.05 cho thay
     HR cua bien do THAY DOI theo thoi gian (gia dinh PH bi vi pham).
Khong co gia tri thieu: chi dung benh nhan day du cac dac trung (in so nguoi bi bo).

Chay:
    python deepsurv_mlp/cox_hr_ph.py --data-csv results/cohort/adni_baseline.csv
    python deepsurv_mlp/cox_hr_ph.py --data-csv results/cohort/adni_baseline.csv --raw --features AGE SEX EDU MMSE ADAS13 FAQ

Dau ra (--out, mac dinh results/cox_hr_ph/): hazard_ratios.csv/.md/.tex, ph_test.csv/.md, ket_luan.txt, forest_plot.png.
Chi doc file cohort cuc bo; dau ra chi la he so tong hop (khong chua du lieu benh nhan).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_FEATURES = ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"]


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-csv", type=Path, default=PROJECT / "results" / "cohort" / "adni_baseline.csv")
    ap.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    ap.add_argument("--time-col", default="time")
    ap.add_argument("--event-col", default="event")
    ap.add_argument("--raw", action="store_true", help="HR theo don vi goc thay vi +1 SD")
    ap.add_argument("--penalizer", type=float, default=0.0, help="phat L2 (mac dinh 0 = Cox thuan, de dien giai HR)")
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "cox_hr_ph")
    a = ap.parse_args()

    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    d = pd.read_csv(a.data_csv)
    need = [a.time_col, a.event_col, *a.features]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"Thieu cot {miss}. Cac cot co: {list(d.columns)}")
    n0 = len(d)
    d = d[need].dropna()
    d = d[d[a.time_col] > 0].rename(columns={a.time_col: "T", a.event_col: "E"})
    print(f"Cohort: {n0} nguoi; dung {len(d)} nguoi day du dac trung (bo {n0 - len(d)}); {int(d['E'].sum())} su kien.")
    sd = d[a.features].std(ddof=0)
    X = d[a.features].astype(float) if a.raw else (d[a.features] - d[a.features].mean()) / sd
    df = pd.concat([X, d[["T", "E"]]], axis=1)
    unit = {f: ("+1 don vi goc" if a.raw else f"+1 SD ({sd[f]:.3g})") for f in a.features}

    cph = CoxPHFitter(penalizer=a.penalizer).fit(df, duration_col="T", event_col="E")
    s = cph.summary
    hr = pd.DataFrame({
        "bien": s.index, "don_vi": [unit[f] for f in s.index],
        "HR": s["exp(coef)"].values, "CI95_thap": s["exp(coef) lower 95%"].values,
        "CI95_cao": s["exp(coef) upper 95%"].values, "p": s["p"].values,
    })
    hr["ket_qua"] = [f"{h:.2f} ({lo:.2f}-{hi:.2f})" for h, lo, hi in zip(hr.HR, hr.CI95_thap, hr.CI95_cao)]
    hr["p_text"] = hr["p"].map(fmt_p)
    a.out.mkdir(parents=True, exist_ok=True)
    hr.to_csv(a.out / "hazard_ratios.csv", index=False)
    (a.out / "hazard_ratios.md").write_text(md_table(hr[["bien", "don_vi", "ket_qua", "p_text"]]
                                                     .rename(columns={"ket_qua": "HR (CI 95%)", "p_text": "p"})) + "\n",
                                            encoding="utf-8")
    tex = [r"\begin{tabular}{llcc}", r"\toprule", r"Bien & Don vi & HR (CI 95\%) & $p$ \\", r"\midrule"]
    tex += [f"{r.bien} & {r.don_vi.replace('+', '$+$')} & {r.ket_qua} & {r.p_text} " + r"\\" for r in hr.itertuples()]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (a.out / "hazard_ratios.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ---- kiem tra gia dinh PH (Schoenfeld). time_transform="rank" la lua chon pho bien, on dinh khi co nhieu thoi gian trung nhau
    ph = proportional_hazard_test(cph, df, time_transform="rank").summary.reset_index()
    ph = ph.rename(columns={"index": "bien"}) if "index" in ph.columns else ph
    ph.columns = [c if c != "test_statistic" else "thong_ke" for c in ph.columns]
    if "bien" not in ph.columns:
        ph.insert(0, "bien", ph.iloc[:, 0])
    ph["vi_pham_PH"] = ph["p"] < 0.05
    ph["p_text"] = ph["p"].map(fmt_p)
    ph.to_csv(a.out / "ph_test.csv", index=False)
    (a.out / "ph_test.md").write_text(md_table(ph[["bien", "thong_ke", "p_text", "vi_pham_PH"]].round(3)) + "\n", encoding="utf-8")
    bad = ph.loc[ph["vi_pham_PH"], "bien"].tolist()
    nb = len(ph)
    concl = (f"Kiem tra PH (Schoenfeld, {nb} bien, nguong p<0.05): "
             + (f"{len(bad)} bien co dau hieu vi pham: {', '.join(bad)}. HR cua cac bien nay nen dien giai la gia tri TRUNG BINH "
                f"theo thoi gian; co the phan tang hoac dung mo hinh he so doi theo thoi gian. Voi {nb} kiem tra, ~{0.05 * nb:.1f} bien "
                f"co the vuot nguong chi do ngau nhien." if bad else "khong bien nao vi pham gia dinh PH.")
             + f"\nSo nguoi: {len(d)}, su kien: {int(d['E'].sum())}.\n")
    (a.out / "ket_luan.txt").write_text(concl, encoding="utf-8")

    # ---- forest plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 0.55 * len(hr) + 1.4))
    y = np.arange(len(hr))[::-1]
    ax.errorbar(hr.HR, y, xerr=[hr.HR - hr.CI95_thap, hr.CI95_cao - hr.HR], fmt="o", color="#0072B2", capsize=3)
    ax.axvline(1, color="k", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{b}  [{u}]" for b, u in zip(hr.bien, hr.don_vi)], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (thang log), CI 95%")
    ax.set_title("Cox PH: HR theo tung bien lam sang", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out / "forest_plot.png", dpi=200)
    plt.close(fig)

    print("\n=== Hazard ratio ===")
    print(hr[["bien", "don_vi", "ket_qua", "p_text"]].to_string(index=False))
    print("\n=== Kiem tra PH ===")
    print(ph[["bien", "thong_ke", "p_text", "vi_pham_PH"]].round(3).to_string(index=False))
    print("\n" + concl)
    print(f"Da ghi vao {a.out}")


if __name__ == "__main__":
    main()