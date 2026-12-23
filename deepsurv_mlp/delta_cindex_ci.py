"""
delta_cindex_ci.py - Khoang tin cay cho CHENH LECH C-index giua hai mo hinh (vd Cox lam sang vs Cox lam sang + MRI).

Vi sao can: voi ~150 nguoi va ~38 su kien, moi fold test chi co 7-8 su kien, nen chenh lech 0.0013 giua hai C-index
nam trong sai so; chi so trung binh hai mo hinh khong cho biet "co khac nhau that khong". Script nay bootstrap THEO CAP
(cung benh nhan duoc rut cho ca hai mo hinh) de uoc luong do bat dinh cua chenh lech.

Dau vao: 1 file CSV dieu kien OUT-OF-FOLD (moi benh nhan duoc du doan boi mo hinh KHONG thay benh nhan do khi train):
    time, event, risk_a, risk_b          bat buoc (risk cao = nguy co cao = su kien som hon)
    fold                                 tuy chon: so fold test cua benh nhan do (neu co, thong ke = TRUNG BINH C-index theo fold,
                                         dung nhu cach bao cao 5-fold hien tai)
    rep                                  tuy chon: lan lap CV (mri_oof_cv.py --reps > 1); chon bang --rep K hoac --rep all
Moi benh nhan 1 dong. Neu mo hinh xuat "thoi gian du doan" thay vi nguy co, dung --negate-a / --negate-b.

Dau ra: in ra va ghi JSON (--out): C-index tung mo hinh (+ 95% CI), chenh lech b - a (+ 95% CI percentile),
xac suat bootstrap b > a, so su kien moi fold. Khong co gia tri p chinh thuc; CI chua 0 => chua co bang chung khac biet.

Hai kieu file dau vao:
  (1) DANG RONG (mac dinh) nhu tren.
  (2) DANG DAI cua notebook Colab (oof_test_predictions.csv: RID, fold, modality, model, time, event, risk): them --long,
      chon --model (cox_linear | deepsurv_mlp) va hai modality can so sanh (mac dinh clinical vs fused).

Chay:
    python deepsurv_mlp/delta_cindex_ci.py oof_predictions.csv --a risk_a --b risk_b --n-boot 5000
    python deepsurv_mlp/delta_cindex_ci.py oof_test_predictions.csv --long --model cox_linear --modality-a clinical --modality-b fused

Chi dung file du doan (khong can du lieu benh nhan day du); van la du lieu dan xuat tu ADNI - khong dua len git/chat.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def c_index(t, e, r) -> float:
    """Harrell C: cap (i,j) so sanh duoc khi t_i < t_j va e_i = 1; dong y neu r_i > r_j, hoa (r bang nhau) tinh 0.5."""
    ti, tj = t[:, None], t[None, :]
    comp = (ti < tj) & (e[:, None] == 1)
    n = comp.sum()
    if n == 0:
        return np.nan
    ri, rj = r[:, None], r[None, :]
    return float((((ri > rj) & comp).sum() + 0.5 * ((ri == rj) & comp).sum()) / n)


def stat(t, e, ra, rb, fold):
    """(C_a, C_b): trung binh theo fold (bo qua fold khong co cap so sanh duoc)."""
    out = []
    for r in (ra, rb):
        cs = [c_index(t[m], e[m], r[m]) for m in (fold == f for f in np.unique(fold))]
        out.append(np.nanmean(cs) if not np.all(np.isnan(cs)) else np.nan)
    return out[0], out[1]


def analyze(t, e, ra, rb, fold, n_boot, seed) -> dict:
    ca, cb = stat(t, e, ra, rb, fold)
    rng = np.random.default_rng(seed)
    n = len(t)
    boot = np.empty((n_boot, 2))
    for k in range(n_boot):
        idx = rng.integers(0, n, n)  # rut theo benh nhan, GIU nguyen nhan fold; dung chung cho hai mo hinh
        boot[k] = stat(t[idx], e[idx], ra[idx], rb[idx], fold[idx])
    ok = ~np.isnan(boot).any(axis=1)
    boot = boot[ok]
    diff = boot[:, 1] - boot[:, 0]
    q = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    res = dict(
        n_patients=int(n), n_events=int(e.sum()), n_folds=int(len(np.unique(fold))),
        events_per_fold={str(f): int(e[fold == f].sum()) for f in np.unique(fold)},
        c_index_a=round(float(ca), 4), c_index_a_ci95=q(boot[:, 0]),
        c_index_b=round(float(cb), 4), c_index_b_ci95=q(boot[:, 1]),
        diff_b_minus_a=round(float(cb - ca), 4), diff_ci95=q(diff),
        prob_b_better_bootstrap=round(float((diff > 0).mean()), 3),
        n_boot_used=int(ok.sum()), seed=seed,
    )
    res["interpretation"] = ("CI cua chenh lech chua 0: chua co bang chung hai mo hinh khac nhau (voi co mau nay)."
                             if res["diff_ci95"][0] <= 0 <= res["diff_ci95"][1]
                             else "CI cua chenh lech khong chua 0: co khac biet, nhung can kiem tra CV long nhau/ro ri truoc khi ket luan.")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--a", default="risk_a", help="cot nguy co cua mo hinh A (tham chieu, vd lam sang)")
    ap.add_argument("--b", default="risk_b", help="cot nguy co cua mo hinh B (vd lam sang + MRI)")
    ap.add_argument("--time-col", default="time")
    ap.add_argument("--event-col", default="event")
    ap.add_argument("--fold-col", default="fold")
    ap.add_argument("--rep-col", default="rep", help="cot lan lap CV (neu file co nhieu lan lap 5-fold)")
    ap.add_argument("--rep", default=None,
                    help="chon lan lap: so (vd 0) hoac 'all' (chay tung lan lap). Mac dinh: lan lap dau tien neu file co cot rep")
    ap.add_argument("--long", action="store_true",
                    help="file dang dai (RID, fold, modality, model, time, event, risk) cua notebook Colab")
    ap.add_argument("--model", default=None, help="(--long) cox_linear hoac deepsurv_mlp")
    ap.add_argument("--modality-a", default="clinical", help="(--long) modality tham chieu")
    ap.add_argument("--modality-b", default="fused", help="(--long) modality so sanh (lam sang + MRI)")
    ap.add_argument("--risk-col", default="risk", help="(--long) cot diem nguy co")
    ap.add_argument("--negate-a", action="store_true")
    ap.add_argument("--negate-b", action="store_true")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="file JSON ket qua")
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    if a.long:
        need = {"RID", a.fold_col, "modality", "model", a.time_col, a.event_col, a.risk_col}
        if need - set(d.columns):
            raise SystemExit(f"File dang dai thieu cot {sorted(need - set(d.columns))}. Cac cot co: {list(d.columns)}")
        models = sorted(d["model"].unique())
        if a.model is None:
            raise SystemExit(f"Chon --model trong {models}")
        mods = sorted(d["modality"].unique())
        for m in (a.modality_a, a.modality_b):
            if m not in mods:
                raise SystemExit(f"Khong co modality '{m}'. Cac modality: {mods}")
        sub_ = d[d["model"] == a.model]
        keys = ["RID", a.fold_col, a.time_col, a.event_col]
        pa = sub_[sub_["modality"] == a.modality_a][keys + [a.risk_col]].rename(columns={a.risk_col: "risk_a"})
        pb = sub_[sub_["modality"] == a.modality_b][keys + [a.risk_col]].rename(columns={a.risk_col: "risk_b"})
        for nm, p in (("A", pa), ("B", pb)):
            if p["RID"].duplicated().any():
                raise SystemExit(f"Mo hinh {nm}: co RID xuat hien nhieu hon mot lan trong cung model/modality.")
        d = pa.merge(pb, on=keys, how="inner").drop(columns=["RID"])  # khong giu RID trong du lieu phan tich
        if len(d) != len(pa) or len(d) != len(pb):
            print(f"[!] Hai modality khong cung benh nhan/fold: A={len(pa)}, B={len(pb)}, khop={len(d)}")
        a.a, a.b = "risk_a", "risk_b"
    for c in (a.time_col, a.event_col, a.a, a.b):
        if c not in d.columns:
            raise SystemExit(f"Thieu cot '{c}'. Cac cot co: {list(d.columns)}")
    d = d.dropna(subset=[a.time_col, a.event_col, a.a, a.b]).reset_index(drop=True)
    sa, sb = (-1 if a.negate_a else 1), (-1 if a.negate_b else 1)
    has_fold, has_rep = a.fold_col in d.columns, a.rep_col in d.columns

    def run(sub, seed):
        fold = sub[a.fold_col].to_numpy() if has_fold else np.zeros(len(sub), int)
        r = analyze(sub[a.time_col].to_numpy(float), sub[a.event_col].to_numpy(int),
                    sub[a.a].to_numpy(float) * sa, sub[a.b].to_numpy(float) * sb, fold, a.n_boot, seed)
        r["uses_fold_mean"] = bool(has_fold)
        return r

    if has_rep and a.rep == "all":
        reps = sorted(d[a.rep_col].unique())
        per = {}
        for k in reps:
            per[str(k)] = run(d[d[a.rep_col] == k], a.seed + int(k))
        diffs = np.array([v["diff_b_minus_a"] for v in per.values()])
        res = dict(n_reps=len(reps), per_rep=per,
                   diff_mean_over_reps=round(float(diffs.mean()), 4), diff_sd_over_reps=round(float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0, 4),
                   reps_with_ci_excluding_0=int(sum(not (v["diff_ci95"][0] <= 0 <= v["diff_ci95"][1]) for v in per.values())),
                   note="Cac lan lap dung CUNG benh nhan nen khong doc lap: dung chenh lech trung binh va do dao dong de tham khao, "
                        "khong cong gop CI.")
    else:
        if has_rep:
            k = d[a.rep_col].min() if a.rep is None else type(d[a.rep_col].iloc[0])(a.rep)
            sub = d[d[a.rep_col] == k]
            print(f"[i] File co {d[a.rep_col].nunique()} lan lap CV; dang dung lan lap {k} (dung --rep all de chay het).")
        else:
            sub = d
        res = run(sub, a.seed)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()