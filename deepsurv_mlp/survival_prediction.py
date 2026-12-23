"""
survival_prediction.py - Huan luyen MO HINH CUOI, luu lai, va nap de du doan cho tung benh nhan (demo Streamlit).

Mot "artifact" la mot thu muc gom: weights.pt, baseline.npz, deepsurv_config.json (mo hinh) +
preprocess.joblib (imputer/scaler + danh sach cot) + predictor.json (nguong nhom nguy co, tham so).
Moi dau ra cho 1 benh nhan:
    risk_score        diem nguy co tho (log-hazard, chi co y nghia so sanh tuong doi)
    risk_group        thap / trung binh / cao (theo tertile cua diem nguy co tren tap train)
    p_convert_12m/24m/36m   xac suat chuyen sang AD trong H thang = 1 - S(H | x)
    median_time_m     thoi gian trung vi den luc chuyen sang AD (NaN neu xac suat chua dat 50% trong thoi gian theo doi)
    rmst_<tau>m       so thang trung binh chua chuyen sang AD trong <tau> thang dau (luon xac dinh)

Chay (tu bat ky thu muc nao):
    python survival_prediction.py train --data adni_baseline --out ../results/deepsurv/final_model
    python survival_prediction.py train --data synthetic --out ../results/deepsurv/final_model
    python survival_prediction.py predict --model ../results/deepsurv/final_model --csv benh_nhan_moi.csv
    python survival_prediction.py predict --model ../results/deepsurv/final_model --json '{"AGE": 72, "MMSE": 26}'

Dung trong Streamlit:
    from survival_prediction import load_predictor
    pred = load_predictor("results/deepsurv/final_model")
    out = pred.predict({"AGE": 72, "MMSE": 26, ...})         # DataFrame 1 dong
    t, S = pred.survival_curve({"AGE": 72, "MMSE": 26, ...})  # ve duong song sot

Luu y: preprocess.joblib la file pickle - CHI nap file do chinh nhom tao ra, khong nap file la.
Mo hinh huan luyen tren du lieu gia lap KHONG co y nghia lam sang.
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import metrics as M
from datasets import DEFAULTS, choose
from deepsurv import DeepSurv
from synthetic_data import TIERS, make_synthetic_adni

GROUPS = ["thap", "trung binh", "cao"]
HORIZONS = (12, 24, 36)
DEFAULT_TAU = 48.0


class SurvivalPredictor:
    """Goi mo hinh + tien xu ly + nguong nhom nguy co thanh mot doi tuong du doan."""

    def __init__(self, model: DeepSurv, imputer, scaler, cols, tertiles, tau=DEFAULT_TAU):
        self.model, self.imputer, self.scaler = model, imputer, scaler
        self.cols, self.tertiles, self.tau = list(cols), list(tertiles), float(tau)

    # ------------------------------------------------------------------ tien xu ly
    def _X(self, data) -> np.ndarray:
        df = pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data).copy()
        for c in self.cols:  # cot thieu -> NaN (se duoc impute + danh dau thieu)
            if c not in df.columns:
                df[c] = np.nan
        df = df[self.cols].apply(pd.to_numeric, errors="coerce")
        return self.scaler.transform(self.imputer.transform(df)).astype(np.float32)

    # ------------------------------------------------------------------ du doan
    def predict(self, data) -> pd.DataFrame:
        X = self._X(data)
        risk = self.model.predict_risk(X)
        out = pd.DataFrame({"risk_score": risk})
        out["risk_group"] = [GROUPS[g] for g in np.digitize(risk, self.tertiles)]
        for h in HORIZONS:
            out[f"p_convert_{h}m"] = self.model.predict_event_prob(X, h)
        out["median_time_m"] = self.model.predict_median_time(X)
        out[f"rmst_{int(self.tau)}m"] = self.model.predict_rmst(X, self.tau)
        return out

    def survival_curve(self, data, n_points=200):
        """(t, S) cua dong dau tien trong `data`: t theo thang tu 0 den thoi gian theo doi dai nhat cua tap train."""
        X = self._X(data)[:1]
        t = np.linspace(0, self.model.max_time_, n_points)
        return t, self.model.predict_survival(X, t)[0]

    # ------------------------------------------------------------------ luu / nap
    def save(self, path) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save(path)
        joblib.dump(dict(imputer=self.imputer, scaler=self.scaler, cols=self.cols),
                    os.path.join(path, "preprocess.joblib"))
        with open(os.path.join(path, "predictor.json"), "w", encoding="utf-8") as f:
            json.dump(dict(tertiles=self.tertiles, tau=self.tau, groups=GROUPS, horizons=list(HORIZONS)), f, indent=2)


def load_predictor(path) -> SurvivalPredictor:
    """Nap artifact do chinh nhom luu (preprocess.joblib la pickle - khong nap file la)."""
    pre = joblib.load(os.path.join(path, "preprocess.joblib"))
    with open(os.path.join(path, "predictor.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return SurvivalPredictor(DeepSurv.load(path), pre["imputer"], pre["scaler"], pre["cols"],
                             meta["tertiles"], meta.get("tau", DEFAULT_TAU))


# ---------------------------------------------------------------------- huan luyen
def train_final(df: pd.DataFrame, cols, out_dir: str, seed: int = 0, tau: float = DEFAULT_TAU,
                model_kwargs: dict | None = None, val_size: float = 0.2) -> dict:
    """Huan luyen tren (1 - val_size) du lieu, early stopping tren phan val; luu artifact vao out_dir.

    Tra ve dict thong tin (C-index tren phan val de tham khao). Danh gia chinh thuc van la run_experiment.py
    (tap test rieng); ham nay chi de tao mo hinh cuoi cho demo.
    """
    df = df[df["time"] > 0].reset_index(drop=True)
    tr, va = train_test_split(df, test_size=val_size, stratify=df["event"], random_state=seed)
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(tr[cols])
    sc = StandardScaler().fit(imp.transform(tr[cols]))
    f = lambda d: sc.transform(imp.transform(d[cols])).astype(np.float32)
    Xtr, Xva = f(tr), f(va)
    a = lambda d: (d["time"].values.astype(float), d["event"].values.astype(int))
    (ttr, etr), (tva, eva) = a(tr), a(va)
    kw = dict(hidden=(32, 32), dropout=0.2, weight_decay=1e-3, lr=1e-3)
    kw.update(model_kwargs or {})
    m = DeepSurv(**kw, seed=seed).fit(Xtr, ttr, etr, Xva, tva, eva)
    q = np.quantile(m.predict_risk(Xtr), [1 / 3, 2 / 3])  # nguong nhom nguy co tinh tren TRAIN
    pred = SurvivalPredictor(m, imp, sc, cols, q.tolist(), tau)
    pred.save(out_dir)
    info = dict(n_train=len(tr), n_val=len(va), best_epoch=int(m.best_epoch_),
                val_c_index=float(M.concordance_index(tva, eva, m.predict_risk(Xva))), out_dir=out_dir)
    with open(os.path.join(out_dir, "train_info.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(info, features=list(cols), seed=seed, model_kwargs={k: (list(v) if isinstance(v, tuple) else v)
                                                                            for k, v in kw.items()}), fh, indent=2)
    return info


def _load_df(args):
    """Doc du lieu giong run_experiment.py: synthetic hoac file trong Data/. Tra ve (df, cols, ten)."""
    name, conf = choose(args.data, args.data_dir)
    if conf is None:
        print("[!] Dung DU LIEU GIA LAP - mo hinh khong co y nghia lam sang.")
        return make_synthetic_adni(args.n, seed=0), TIERS[args.tier or DEFAULTS["tier"]], name
    df = pd.read_csv(conf["path"]).rename(columns={conf["time_col"]: "time", conf["event_col"]: "event"})
    feats = conf.get("features")
    cols = list(feats) if feats and not args.tier else TIERS[args.tier or conf["tier"]]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Cot dac trung khong co trong file: {missing}. Cac cot hien co: {list(df.columns)}")
    return df, cols, name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="huan luyen mo hinh cuoi va luu artifact")
    t.add_argument("--data", default=None)
    t.add_argument("--data-dir", default=None)
    t.add_argument("--tier", default=None, choices=list(TIERS))
    t.add_argument("--n", type=int, default=800, help="so benh nhan gia lap")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--tau", type=float, default=DEFAULT_TAU, help="gioi han RMST (thang)")
    t.add_argument("--out", required=True, help="thu muc luu artifact")
    p = sub.add_parser("predict", help="du doan cho benh nhan moi")
    p.add_argument("--model", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", help="file csv, moi dong 1 benh nhan (ten cot = ten dac trung)")
    g.add_argument("--json", help='1 benh nhan dang json, vd \'{"AGE": 72, "MMSE": 26}\'')
    args = ap.parse_args()

    if args.cmd == "train":
        df, cols, name = _load_df(args)
        info = train_final(df, cols, args.out, args.seed, args.tau)
        ti = os.path.join(args.out, "train_info.json")
        with open(ti, encoding="utf-8") as fh:
            d = json.load(fh)
        d["data_source"] = name  # "synthetic" -> app hien canh bao du lieu gia lap
        with open(ti, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=2)
        print(f"Da luu mo hinh ({name}, {len(cols)} dac trung) vao {info['out_dir']}")
        print(f"  train={info['n_train']}, val={info['n_val']}, best_epoch={info['best_epoch']}, "
              f"C-index val={info['val_c_index']:.3f}")
    else:
        pred = load_predictor(args.model)
        data = json.loads(args.json) if args.json else pd.read_csv(args.csv)
        print(pred.predict(data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()