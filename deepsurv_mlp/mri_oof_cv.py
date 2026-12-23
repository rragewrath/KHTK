"""
mri_oof_cv.py - So sanh "LAM SANG" vs "LAM SANG + MRI" bang CV 5-fold THEO NGUOI va xuat du doan OUT-OF-FOLD.

Muc dich: tao file du doan out-of-fold (moi nguoi duoc du doan boi mo hinh KHONG thay ho khi huan luyen) de chay
delta_cindex_ci.py, va co mot quy trinh co the CHAY LAI khi nhom tai them anh MRI (chi can doi file).

Quy trinh moi fold (moi buoc FIT CHI TREN TRAIN cua fold do):
    lam sang : impute median -> chuan hoa
    MRI      : chuan hoa embedding -> PCA (k thanh phan) -> chuan hoa
    mo hinh A: Cox (phat L2) tren lam sang
    mo hinh B: Cox (phat L2) tren lam sang + k thanh phan MRI
Khong chon sieu tham so tren du lieu test: k va penalizer DAT TRUOC (--pcs, --penalizer); neu muon thu nhieu gia tri,
bao cao TAT CA (phan tich do nhay), dung chi bao cao gia tri tot nhat.

Dau vao:
    --cohort      results/cohort/adni_baseline.csv   (RID, time, event, dac trung lam sang)
    --embeddings  file embedding cua nhom: embedding_features_149.csv (cot image_id + 512 cot embedding_000..511, do notebook
                  Colab tao o buoc BATCH-11); cung doc duoc .npz (mang 'ids' va 'emb') hoac csv khac (cot dau = id)
    --mri-index   results/mri/mri_index.csv          (neu id trong file embedding la image_id: bang image_id -> RID)
Neu id da la RID thi bo --mri-index va them --id-type RID.

Chay (tu goc du an):
    python deepsurv_mlp/mri_oof_cv.py --embeddings <file> --mri-index results/mri/mri_index.csv --pcs 3 5 10 --reps 5
    python deepsurv_mlp/delta_cindex_ci.py results/mri_cv/oof_predictions_pcs5.csv --rep all --out results/mri_cv/delta_pcs5.json

Dau ra (--out, mac dinh results/mri_cv/):
    oof_predictions_pcs<k>.csv   rep, fold, time, event, risk_a, risk_b (khong co RID, tru khi --keep-rid)
    cv_summary.csv               C-index tung lan lap (A, B, chenh lech) cho moi k
    config.json
Du lieu embedding/cohort la du lieu ADNI dan xuat: chi chay cuc bo, khong dua len git/chat.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CLIN = ["AGE", "SEX", "EDU", "MMSE", "ADAS13", "FAQ"]


def norm_rid(x):
    try:
        return str(int(float(str(x).strip())))
    except ValueError:
        return None


def c_index(t, e, r) -> float:
    ti, tj = t[:, None], t[None, :]
    comp = (ti < tj) & (e[:, None] == 1)
    n = comp.sum()
    if n == 0:
        return np.nan
    ri, rj = r[:, None], r[None, :]
    return float((((ri > rj) & comp).sum() + 0.5 * ((ri == rj) & comp).sum()) / n)


def load_embeddings(path: Path, id_col: str | None) -> tuple[list[str], np.ndarray]:
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        ids_key = next((k for k in ("ids", "image_id", "image_ids", "RID") if k in z.files), None)
        emb_key = next((k for k in ("emb", "embeddings", "embedding", "features") if k in z.files), None)
        if ids_key is None or emb_key is None:
            raise SystemExit(f"{path.name}: can mang 'ids' va 'emb'; hien co: {z.files}")
        return [str(i) for i in z[ids_key]], np.asarray(z[emb_key], dtype=float)
    d = pd.read_csv(path, dtype={"image_id": str, "subject_id": str})
    idc = id_col or ("image_id" if "image_id" in d.columns else d.columns[0])
    if idc not in d.columns:
        raise SystemExit(f"Khong thay cot id '{idc}' trong {path.name}. Cac cot dau: {list(d.columns)[:8]}")
    # File cua notebook Colab (embedding_features_149.csv) co cot meta (row_index, series_id, embedding_norm...)
    # va 512 cot embedding_000..embedding_511: chi lay cac cot embedding_<so>.
    emb_cols = [c for c in d.columns if re.fullmatch(r"embedding_\d+", str(c))]
    vec = d[emb_cols] if len(emb_cols) >= 2 else d.drop(columns=[idc]).select_dtypes("number")
    if vec.shape[1] < 2:
        raise SystemExit(f"{path.name}: khong thay cac cot so cua vector embedding (chi co {vec.shape[1]} cot so).")
    return [str(i) for i in d[idc]], vec.to_numpy(float)


def fit_predict(Xa_tr, Xb_tr, Xa_te, Xb_te, t, e, penalizer):
    """Fit Cox (lifelines, phat L2) cho A va B; tra ve nguy co (log partial hazard) tren test."""
    from lifelines import CoxPHFitter
    out = []
    for Xtr, Xte in ((Xa_tr, Xa_te), (Xb_tr, Xb_te)):
        cols = [f"x{i}" for i in range(Xtr.shape[1])]
        df = pd.DataFrame(Xtr, columns=cols)
        df["T"], df["E"] = t, e
        pen = penalizer
        for attempt in range(3):  # hoi tu kem -> tang phat
            try:
                cph = CoxPHFitter(penalizer=pen).fit(df, duration_col="T", event_col="E")
                break
            except Exception:
                pen *= 10
        else:
            raise SystemExit("Cox khong hoi tu ngay ca khi tang phat - kiem tra du lieu (bien hang so? qua it su kien?).")
        out.append(cph.predict_log_partial_hazard(pd.DataFrame(Xte, columns=cols)).to_numpy())
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", type=Path, default=PROJECT / "results" / "cohort" / "adni_baseline.csv")
    ap.add_argument("--embeddings", type=Path, required=True)
    ap.add_argument("--emb-id-col", default=None, help="ten cot id trong file csv embedding (mac dinh: cot dau)")
    ap.add_argument("--id-type", choices=["image_id", "RID"], default=None,
                    help="id trong file embedding la gi (mac dinh: image_id neu co --mri-index, nguoc lai RID)")
    ap.add_argument("--mri-index", type=Path, default=None)
    ap.add_argument("--features", nargs="+", default=CLIN)
    ap.add_argument("--pcs", type=int, nargs="+", default=[5], help="so thanh phan PCA cua MRI (nhieu gia tri = phan tich do nhay)")
    ap.add_argument("--penalizer", type=float, default=0.1, help="phat L2 cua Cox (dat truoc, khong chon tren test)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=1, help="so lan lap CV voi cach chia khac nhau")
    ap.add_argument("--keep-rid", action="store_true", help="ghi them cot RID vao file du doan (mac dinh khong)")
    ap.add_argument("--out", type=Path, default=PROJECT / "results" / "mri_cv")
    a = ap.parse_args()

    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    coh = pd.read_csv(a.cohort)
    need = ["RID", "time", "event", *a.features]
    miss = [c for c in need if c not in coh.columns]
    if miss:
        raise SystemExit(f"Cohort thieu cot {miss}")
    coh["RID"] = coh["RID"].map(norm_rid)
    coh = coh[coh["time"] > 0]

    ids, emb = load_embeddings(a.embeddings, a.emb_id_col)
    id_type = a.id_type or ("image_id" if a.mri_index else "RID")
    if id_type == "image_id":
        if not a.mri_index:
            raise SystemExit("id la image_id: can --mri-index de doi sang RID.")
        m = pd.read_csv(a.mri_index, dtype=str)
        mp = dict(zip(m["image_id"], m["RID"].map(norm_rid)))
        rids = [mp.get(i) or mp.get(i.lstrip("Ii")) or mp.get("I" + i.lstrip("Ii")) for i in ids]
    else:
        rids = [norm_rid(i) for i in ids]
    e_df = pd.DataFrame(emb, index=rids)
    e_df = e_df[e_df.index.notna()]
    dup = int(e_df.index.duplicated().sum())
    e_df = e_df[~e_df.index.duplicated(keep="first")]
    d = coh.merge(e_df, left_on="RID", right_index=True, how="inner").reset_index(drop=True)
    if len(d) < 30:
        raise SystemExit(f"Chi {len(d)} nguoi vua co cohort vua co embedding - kiem tra --id-type/--mri-index.")
    emb_cols = [c for c in d.columns if isinstance(c, (int, np.integer))]
    print(f"Embedding: {len(ids)} vector ({emb.shape[1]} chieu), {dup} RID trung; ghep voi cohort: {len(d)} nguoi, "
          f"{int(d['event'].sum())} su kien.")
    if d["event"].sum() < 20:
        print("[!] Qua it su kien - ket qua rat bat dinh.")

    t, ev = d["time"].to_numpy(float), d["event"].to_numpy(int)
    Xc, Xe = d[a.features].to_numpy(float), d[emb_cols].to_numpy(float)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for k in a.pcs:
        rows = []
        for rep in range(a.reps):
            skf = StratifiedKFold(a.folds, shuffle=True, random_state=rep)
            for fold, (tr, te) in enumerate(skf.split(Xc, ev)):
                imp = SimpleImputer(strategy="median").fit(Xc[tr])
                sc = StandardScaler().fit(imp.transform(Xc[tr]))
                ca_tr, ca_te = (sc.transform(imp.transform(Xc[i])) for i in (tr, te))
                es = StandardScaler().fit(Xe[tr])
                kk = min(k, len(tr) - 1, Xe.shape[1])
                pca = PCA(kk, random_state=0).fit(es.transform(Xe[tr]))
                p_tr, p_te = (pca.transform(es.transform(Xe[i])) for i in (tr, te))
                ps = StandardScaler().fit(p_tr)
                b_tr, b_te = np.hstack([ca_tr, ps.transform(p_tr)]), np.hstack([ca_te, ps.transform(p_te)])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ra, rb = fit_predict(ca_tr, b_tr, ca_te, b_te, t[tr], ev[tr], a.penalizer)
                f = pd.DataFrame(dict(rep=rep, fold=fold, time=t[te], event=ev[te], risk_a=ra, risk_b=rb))
                if a.keep_rid:
                    f.insert(0, "RID", d["RID"].to_numpy()[te])
                rows.append(f)
        oof = pd.concat(rows, ignore_index=True)
        oof.to_csv(a.out / f"oof_predictions_pcs{k}.csv", index=False)
        for rep, g in oof.groupby("rep"):
            ca = np.nanmean([c_index(x.time.values, x.event.values, x.risk_a.values) for _, x in g.groupby("fold")])
            cb = np.nanmean([c_index(x.time.values, x.event.values, x.risk_b.values) for _, x in g.groupby("fold")])
            summary.append(dict(pcs=k, rep=rep, c_index_clinical=ca, c_index_clinical_mri=cb, diff=cb - ca))
    sm = pd.DataFrame(summary)
    sm.to_csv(a.out / "cv_summary.csv", index=False)
    (a.out / "config.json").write_text(json.dumps(dict(
        n_patients=int(len(d)), n_events=int(ev.sum()), features=a.features, emb_dim=int(Xe.shape[1]), pcs=a.pcs,
        penalizer=a.penalizer, folds=a.folds, reps=a.reps), indent=2), encoding="utf-8")
    print("\n=== C-index trung binh theo fold (trung binh qua cac lan lap) ===")
    g = sm.groupby("pcs")[["c_index_clinical", "c_index_clinical_mri", "diff"]].agg(["mean", "std"]).round(4)
    print(g.to_string())
    print(f"\nDa ghi vao {a.out}. Buoc tiep: delta_cindex_ci.py <oof_predictions_pcs*.csv> --rep all")


if __name__ == "__main__":
    main()