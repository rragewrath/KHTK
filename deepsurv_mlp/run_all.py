"""
run_all.py - MOT LENH chay toan bo chuoi ket qua cua bao cao, theo thu tu, dung chung du lieu va seed.

    1. run_pipeline.py   ML (LR/RF/MLP) + DeepSurv/Cox + bang so sanh   -> results/{ml_classification,deepsurv,comparison}/<run>/
    2. cox_hr_ph.py      Hazard ratio + kiem tra PH                     -> results/cox_hr_ph/<run>/
    3. survival_prediction.py train   mo hinh cuoi cho demo             -> results/deepsurv/final_model/
    4. delta_cindex_ci.py  Delta C-index (CI bootstrap), CHI khi co --oof (file out-of-fold cua notebook Colab)
Sau cung ghi results/run_manifest_<run>.json (lenh, phien ban, seed, sha256 cac file dau vao) de "dong bang" ket qua.

Chay:
    python deepsurv_mlp/run_all.py --data adni_baseline --data-dir results/cohort --cohort-csv results/cohort/adni_baseline.csv \\
        --seeds 5 --run-name final (--oof "duong/dan/oof_test_predictions.csv nếu có oof)"
    python deepsurv_mlp/run_all.py --data synthetic --seeds 2 --run-name thu --synthetic-cohort     # thu nhanh, du lieu gia
Mo demo:  streamlit run deepsurv_mlp/app_streamlit.py

Mot buoc loi khong chan cac buoc sau; cuoi cung in bang tong ket OK/FAIL/SKIP. Du lieu ADNI that chi chay tren may nhom.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(name, cmd, log_dir):
    t0 = time.time()
    p = subprocess.run([sys.executable] + cmd, cwd=ROOT, env=ENV, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    os.makedirs(os.path.join(ROOT, log_dir), exist_ok=True)
    with open(os.path.join(ROOT, log_dir, f"{name}.log"), "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n\n" + p.stdout + "\n--- stderr ---\n" + p.stderr)
    ok = p.returncode == 0
    print(f"[{'OK' if ok else 'FAIL'}] {name} ({time.time() - t0:.0f}s)")
    if not ok:
        print("\n".join((p.stdout + p.stderr).strip().splitlines()[-15:]))
    return "OK" if ok else "FAIL"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="ten bo du lieu (adni_baseline) hoac synthetic")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cohort-csv", default=None, help="csv cohort cho cox_hr_ph (1 dong/benh nhan)")
    ap.add_argument("--synthetic-cohort", action="store_true", help="tao cohort gia lap de thu cox_hr_ph")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--horizon", type=int, nargs="+", default=[12, 24, 36])
    ap.add_argument("--tier", default=None)
    ap.add_argument("--run-name", default=time.strftime("final_%Y%m%d_%H%M"))
    ap.add_argument("--oof", default=None, help="oof_test_predictions.csv (notebook Colab) de tinh Delta C-index")
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], choices=["pipeline", "hrph", "final_model", "delta"])
    a = ap.parse_args()

    res_dir = "results"
    logs = f"{res_dir}/run_logs/{a.run_name}"
    d = "deepsurv_mlp/"
    cmds = {}

    c = [d + "run_pipeline.py", "--data", a.data, "--seeds", str(a.seeds), "--run-name", a.run_name,
         "--horizon", *map(str, a.horizon)]
    if a.data_dir:
        c += ["--data-dir", a.data_dir]
    if a.tier:
        c += ["--tier", a.tier]
    if a.parallel:
        c += ["--parallel"]
    cmds["pipeline"] = c

    cohort = a.cohort_csv
    if a.synthetic_cohort:
        sys.path.insert(0, HERE)
        from synthetic_data import make_synthetic_adni
        cohort = f"{res_dir}/cohort_synthetic.csv"
        os.makedirs(os.path.join(ROOT, res_dir), exist_ok=True)
        make_synthetic_adni(800, seed=0).to_csv(os.path.join(ROOT, cohort), index=False)
    if cohort:
        cmds["hrph"] = [d + "cox_hr_ph.py", "--data-csv", cohort, "--out", f"results/cox_hr_ph/{a.run_name}"]

    ft = [d + "survival_prediction.py", "train", "--data", a.data, "--out", "results/deepsurv/final_model"]
    if a.data_dir:
        ft += ["--data-dir", a.data_dir]
    if a.tier:
        ft += ["--tier", a.tier]
    cmds["final_model"] = ft

    if a.oof:
        for m in ("cox_linear", "deepsurv_mlp"):
            cmds[f"delta_{m}"] = [d + "delta_cindex_ci.py", a.oof, "--long", "--model", m,
                                  "--modality-a", "clinical_only", "--modality-b", "fused", "--n-boot", "5000",
                                  "--out", f"results/mri_cv/{a.run_name}/delta_{m}.json"]

    status = {}
    for name, cmd in cmds.items():
        group = "delta" if name.startswith("delta") else name
        status[name] = "SKIP" if group in a.skip else run(name, cmd, logs)
    if not cohort:
        status["hrph"] = "SKIP (thieu --cohort-csv)"
    if not a.oof:
        status["delta"] = "SKIP (thieu --oof)"

    inputs = {}
    for p in [cohort, a.oof]:
        if p:
            full = p if os.path.isabs(p) else os.path.join(ROOT, p)
            if os.path.isfile(full):
                inputs[p] = sha(full)
    pkgs = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "lifelines"):
        try:
            pkgs[m] = __import__(m).__version__
        except Exception:
            pkgs[m] = None
    man = dict(run_name=a.run_name, args=vars(a), python=platform.python_version(), packages=pkgs,
               input_sha256=inputs, status=status, commands={k: " ".join(v) for k, v in cmds.items()},
               note="Dong bang ket qua: luu file nay cung ma nguon (git tag) va ket qua.")
    os.makedirs(os.path.join(ROOT, res_dir), exist_ok=True)
    with open(os.path.join(ROOT, res_dir, f"run_manifest_{a.run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    print("\n=== TONG KET ===")
    for k, v in status.items():
        print(f"  {k:28s} {v}")
    print(f"Manifest: results/run_manifest_{a.run_name}.json | log: {logs}")
    sys.exit(1 if any(v == "FAIL" for v in status.values()) else 0)


if __name__ == "__main__":
    main()