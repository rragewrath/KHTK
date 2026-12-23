"""
app_streamlit.py - Demo du doan nguy co va thoi gian chuyen MCI -> AD (DeepSurv).

Chay:   streamlit run deepsurv_mlp/app_streamlit.py
Mac dinh nap mo hinh o results/deepsurv/final_model (tao bang
    python deepsurv_mlp/survival_prediction.py train --data adni_baseline --out results/deepsurv/final_model).
Co the doi thu muc mo hinh bang bien moi truong MODEL_DIR hoac o thanh ben.

LUU Y: cong cu NGHIEN CUU/HOC TAP, khong phai cong cu chan doan. Du lieu ADNI that khong duoc dua vao app;
nguoi dung nhap tay gia tri. Mo hinh gia lap khong co y nghia lam sang.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from survival_prediction import HORIZONS, load_predictor  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.environ.get("MODEL_DIR", os.path.join(ROOT, "results", "deepsurv", "final_model"))

# (nhan, min, max, mac dinh, buoc, kieu)  - khoang gia tri chi de nhap lieu hop ly
SPEC = {
    "AGE": ("Tuổi (năm)", 50.0, 95.0, 73.0, 1.0, "num"),
    "SEX": ("Giới tính", None, None, 0, None, "sex"),
    "EDU": ("Số năm học", 0.0, 25.0, 16.0, 1.0, "num"),
    "MMSE": ("MMSE (0–30)", 0.0, 30.0, 27.0, 1.0, "num"),
    "ADAS13": ("ADAS-Cog 13 (0–85)", 0.0, 85.0, 18.0, 0.5, "num"),
    "FAQ": ("FAQ (0–30)", 0.0, 30.0, 3.0, 1.0, "num"),
    "HIPPO": ("Thể tích hồi hải mã (mm³)", 1000.0, 6000.0, 3200.0, 50.0, "num"),
    "VENTRICLES": ("Thể tích não thất (mm³)", 5000.0, 150000.0, 40000.0, 1000.0, "num"),
    "APOE4": ("Số alen APOE ε4", None, None, 0, None, "apoe"),
    "ABETA": ("Aβ42 dịch não tủy (pg/mL)", 100.0, 2000.0, 1000.0, 10.0, "num"),
    "PTAU": ("p-tau (pg/mL)", 1.0, 120.0, 25.0, 1.0, "num"),
}

st.set_page_config(page_title="MCI → AD: dự đoán nguy cơ", layout="wide")


@st.cache_resource
def get_predictor(path):
    return load_predictor(path)


def read_info(path):
    p = os.path.join(path, "train_info.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def fmt_p(x):
    return f"{100 * float(x):.1f}%"


st.title("Dự đoán nguy cơ và thời gian chuyển từ MCI sang Alzheimer")
st.caption("DeepSurv (MLP + hàm mất mát Cox). Công cụ nghiên cứu/học tập, không dùng để chẩn đoán hoặc quyết định điều trị.")

model_dir = st.sidebar.text_input("Thư mục mô hình", DEFAULT_MODEL)
if not os.path.isfile(os.path.join(model_dir, "preprocess.joblib")):
    st.error(f"Không tìm thấy mô hình ở `{model_dir}`. Hãy huấn luyện trước:\n\n"
             "`python deepsurv_mlp/survival_prediction.py train --data adni_baseline --out results/deepsurv/final_model`\n\n"
             "(hoặc `--data synthetic` để thử với dữ liệu giả lập).")
    st.stop()

pred = get_predictor(model_dir)
info = read_info(model_dir)
if info.get("data_source", "synthetic") == "synthetic":
    st.warning("Mô hình này huấn luyện trên **dữ liệu giả lập**: kết quả không có ý nghĩa lâm sàng.")
else:
    st.sidebar.success(f"Dữ liệu huấn luyện: {info['data_source']}")
if "val_c_index" in info:
    st.sidebar.write(f"C-index (tập val nội bộ): **{info['val_c_index']:.3f}**  \n"
                     f"n_train={info['n_train']}, n_val={info['n_val']}")
st.sidebar.caption("Số liệu đánh giá chính thức nằm ở kết quả run_experiment (tập test riêng), không phải ở đây.")

tab1, tab2, tab3 = st.tabs(["Một bệnh nhân", "Nhiều bệnh nhân (CSV)", "Giải thích"])

with tab1:
    left, right = st.columns([1, 2])
    patient = {}
    with left:
        st.subheader("Đặc trưng đầu vào")
        for c in pred.cols:
            label, lo, hi, dflt, step, kind = SPEC.get(c, (c, -1e6, 1e6, 0.0, 0.1, "num"))
            if kind == "sex":
                v = st.selectbox(label, [0, 1], format_func=lambda x: {0: "Nữ (0)", 1: "Nam (1)"}[x], key=c)
                patient[c] = v
                continue
            if kind == "apoe":
                patient[c] = st.selectbox(label, [0, 1, 2], key=c)
                continue
            unknown = st.checkbox(f"{label}: không có dữ liệu", key=f"na_{c}")
            if unknown:
                patient[c] = np.nan
            else:
                patient[c] = st.number_input(label, min_value=lo, max_value=hi, value=dflt, step=step, key=c)
        st.caption("Kết quả cập nhật ngay khi đổi giá trị.")
    with right:
        out = pred.predict(patient).iloc[0]
        t, S = pred.survival_curve(patient)
        c1, c2, c3 = st.columns(3)
        c1.metric("Nhóm nguy cơ", {"thap": "Thấp", "trung binh": "Trung bình", "cao": "Cao"}[out["risk_group"]])
        med = out["median_time_m"]
        c2.metric("Thời gian trung vị đến AD", "chưa đạt 50%" if not np.isfinite(med) else f"{med:.0f} tháng")
        c3.metric(f"Số tháng chưa chuyển (RMST {int(pred.tau)}m)", f"{out[f'rmst_{int(pred.tau)}m']:.1f}")
        cols = st.columns(len(HORIZONS))
        for col, h in zip(cols, HORIZONS):
            col.metric(f"P(chuyển sang AD ≤ {h} tháng)", fmt_p(out[f"p_convert_{h}m"]))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.step(t, S, where="post", color="#1f4e79", lw=2)
        for h in HORIZONS:
            if h <= t.max():
                ax.axvline(h, color="grey", ls=":", lw=0.8)
                ax.annotate(f"{h}m\n{100 * (1 - np.interp(h, t, S)):.0f}%", (h, np.interp(h, t, S)),
                            textcoords="offset points", xytext=(4, -22), fontsize=8)
        ax.axhline(0.5, color="#c0392b", ls="--", lw=0.8)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Thời gian từ baseline (tháng)")
        ax.set_ylabel("Xác suất chưa chuyển sang AD  S(t|x)")
        ax.set_title("Đường sống sót dự đoán của bệnh nhân này")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
        if any(not np.isfinite(v) for v in patient.values() if isinstance(v, float)):
            st.info("Giá trị thiếu được thay bằng trung vị của tập huấn luyện (kèm cờ 'thiếu'), nên độ chắc chắn thấp hơn.")

with tab2:
    st.write("Tải file CSV, mỗi dòng một bệnh nhân, tên cột trùng tên đặc trưng: " + ", ".join(f"`{c}`" for c in pred.cols))
    up = st.file_uploader("File CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        res = pd.concat([df.reset_index(drop=True), pred.predict(df).round(3)], axis=1)
        st.dataframe(res, use_container_width=True)
        st.download_button("Tải kết quả CSV", res.to_csv(index=False).encode("utf-8"), "du_doan.csv", "text/csv")
        st.caption("Dữ liệu tải lên chỉ xử lý trong phiên này. Không tải dữ liệu ADNI có định danh lên máy chủ công cộng.")

with tab3:
    st.markdown("""
**Cách đọc kết quả**
- **Nhóm nguy cơ**: chia theo tertile của điểm nguy cơ trên tập huấn luyện (thấp/trung bình/cao). Chỉ mang tính tương đối.
- **P(chuyển ≤ H tháng)** = 1 − S(H | x): xác suất mô hình ước lượng bệnh nhân chuyển sang AD trong H tháng.
- **Thời gian trung vị**: thời điểm S(t|x) = 0,5. Nếu đường sống sót không xuống tới 0,5 trong thời gian theo dõi, hiển thị "chưa đạt 50%" thay vì ép ra một con số.
- **RMST**: số tháng trung bình chưa chuyển sang AD trong τ tháng đầu, luôn xác định.

**Giới hạn**
- Mô hình dựa trên giả định tỷ lệ nguy cơ (PH); biến tuổi có dấu hiệu vi phạm PH trong phân tích Cox của nhóm.
- Cỡ mẫu nhỏ (MRI: 149 bệnh nhân, 38 biến cố) nên khoảng bất định lớn; xác suất dự đoán chưa được hiệu chỉnh ngoài mẫu.
- Chưa kiểm định trên cohort độc lập.
""")