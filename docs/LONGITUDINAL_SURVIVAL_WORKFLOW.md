# Quy trình Nghiên cứu Longitudinal Multimodal Survival (MCI → Alzheimer)

Tài liệu này mô tả rõ **mục tiêu, hiện trạng, kiến trúc mã nguồn và các bước tiếp theo** mà nhóm đang triển khai trên repo `KHTK` cho bài toán dự đoán sống còn theo thời gian (**Time-Dependent Survival Analysis**) chuyển từ **Suy giảm nhận thức nhẹ (MCI)** sang **Sa sút trí tuệ do Alzheimer (AD)** trên dữ liệu **ADNI2 / ADNIGO / ADNI3**.

---

## 1. Bức tranh tổng thể nhóm đang làm gì

```text
[1] DICOM ZIP (LONI IDA)
        │  scripts/preprocessing/convert_adni_dicom_zips_to_nifti.py (dcm2niix)
        ▼
[2] Native NIfTI (<batch>/<image_id>/volume.nii.gz + volume.json)
        │  Google Colab GPU (A100/L4) — Pipeline 5 bước bit-exact FP32 (TF32=OFF):
        │  SynthStrip --gpu → PCA/R04 → Resampling (193×229×197) → Mask Z-score + Fixed Crop v2 (165×205×175) → MedicalNet 3D ResNet-18 (512D)
        ▼
[3] Google Drive: BTL_Neuroscience_MRI/
    ├── batch_baseline150_v2/<id>/          (150 ca baseline ADNI3 — ĐÃ XONG 150/150)
    ├── batch_full_cohort_v1/I<id>/         (1.347 ca mở rộng ĐÃ XONG + 308 ca ưu tiên ĐANG CHẠY)
    └── _exports/batch_full_cohort_v1/      (embedding_features_full_cohort.csv + mri_index_full_cohort.csv + .npy)
        │
        ▼
[4] Đồng lọc & Ghép timeline đa phương thức chống rò rỉ (scripts/build_longitudinal_multimodal_timeline.py)
    └── data/manifests/master/unified_mci_multimodal_timeline_after_308.csv (6.577 mốc sự kiện / 1.284 bệnh nhân MCI)
        │
        ▼
[5] Huấn luyện & Đánh giá 5-fold Time-Dependent Survival (scripts/longitudinal_survival/)
    ├── Clinical-only baselines (Cox tĩnh, Time-Varying Cox, Causal GRU+Attention) — ĐÃ CHẠY XONG MỐC CHUẨN
    └── Multimodal Fusion (Clinical động + MRI 512D theo thời gian) & MRI-only — SẴN SÀNG CHẠY NGAY KHI CÓ _exports/
```

---

## 2. Trạng thái dữ liệu & bảng Timeline đa phương thức (`after_308`)

Toàn bộ dữ liệu lâm sàng (`DXSUM`, `MMSE`, `ADAS13`, `CDR`, `FAQ`, `PTDEMOG`) và danh sách MRI (`master_mri_longitudinal_manifest.csv`) đã được đồng lọc trên cửa sổ **`[first_MCI, first_AD)`** với các ràng buộc chống rò rỉ mục tiêu (target leakage):

- Loại toàn bộ buổi khám và ảnh MRI **trước mốc MCI đầu tiên** (chỉ giữ ảnh screening ADNI `≤ 90 ngày` trước baseline nếu chẩn đoán đầu tiên của bệnh nhân là MCI).
- Loại toàn bộ buổi khám và ảnh MRI **tại hoặc sau ngày chẩn đoán Dementia** (`≥ first_dementia_date`), đồng thời loại mọi ảnh MRI gắn với buổi khám gần nhất đã là Dementia (`0` buổi khám Dementia và `0` ảnh MRI gắn Dementia trong đầu vào).
- Ghép 1-1 gần nhau nhất giữa ngày chụp MRI và buổi khám lâm sàng trong vòng **`±30 ngày`** với mốc thời gian nhân quả **`max(clin_dt, mri_dt)`** (0% look-ahead); không gộp 2 ảnh MRI chụp ở 2 ngày khác nhau.

| Chỉ số | Bộ `downloaded` (`1.497` ảnh) | Bộ `after_308` (`1.497 + 308` ảnh) |
|---|---:|---:|
| File timeline | [`unified_mci_multimodal_timeline_downloaded.csv`](../data/manifests/master/unified_mci_multimodal_timeline_downloaded.csv) | [`unified_mci_multimodal_timeline_after_308.csv`](../data/manifests/master/unified_mci_multimodal_timeline_after_308.csv) |
| Tổng số bệnh nhân MCI | 1.284 | **1.284** (1.233 có thời gian theo dõi > 0) |
| Số ca chuyển sang AD (`DXDDUE = 1`) | 303 | **303** |
| Tổng số mốc sự kiện (events) | 6.511 | **6.577** |
| — `CLIN_AND_MRI` (MRI + Lâm sàng) | 795 | **1.025** (+230) |
| — `MRI_ONLY` | 188 | **254** (+66) |
| — `CLIN_ONLY` | 5.528 | **5.298** (-230) |
| Bệnh nhân có ≥ 1 ảnh MRI | 716 | **726** |
| Bệnh nhân có ≥ 2 mốc MRI longitudinal | 144 | **254** (+110, tăng ~76%) |
| Ảnh MRI sạch giữ lại sau đồng lọc | 1.493 | **1.789** |

---

## 3. Kiến trúc pipeline Modeling chống Immortal-Time Bias (`scripts/longitudinal_survival/`)

Một lỗi phổ biến khi áp dụng mô hình chuỗi (GRU / Transformer) cho bài toán sống còn là đưa toàn bộ chuỗi đến hết thời điểm $T_i$ rồi tính C-index tổng thể — khi đó mô hình có thể "gian lận" bằng độ dài chuỗi hoặc thời gian lớn nhất (immortal-time / length leakage).

Pipeline trong [`scripts/longitudinal_survival/`](../scripts/longitudinal_survival/) loại bỏ hoàn toàn lỗi này bằng thiết kế **Counting-Process Time-Dependent Survival**:

1. **Chia tập ở cấp bệnh nhân ([`splits.py`](../scripts/longitudinal_survival/splits.py)):**
   - 5-fold Stratified K-Fold theo `RID` (`seed=42`), phân tầng đồng thời theo `(patient_event_ad, has_longitudinal_mri_ge2)` trên `1.233` bệnh nhân có `patient_time_months > 0` (`51` bệnh nhân có thời gian theo dõi `0` bị loại khỏi risk set).
   - Mỗi fold có `246–247` bệnh nhân, `60–61` ca chuyển AD (~24,3–24,8%) và `50–51` bệnh nhân có ≥ 2 mốc MRI longitudinal; **0% trùng `RID`** giữa train và test.
2. **Tiền xử lý đặc trưng chỉ fit trên tập train ([`dataset.py`](../scripts/longitudinal_survival/dataset.py)):**
   - `FoldClinicalPreprocessor` tính trung vị điền khuyết và chuẩn hóa Z-score **chỉ trên bệnh nhân thuộc training fold**, thêm cột chỉ báo thiếu (`*_missing`) và độ trễ thời gian (`log1p(months_from_first_mci)`, `log1p(delta_t_clin_months)`, `log1p(delta_t_mri_months)`).
3. **Mô hình nhân quả nghiêm ngặt ([`models.py`](../scripts/longitudinal_survival/models.py)):**
   - `LongitudinalMultimodalSurvivalNet`: tách encoder cho Clinical và MRI 512D (nhân trực tiếp với `mask_clin`, `mask_mri` để xử lý tự nhiên cả 3 loại event `CLIN_AND_MRI`, `CLIN_ONLY`, `MRI_ONLY`), kết hợp **GRU một chiều** + **Causal Self-Attention** (mask tam giác dưới — bước $t$ tuyệt đối không nhìn thấy dữ liệu tại $t+1$).
   - Early stopping dùng tách nội bộ 80/20 trong training fold, không chạm outer test fold.
4. **Hàm mất mát và thước đo nhân quả ([`metrics.py`](../scripts/longitudinal_survival/metrics.py)):**
   - **Counting-process Cox Partial Likelihood (Breslow):** tại mỗi thời điểm biến cố $T_j$, risk set $\mathcal{R}(T_j)$ chỉ gồm các khoảng đang hoạt động thỏa $t_{\text{start}} < T_j \le t_{\text{stop}}$.
   - **Time-Dependent C-index** trên đúng risk set nhân quả, kèm **Landmark C-index & Horizon AUC** tại mốc $L = 0$ tháng (dự đoán 24 tháng) và mốc $L = 12$ tháng (dự đoán 36 tháng, tức 24 tháng tiếp theo).

---

## 4. Kết quả chính thức 5-fold CV, Ablation & Đối chứng Shuffled-MRI (Đã đóng băng)

Toàn bộ `1.805` ảnh MRI (`150` baseline + `1.347` đợt mở rộng + `308` ảnh ưu tiên; convert `308/308 PASS`, khớp **`1.279 / 1.279` = `100%`** mốc MRI trong timeline `after_308`) đã được xuất tại [`results/embeddings/batch_full_cohort_v1/`](../results/embeddings/batch_full_cohort_v1/) và đánh giá bằng bộ thí nghiệm có kiểm soát [`scripts/longitudinal_survival/run_phase3_ablation.py`](../scripts/longitudinal_survival/run_phase3_ablation.py) (5-fold patient-level CV, fit PCA/chuẩn hóa chỉ trong train fold, kèm **Negative Control xáo trộn vector MRI** giữ nguyên `mask_mri` & thời điểm chụp, và **500 lần Paired Patient-Clustered Bootstrap**):

### 4.1. Toàn bộ Cohort MCI (`N = 1.233` bệnh nhân, `303` biến cố AD, `6.577` events)

| Mô hình (5-fold CV) | TD C-index (Mean ± SD) | Landmark 0m C-index | AUC@24m | Landmark 12m C-index | AUC@36m |
|---|---:|---:|---:|---:|---:|
| `cox_baseline_clin` (Lâm sàng tĩnh $t=0$) | `0.8105 ± 0.0241` | **`0.8077`** | **`0.8533`** | `0.8134` | `0.8626` |
| `cox_tv_clin` (Cox động lâm sàng thuần) | `0.8401 ± 0.0258` | `0.7895` | `0.8341` | **`0.8371`** | **`0.8823`** |
| `cox_tv_mri_pca16` (Cox động + MRI PCA-16) | `0.8389 ± 0.0244` | `0.7874` | `0.8276` | `0.8368` | `0.8821` |
| `cox_tv_mri_pca32` (Cox động + MRI PCA-32) | `0.8381 ± 0.0239` | `0.7849` | `0.8264` | `0.8346` | `0.8811` |
| `cox_tv_mri_pca32_shuffled_ctrl` *(Negative Control)* | `0.8356 ± 0.0268` | `0.7872` | `0.8296` | `0.8347` | `0.8804` |
| `gru_attn_clin` (Causal GRU+Attn lâm sàng thuần) | `0.8488 ± 0.0274` | `0.7741` | `0.8231` | `0.8181` | `0.8601` |
| `gru_attn_res_gated_pca32` (Res-Gated Multimodal) | **`0.8518 ± 0.0193`** | `0.7732` | `0.8284` | `0.8268` | `0.8708` |
| `gru_attn_res_gated_pca32_shuffled_ctrl` *(Negative Control)* | `0.8514 ± 0.0195` | `0.7753` | `0.8289` | `0.8264` | `0.8708` |

### 4.2. Tập con Bệnh nhân có MRI (`N = 686` bệnh nhân, `177` biến cố AD)

| Mô hình (5-fold CV) | TD C-index (Mean ± SD) | Landmark 0m C-index | AUC@24m | Landmark 12m C-index | AUC@36m |
|---|---:|---:|---:|---:|---:|
| `cox_baseline_clin` (Lâm sàng tĩnh $t=0$) | `0.8439 ± 0.0229` | **`0.8700`** | **`0.9240`** | `0.8374` | `0.8832` |
| `cox_tv_clin` (Cox động lâm sàng thuần) | `0.8781 ± 0.0247` | `0.8310` | `0.8725` | **`0.8691`** | **`0.9019`** |
| `cox_tv_mri_pca16` (Cox động + MRI PCA-16) | `0.8763 ± 0.0241` | `0.8359` | `0.8633` | `0.8683` | `0.8987` |
| `cox_tv_mri_pca32` (Cox động + MRI PCA-32) | `0.8743 ± 0.0253` | `0.8324` | `0.8741` | `0.8671` | `0.8975` |
| `gru_attn_clin` (Causal GRU+Attn lâm sàng thuần) | **`0.8875 ± 0.0175`** | `0.8248` | `0.8695` | `0.8494` | `0.8906` |
| `gru_attn_res_gated_pca32` (Res-Gated Multimodal) | `0.8814 ± 0.0185` | `0.7770` | `0.8290` | `0.8527` | `0.8969` |
| `gru_attn_res_gated_pca32_shuffled_ctrl` *(Negative Control)* | `0.8825 ± 0.0182` | `0.7785` | `0.8344` | `0.8536` | `0.8976` |
| `cox_tv_mri_only_pca16` *(Chỉ MRI 512D → PCA-16)* | `0.6094 ± 0.0564` | `0.5176` | `0.5175` | `0.6029` | `0.6078` |
| `cox_tv_mri_only_pca32` *(Chỉ MRI 512D → PCA-32)* | `0.6085 ± 0.0769` | `0.5053` | `0.5306` | `0.6013` | `0.6115` |
| `gru_attn_mri_only_pca32` *(Chỉ MRI GRU+Attn)* | `0.5562 ± 0.0607` | `0.4886` | `0.5619` | `0.5763` | `0.5880` |

### 4.3. Kết luận khoa học chặt chẽ (Paired Bootstrap & Kaplan-Meier)

1. **Hiệu quả của mô hình động theo thời gian (Longitudinal) đạt ý nghĩa thống kê rất cao ($p < 0,002$):**
   - Toàn cohort (`N=1.233`): `cox_tv_clin` vượt `cox_baseline_clin` thêm **$\Delta = +0,0282$** (95% CI `[+0,0148, +0,0431]`, $p < 0,002$); `gru_attn_clin` đạt trung bình 5-fold **`0,8488 ± 0,0274`** (vượt `+0,0383` so với baseline tĩnh).
   - Tập có MRI (`N=686`): `cox_tv_clin` vượt `cox_baseline_clin` thêm **$\Delta = +0,0339$** (95% CI `[+0,0159, +0,0553]`, $p < 0,002$); `gru_attn_clin` đạt **`0,8875 ± 0,0175`**.
   - **Phân tầng nguy cơ Out-of-Fold tại mốc 12 tháng (`1.089` bệnh nhân còn theo dõi, `266` ca chuyển AD sau tháng 12):** chia 3 nhóm nguy cơ Thấp / Trung bình / Cao tách biệt cực mạnh (`cox_tv_clin`: log-rank $\chi^2 = 337,61$, $p = 4,89 \times 10^{-74}$; `gru_attn_clin`: $\chi^2 = 319,79$, $p = 3,62 \times 10^{-70}$).
2. **Tín hiệu độc lập và giới hạn của `MedicalNet` đóng băng (được chứng minh bằng đối chứng `Shuffled-MRI`):**
   - Riêng đặc trưng MRI đóng băng (`cox_tv_mri_only_pca16`) đạt TD C-index **`0,6094 ± 0,0564`** (vượt mức ngẫu nhiên `0,50`, xác nhận lại nhất quán phát hiện từ bộ 149 ca ban đầu).
   - Khi ghép với chuỗi lâm sàng động, chênh lệch giữa MRI thật và đối chứng `Shuffled-MRI` (giữ nguyên hoàn toàn lịch chụp & `mask_mri`) là **không có ý nghĩa thống kê** (`N=1.233`: $\Delta = +0,0003$, 95% CI `[-0,0009, +0,0016]`, $p = 0,652$; `N=686`: $\Delta = -0,0016$, $p = 0,986$). Điều này chứng minh mức nhích nhẹ `0,8488 → 0,8518` trên toàn cohort bắt nguồn từ hiện tượng **informative MRI-availability confounding** (bệnh nhân ổn định lâu năm mới kịp chụp lặp MRI ở ADNI3: tỷ lệ AD nhóm ≥ 2 MRI chỉ `15,7%` với trung vị theo dõi `84,8` tháng so với `31,7%` ở nhóm 1 MRI).
   - **Định hướng cải thiện tiếp theo:** thay vì dùng encoder `MedicalNet` đóng băng (pretrained trên 23 tập phân đoạn đa cơ quan tổng quát), bước nghiên cứu tiếp theo nên **fine-tune end-to-end 3D CNN trên `zscore_crop/preprocessed.nii.gz`** hoặc trích xuất **thể tích vùng giải phẫu đặc hiệu Alzheimer (hồi hải mã, thùy thái dương trong)**.

### 4.4. Nâng cấp đặc trưng MRI bằng SynthSeg 2.0 Volumetrics & So sánh trực tiếp với MedicalNet

Toàn bộ **`1.279 / 1.279` (100%)** ảnh MRI trong timeline `after_308` đã được phân vùng tự động 32 cấu trúc giải phẫu bằng **SynthSeg 2.0 ONNX** trên Colab GPU ([`results/embeddings/batch_full_cohort_v1/synthseg_volumes_full_cohort.csv`](../results/embeddings/batch_full_cohort_v1/synthseg_volumes_full_cohort.csv)) và chuẩn hóa theo tổng thể tích nội sọ (`eTIV`) thành **15 đặc trưng giải phẫu Alzheimer + 3 tốc độ teo nhân quả theo năm** ([`synthseg_features.py`](../scripts/longitudinal_survival/synthseg_features.py), [`run_synthseg_experiment.py`](../scripts/longitudinal_survival/run_synthseg_experiment.py)):

| Bài toán / Cohort | MedicalNet 512D đóng băng | **SynthSeg 2.0 (15D + tốc độ teo)** | Chênh lệch / Ý nghĩa |
|---|---:|---:|---|
| **MRI-only TV-Cox (`N=686`)** | `0.6094 ± 0.0564` | **`0.7058 ± 0.0382`** | **+0,0964 TD C-index** (`AUC@36m: 0.6078 → 0.7186`) |
| **MRI-only GRU+Attn (`N=686`)** | `0.5562 ± 0.0607` | **`0.7187 ± 0.0425`** | **+0,1625 TD C-index** (`AUC@36m: 0.5880 → 0.7460`) |
| **Sàng lọc sớm (`Basic Clin: Tuổi/Giới/Học vấn/MMSE`, `N=686`)** | `Basic Clin`: `0.7430` (`LM0: 0.6851`) | **`+ SynthSeg`: `0.7598` (`LM0: 0.7227`)** | **+0,0376 Landmark 0m C-index** (+0,0590 so với `Shuffled Ctrl: 0.6637`) |
| **Full Dynamic Clinical + Res-Gated (`N=1.233`)** | `0.8518` *(vs Shuffled `0.8514`, $p=0.326$)* | **`0.8523 ± 0.0199`** *(vs Shuffled `0.8513`, $p_{\text{1-sided}}=0.048$)* | Cao nhất toàn dự án; vượt đối chứng xáo trộn ($p<0.05$ one-sided) |
| **Full Dynamic Cox + SynthSeg (`N=686`)** | `LM0: 0.8359` / `AUC@36m: 0.8987` | **`LM0: 0.8462` / `AUC@36m: 0.9051`** | Cao nhất toàn bộ ở Landmark 12m AUC@36m (`0.9051`) |

### 4.5. Hiệu chuẩn (IPCW Brier/IBS) & Top Yếu tố Lâm sàng Động (Hazard Ratios)

Kết quả từ [`run_dynamic_clinical_benchmark.py`](../scripts/longitudinal_survival/run_dynamic_clinical_benchmark.py) trên `N=1.233` bệnh nhân (`303` biến cố AD):
- **Mô hình tĩnh suy giảm mạnh ở mốc 24 tháng (`LM24 C-index = 0.8038`, `AUC@48m = 0.8383`)**, trong khi `cox_tv_current_only` giữ vững **`0.8411` C-index / `0.8803` AUC** (+0,0420 AUC).
- `deepsurv_dynamic_mlp` đạt TD C-index **`0.8489 ± 0.0241`**; `gru_attn_dynamic` đạt **IPCW IBS thấp nhất (hiệu chuẩn tốt nhất) tại mốc 12 tháng (`0.0900`)**.
- **Top yếu tố nguy cơ có ý nghĩa thống kê (HR trên +1 SD):** `TOTAL13` (`HR=1.11`, $p=0.00023$), `FAQTOTAL` (`HR=1.10`, $p=0.00056$), `adas13_running_max` (`HR=1.10`, $p=0.00051$), `CDRSB` (`HR=1.09`, $p=0.0014$), `faq_running_max` (`HR=1.08`, $p=0.0052$).

### 4.6. Biểu đồ & Artifact đầu ra
- Bảng tổng hợp & JSON đầy đủ: [`phase3_ablation_table.csv`](../results/longitudinal_survival/phase3_ablation_table.csv), [`synthseg_benchmark_table.csv`](../results/longitudinal_survival/synthseg_benchmark_table.csv), [`dynamic_clinical_benchmark_table.csv`](../results/longitudinal_survival/dynamic_clinical_benchmark_table.csv), [`dynamic_clinical_hazard_ratios.csv`](../results/longitudinal_survival/dynamic_clinical_hazard_ratios.csv).
- Biểu đồ (đồng bộ sẵn vào [`scientific_report/figures/longitudinal_survival/`](../scientific_report/figures/longitudinal_survival/)):
  - [`fig1_model_comparison_td_cindex.png`](../scientific_report/figures/longitudinal_survival/fig1_model_comparison_td_cindex.png) — So sánh 5-fold TD C-index & Shuffled-MRI Control (MedicalNet).
  - [`fig2_landmark_horizon_auc.png`](../scientific_report/figures/longitudinal_survival/fig2_landmark_horizon_auc.png) — Landmark 0m→24m vs 12m→36m ROC-AUC.
  - [`fig3_kaplan_meier_12m_landmark.png`](../scientific_report/figures/longitudinal_survival/fig3_kaplan_meier_12m_landmark.png) — Đường cong Kaplan-Meier phân tầng nguy cơ tại mốc 12 tháng.
  - [`fig4_dynamic_clinical_hr_and_calibration.png`](../scientific_report/figures/longitudinal_survival/fig4_dynamic_clinical_hr_and_calibration.png) — Hazard Ratio Forest Plot & IPCW IBS Calibration.
  - [`fig5_medicalnet_vs_synthseg_comparison.png`](../scientific_report/figures/longitudinal_survival/fig5_medicalnet_vs_synthseg_comparison.png) — Đối chiếu trực tiếp MedicalNet 512D vs SynthSeg 2.0 Volumetrics.

## 5. Lệnh tái lập toàn bộ thí nghiệm

```bash
# 1. Bộ đối chứng MedicalNet 512D (5-fold CV + Shuffled-MRI Control + Paired Bootstrap)
python scripts/longitudinal_survival/run_phase3_ablation.py --epochs 80 --n-boot 500 --seed 42
python scripts/longitudinal_survival/plot_phase3_results.py

# 2. Bộ Dynamic Clinical Time-Dependent Survival (IPCW IBS + Hazard Ratios + fig4)
python scripts/longitudinal_survival/run_dynamic_clinical_benchmark.py --epochs 80 --n-boot 500 --seed 42

# 3. Bộ SynthSeg 2.0 Anatomical Volumetrics (15D + tốc độ teo + Shuffled Control + fig5)
python scripts/longitudinal_survival/run_synthseg_experiment.py --epochs 80 --n-boot 500 --seed 42
python scripts/longitudinal_survival/plot_synthseg_comparison.py
```
