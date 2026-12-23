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

## 4. Kết quả mốc chuẩn 5-fold Clinical-only (Đã chạy & kiểm chứng)

Chạy bằng lệnh trên `unified_mci_multimodal_timeline_after_308.csv` (`1.233` bệnh nhân đủ điều kiện, `303` biến cố AD, `seed=42`, GPU CUDA):

```bash
python scripts/longitudinal_survival/run_longitudinal_experiment.py \
  --timeline data/manifests/master/unified_mci_multimodal_timeline_after_308.csv \
  --mode clinical_only --epochs 80 --patience 15
```

| Mô hình (5-fold CV, Clinical-only) | Time-Dep C-index | Landmark 0m C-index | Landmark 0m AUC@24m | Landmark 12m C-index | Landmark 12m AUC@36m |
|---|---:|---:|---:|---:|---:|
| `cox_baseline` (Lâm sàng tĩnh tại $t=0$) | `0.8105 ± 0.0241` | `0.8077 ± 0.0332` | `0.8533 ± 0.0727` | `0.8134 ± 0.0195` | `0.8626 ± 0.0339` |
| `cox_time_varying` (Cox động theo thời gian) | `0.8401 ± 0.0258` | `0.7895 ± 0.0243` | `0.8341 ± 0.0622` | **`0.8371 ± 0.0181`** | **`0.8823 ± 0.0295`** |
| `longitudinal_gru_attention` (GRU+Attn nhân quả) | **`0.8411 ± 0.0284`** | `0.7653 ± 0.0145` | `0.8264 ± 0.0621` | `0.8140 ± 0.0133` | `0.8656 ± 0.0236` |

**Nhận xét bước đầu:** Cập nhật động dữ liệu lâm sàng theo thời gian (`cox_time_varying` và `longitudinal_gru_attention`) giúp tăng rõ rệt Time-Dependent C-index thêm **+0,030** so với mô hình tĩnh tại baseline (`0,8105 → 0,8401–0,8411`). Đây là mốc so sánh chuẩn để đo giá trị gia tăng khi ghép thêm **MRI 512D longitudinal**.

---

## 5. Bước tiếp theo ngay khi Colab chạy xong 308 ảnh MRI

1. **Xuất bảng embedding trên Colab (~20 giây):** chạy cell Fast Export để tạo 3 file trong `MyDrive/BTL_Neuroscience_MRI/_exports/batch_full_cohort_v1/`:
   - `embedding_features_full_cohort.csv`
   - `mri_index_full_cohort.csv`
   - `embedding_matrix_full_cohort.npy`
2. **Tải 3 file đó về máy** và đặt vào `results/embeddings/batch_full_cohort_v1/` (hoặc `data/processed/embeddings/derived/`).
3. **Chạy so sánh Multimodal & MRI-only trên đúng cùng 5-fold split:**
   ```bash
   # So sánh đầy đủ: Cox baseline vs Time-Varying Cox vs Clinical GRU+Attn vs Multimodal (Clinical + MRI 512D) GRU+Attn
   python scripts/longitudinal_survival/run_longitudinal_experiment.py \
     --timeline data/manifests/master/unified_mci_multimodal_timeline_after_308.csv \
     --embeddings-csv results/embeddings/batch_full_cohort_v1/embedding_features_full_cohort.csv \
     --mode multimodal --epochs 80 --patience 15

   # Đánh giá riêng nhánh MRI-only longitudinal (726 bệnh nhân có MRI)
   python scripts/longitudinal_survival/run_longitudinal_experiment.py \
     --timeline data/manifests/master/unified_mci_multimodal_timeline_after_308.csv \
     --embeddings-csv results/embeddings/batch_full_cohort_v1/embedding_features_full_cohort.csv \
     --mode mri_only --epochs 80 --patience 15
   ```
4. **Cập nhật báo cáo khoa học** ([`scientific_report/`](../scientific_report/)) với bảng kết quả đối chiếu cuối cùng giữa `Clinical-only`, `MRI-only` và `Multimodal Longitudinal Fusion`.
