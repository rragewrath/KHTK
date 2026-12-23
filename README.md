# BTL_Neuroscience

Thiết kế, trạng thái và các quyết định phương pháp Survival Analysis được tổng hợp tại [`docs/SURVIVAL_ANALYSIS_DESIGN.md`](docs/SURVIVAL_ANALYSIS_DESIGN.md).

## Cấu trúc thư mục chính

| Thư mục / tệp | Vai trò |
|---|---|
| [`MedicalNet/`](MedicalNet/) | Mã nguồn upstream `Tencent/MedicalNet` (3D ResNet-18 encoder cho MRI T1w; commit `20f76aaab5cac8056eaf50b79ed97c09dbfbd3bd`). |
| [`notebooks/`](notebooks/) | Notebook Colab gốc ([`original_colab_notebook.ipynb`](notebooks/colab_pipeline/original_colab_notebook.ipynb)), notebook portable [`colab_mri_pipeline.ipynb`](notebooks/colab_mri_pipeline.ipynb), notebook chạy & đối chiếu 150 ca baseline [`colab_baseline150_preprocessing.ipynb`](notebooks/colab_baseline150_preprocessing.ipynb) và notebook chạy song song xuyên đêm toàn cohort [`colab_full_cohort_overnight.ipynb`](notebooks/colab_full_cohort_overnight.ipynb). |
| [`scripts/`](scripts/) | Các script MRI pipeline dùng chung Windows/Linux (`run_pipeline.py`, `run_portable_pipeline.py`, `runtime_config.py`, `provenance.py`, `portable_pipeline.py`, `mri_batch_executor.py`, `process_lifecycle.py`), bộ chuyển đổi DICOM ZIP → NIfTI (`preprocessing/convert_adni_dicom_zips_to_nifti.py`), bộ tạo/lọc manifest & timeline đa phương thức (`build_master_manifest.py`, `filter_mci_survival_clean_mri.py`, `build_longitudinal_multimodal_timeline.py`), gói huấn luyện **Longitudinal Multimodal Time-Dependent Survival** (`longitudinal_survival/`), cùng các giai đoạn `preprocessing/`, `feature_extraction/`, `validation/`. Xem [`docs/COLAB_PORTABLE_PIPELINE.md`](docs/COLAB_PORTABLE_PIPELINE.md) và [`docs/LONGITUDINAL_SURVIVAL_WORKFLOW.md`](docs/LONGITUDINAL_SURVIVAL_WORKFLOW.md). |
| [`assets/public/`](assets/public/README.md) | Template `MNI152NLin2009cSym`, SynthStrip (`mri_synthstrip`, `synthstrip.1.pt`), manifests, `SHA256SUMS.txt` và hướng dẫn checkpoint MedicalNet local tại [`assets/public/pretrained/README.md`](assets/public/pretrained/README.md). |
| [`configs/preprocessing_config.json`](configs/preprocessing_config.json) | Cấu hình chuẩn hóa không gian, crop ứng viên, chuẩn hóa cường độ và metadata MedicalNet / SynthStrip. |
| [`deepsurv_mlp/`](deepsurv_mlp/README.md) | Exporter cohort ADNI (`build_cohort.py`), prototype DeepSurv/Cox cho clinical vectors (`deepsurv.py`, `run_experiment.py`) và classifier baseline 24 tháng (`run_baselines.py`). |
| [`ml_classification/`](ml_classification/README.md) | Nhánh phân loại 12/24/36 tháng (Logistic Regression, Random Forest, MLP). |
| [`data/`](data/README.md) | Dữ liệu ADNI cục bộ, manifest MRI, NIfTI và các artifact đã xử lý chuẩn hóa tại `data/processed/`. |
| [`docs/`](docs/SURVIVAL_ANALYSIS_DESIGN.md) | Tài liệu thiết kế chuẩn, báo cáo migration/bảo vệ dữ liệu và audit 5-fold CV (`docs/audits/colab_5fold/`). |
| [`scientific_report/`](scientific_report/) | Khung báo cáo LaTeX (`main.tex`), bảng tổng hợp 5-fold CV, hình minh họa và bản thảo tiếng Việt. |
| [`tests/`](tests/) | Unit tests cho cohort builder, preprocessing, datasets và classification baselines. |

## Tạo cohort và nhãn Tier A

Chạy từ thư mục gốc của repo với các bảng `DXSUM`, `PTDEMOG`, `MMSE`, `ADAS` và `FAQ` trong `data/raw/clinical/`.

```bash
python deepsurv_mlp/build_cohort.py --data-dir data/raw/clinical --snapshot 29Nov2026 --output-dir results/cohort
```

Chạy lệnh trên máy có quyền truy cập dữ liệu ADNI được phê duyệt; không đưa các CSV nguồn hoặc cohort đầu ra lên Git. Script tạo/cập nhật các tệp trong `results/cohort/`, thư mục local đã được Git bỏ qua. Log terminal và `cohort_summary.json` chỉ chứa số liệu tổng hợp.

- `adni_baseline.csv`: `RID, time, event, AGE, SEX, EDU, MMSE, ADAS13, FAQ`; mỗi `RID` có tối đa một dòng, `time` tính theo tháng.
- `adni_24m.csv`: `RID, event_24m, AGE, SEX, EDU, MMSE, ADAS13, FAQ`. Nhãn `0/1` chỉ được ghi khi đã quan sát đủ thông tin theo quy tắc 24 tháng hiện hành; các trường hợp kiểm duyệt sớm/không xác định bị bỏ khỏi bảng này.
- `cohort_summary.json`: JSON keys `input_snapshot`, `score_lookback_days`, `mci_at_baseline`, `exclusions`, `survival_rows`, `alzheimer_events`, `censoring`, `binary_24m`, `missing_features`, `validation`; các trường validation chỉ là số liệu tổng hợp.

Exporter kiểm tra khóa participant duy nhất, event/label hợp lệ, duration dương, membership và đặc trưng của bảng 24 tháng so với cohort survival, cùng mốc ngày của predictors. Nếu đạt, `cohort_summary.json` ghi `validation.status = "PASS"` và các số đếm aggregate; nếu lỗi, export dừng với thông báo tổng hợp, không in ID cá nhân. Chỉ dùng output downstream khi validation pass; các file cohort là local-only.

**Trạng thái export (2026-12-16):** exporter đã chạy cục bộ trên snapshot ADNI `29Nov2026` và tạo đủ ba file trong `results/cohort/`. Validation `PASS`: 1.154 baseline rows/participants duy nhất, 403 events, 751 censored; bảng 24 tháng có 900 rows (198 positive, 702 negative), 254 trường hợp chưa đủ nhãn bị loại. Không có duration/event mismatch hoặc predictor sau baseline. Các file nằm dưới `results/` bị ignore bởi Git. Đây là cohort clinical tổng thể, chưa phải bảng đã nối riêng với 150 MRI baseline hay CNN tensor/embedding.

Mốc ban đầu là lượt `bl` có `DIAGNOSIS = 2` sớm nhất theo `EXAMDATE`. Người đã có sa sút trí tuệ tại hoặc trước mốc, hoặc thiếu thời gian theo dõi dương, bị loại. Điểm `MMSE`, `ADAS13` và `FAQ` lấy từ phép đo hợp lệ gần nhất trong khoảng từ 90 ngày trước mốc đến hết ngày mốc. Thông tin nhân khẩu lấy từ lần ghi hợp lệ gần nhất đến ngày mốc. Tuổi được tính theo năm sinh. Các giá trị thiếu để trống để xử lý sau khi chia tập.

Biến cố dùng ngày khám đầu tiên ghi nhận sa sút trí tuệ do Alzheimer. Ở ADNI1, dùng `DXAD = 1` và `DXAPP` thuộc nhóm *probable* hoặc *possible*. Ở các pha còn lại, dùng `DXDDUE = 1`. Sa sút trí tuệ do nguyên nhân khác được kiểm duyệt tại ngày ghi nhận trong phân tích nguy cơ theo nguyên nhân. Nếu nguyên nhân chưa rõ hoặc kết quả cùng ngày mâu thuẫn, dừng ở lần khám gần nhất có bằng chứng chưa sa sút trí tuệ. `time` được tính từ chênh lệch số ngày, chia cho 30,4375. [Tài liệu chẩn đoán ADNI](https://adni.loni.usc.edu/quick-start-guide-asset101625/diagnostic.html)

## Classifier baseline Tier A (nhánh phụ)

Đây là nhánh phân loại phụ cho nhãn 24 tháng, không phải mô hình nghiên cứu survival trọng tâm. Cài NumPy, pandas và scikit-learn để chạy. Lệnh cần bảng phân tập participant-level `results/splits/patient_splits.csv` với hai cột `RID` và `split`; file này hiện chưa có trong workspace, nên nhánh chưa sẵn sàng chạy trên cohort thật. Mỗi `RID` cần đúng một split `train`, `validation` hoặc `test`, và mỗi tập cần có cả nhãn 0 và 1.

```bash
python3 deepsurv_mlp/run_baselines.py
```

Cả hai mô hình điền trung vị và thêm cột chỉ báo thiếu dựa trên train. Logistic Regression chuẩn hóa đầu vào. Chương trình chọn `C` của Logistic Regression và `min_samples_leaf` của Random Forest (300 cây) theo Average Precision trên validation. Ngưỡng phân loại tối đa hóa sensitivity + specificity − 1 trên validation. Khi chạy thành công, kết quả được ghi vào `results/baselines/classification_24m/metrics.csv`; output này hiện chưa tồn tại và lệnh còn cần split file ở trên.

## Hướng nghiên cứu chính: 3D CNN (MedicalNet) + DeepSurv / Cox

Hướng nghiên cứu trọng tâm dùng MRI T1w baseline làm đầu vào 3D CNN encoder (`MedicalNet` 3D ResNet-18 đóng băng, trích xuất embedding 512 chiều từ `layer4` + global average pooling), kết hợp với clinical features trong mô hình survival (Cox / DeepSurv với Cox partial-likelihood loss).

- **Mã nguồn và checkpoint MedicalNet:** mã nguồn `Tencent/MedicalNet` được đặt trực tiếp tại thư mục gốc [`MedicalNet/`](MedicalNet/). File trọng số pretrained `resnet_18_23dataset.pth` (`125.88 MiB`) vượt giới hạn file Git chuẩn nên được lưu cục bộ (ignored bởi Git) tại `results/pretrained_weights/resnet_18_23dataset.pth` — xem chi tiết và SHA-256 tại [`assets/public/pretrained/README.md`](assets/public/pretrained/README.md) cùng [`configs/preprocessing_config.json`](configs/preprocessing_config.json).
- **Trạng thái thí nghiệm 5-fold CV (artifact đã hợp nhất vào `data/processed/`):** các artifact MRI đã xử lý, brain masks, embedding 512 chiều, metadata và bảng nối cho 149 người (38 biến cố Alzheimer, 111 non-events) đã được hợp nhất vào các thư mục chuẩn dưới `data/processed/` (xem [`data/processed/DATA_CATALOG.md`](data/processed/DATA_CATALOG.md)). Kết quả đóng băng và kiểm toán khoa học (`PASS_WITH_CAVEATS`) nằm tại [`docs/audits/colab_5fold/derived/results_freeze_5fold/RESULTS_SUMMARY.md`](docs/audits/colab_5fold/derived/results_freeze_5fold/RESULTS_SUMMARY.md) và [`docs/audits/colab_5fold/derived/final_scientific_consistency_audit/FINAL_SCIENTIFIC_CONSISTENCY_AUDIT.md`](docs/audits/colab_5fold/derived/final_scientific_consistency_audit/FINAL_SCIENTIFIC_CONSISTENCY_AUDIT.md). Trong đánh giá thăm dò 5-fold CV, `Fused Cox` là ứng viên tạm thời theo validation C-index (`0.7595`; test mean C-index `0.8199 ± 0.0994`) so với `Clinical Cox` (`0.8186 ± 0.0740`) và `Fused DeepSurv` (`0.8197 ± 0.0979`), còn các mô hình MRI-only thấp hơn (`MRI Cox`: `0.5401`, `MRI DeepSurv`: `0.6010`); **giá trị dự đoán gia tăng của MRI chưa được chứng minh**.
- **Phạm vi mã nguồn cục bộ trong `deepsurv_mlp/`:** module `deepsurv_mlp/` hiện triển khai DeepSurv/Cox nhận clinical feature vectors, chưa tích hợp trực tiếp pipeline đọc NIfTI và trích xuất `MedicalNet/` thành một script chạy đầu-cuối cục bộ. Xem [`docs/SURVIVAL_ANALYSIS_DESIGN.md`](docs/SURVIVAL_ANALYSIS_DESIGN.md) để biết chi tiết trạng thái và các hạn chế còn mở.

Lệnh dưới đây chỉ chạy **clinical-vector DeepSurv prototype** để làm tham chiếu, không phải mô hình CNN + DeepSurv. Chạy sau khi đã tạo `results/cohort/adni_baseline.csv` tại môi trường dữ liệu được phê duyệt:

```bash
python deepsurv_mlp/run_experiment.py --data adni_baseline --data-dir results/cohort --tier A --patient-col RID --seeds 5
```

Nhánh `ml_classification/` giải quyết bài toán phân loại tại các mốc 12/24/36 tháng; không phải mô hình survival trọng tâm.

## Mở rộng Longitudinal Multimodal & Time-Dependent Survival (nhánh `eval_and_surv`)

Để phục vụ bài toán **Longitudinal MRI + Dynamic Clinical + Attention-based Fusion + Time-dependent Survival (MCI → AD)** với quy mô mở rộng (ADNI3 + ADNI2/ADNIGO):

- **Kiểm chứng tái lập tuyệt đối trên Google Colab GPU (2026-12-22):** Pipeline portable chạy thực tế trên Colab GPU (Python 3.13, `torch 2.14.1+cu130`, `surfa==0.6.3`, tắt TF32 bằng `NVIDIA_TF32_OVERRIDE=0`) đạt khớp **bit-exact `0.0`** trên các ca pilot đại diện so với bản Colab lịch sử 149 ca (`synthstrip_mask_dice = 1.0`, `cropped_mask_dice = 1.0`, `pca_4x4_max_abs_diff = 0.0`, `preprocessed_max_abs = 0.0`, `embedding_max_abs = 0.0`).
- **Bộ MRI NIfTI đã lọc sạch trên `eval_and_surv`:** `1.497` thư mục (`ADNI3_BASELINE_DOWNLOAD_V1`: `150`, `ADNI2`: `870`, `ADNI3_MRI_3D_P1`: `187`, `ADNI3_MRI_3D_P7`: `132`, `ADNI3_MRI_3D_ P8`: `123`, `ADNI3_150`: `35`), gồm trọn bộ **`1.493` ảnh MCI sạch** đã lọc chung với lịch sử chẩn đoán `DXSUM` trên cửa sổ `[first_MCI, first_AD)` (đã loại thuần CN, thuần AD, ảnh trước MCI đầu, ảnh tại/sau AD đầu và 15 ảnh gắn với buổi khám AD) đồng thời giữ nguyên đủ `150` ca baseline cho pipeline của 2 thành viên.
- **Bảng Timeline Đa phương thức Thống nhất ([`scripts/build_longitudinal_multimodal_timeline.py`](scripts/build_longitudinal_multimodal_timeline.py)):**
  - Bộ đã tải (`--cohort downloaded` → `data/manifests/master/unified_mci_multimodal_timeline_downloaded.csv`): **6.511 mốc sự kiện** của **1.284 bệnh nhân MCI** (`CLIN_AND_MRI`: `795`, `CLIN_ONLY`: `5.528`, `MRI_ONLY`: `188`; `144` bệnh nhân ≥ 2 mốc MRI).
  - Bộ mở rộng gồm 308 ảnh ưu tiên (`--cohort after_308` → `data/manifests/master/unified_mci_multimodal_timeline_after_308.csv`): **6.577 mốc sự kiện** của **1.284 bệnh nhân MCI** (`303` ca chuyển AD `DXDDUE = 1`, `0` rò rỉ Dementia): **`CLIN_AND_MRI`: 1.025**, **`CLIN_ONLY`: 5.298**, **`MRI_ONLY`: 254** (`254` bệnh nhân có ≥ 2 mốc MRI longitudinal, `1.789` ảnh MRI sạch).
  - Lọc sạch biên trái `first_MCI` và biên phải chặt `first_AD` **trước** khi ghép; ghép 1-1 gần nhau nhất trong **`±30 ngày`** với timestamp nhân quả **`max(clin_dt, mri_dt)`** (0% look-ahead); **không gộp** 2 ảnh MRI chụp ở 2 ngày khác nhau.
- **Pipeline Huấn luyện & Đánh giá Longitudinal Survival chống Immortal-Time Bias ([`scripts/longitudinal_survival/`](scripts/longitudinal_survival/)):** xem chi tiết thiết kế, kết quả benchmark 5-fold Clinical-only (`cox_baseline`: `0.8105`, `cox_time_varying`: `0.8401`, `longitudinal_gru_attention`: `0.8411` Time-Dep C-index trên `1.233` bệnh nhân đủ điều kiện) và lệnh chạy Multimodal ngay khi có `_exports/` tại [`docs/LONGITUDINAL_SURVIVAL_WORKFLOW.md`](docs/LONGITUDINAL_SURVIVAL_WORKFLOW.md).
- **Chạy tiền xử lý MRI song song xuyên đêm trên Colab GPU (L4 / A100 / G4):** xem [`notebooks/colab_full_cohort_overnight.ipynb`](notebooks/colab_full_cohort_overnight.ipynb) và hướng dẫn cập nhật trong [`docs/COLAB_PORTABLE_PIPELINE.md`](docs/COLAB_PORTABLE_PIPELINE.md).
