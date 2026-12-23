# DeepSurv (MLP + Cox) cho bài toán MCI → Alzheimer (ADNI)

Phần việc: **xây mô hình deep learning**. Code PyTorch thuần (không cần pycox), đã kiểm chứng với scikit-survival / lifelines.

Module hỗ trợ mô hình lâm sàng và mô hình đa phương thức. Nhánh MRI dùng embedding 512 chiều đã trích xuất bằng [MedicalNet](../MedicalNet/) trong [data/processed](../data/processed/DATA_CATALOG.md). Quá trình huấn luyện ở đây không đọc ảnh NIfTI hay cập nhật trọng số MedicalNet. Nhóm lưu kết quả Colab trước đây trong [báo cáo kiểm tra 5 fold](../docs/audits/colab_5fold/).

## Tiến độ nhánh Attention đến bước 12

| Bước | Đã hoàn thành |
|---|---|
| 1–2 | [Đọc fold và chuẩn hóa theo train](fusion/inputs.py), [mã hóa hai nguồn](fusion/encoders.py) từ đặc trưng lâm sàng và embedding MRI do nhóm cung cấp. |
| 3–4 | Early, Gated và Attention Fusion trong [Multimodal DeepSurv](multimodal_deepsurv.py), bao gồm dự báo nguy cơ, xác suất sống còn và lưu nạp mô hình. |
| 5–7 | [So sánh với mô hình đơn nguồn](../scripts/modeling/run_fusion_experiment.py) và [thí nghiệm ablation](../scripts/modeling/run_attention_ablation.py) với Mean, Global Weighted, Additive và Residual Attention. |
| 8 | [Phân tích độ ổn định](../scripts/modeling/run_attention_analysis.py) qua seed, che từng nguồn và cố định trọng số 50/50 khi dự báo. |
| 9 | [So sánh KL và modality dropout](../scripts/modeling/run_regularized_attention.py) riêng lẻ và kết hợp trên ba kiến trúc attention. |
| 10 | [So sánh 4, 8 và 16 chiều mỗi encoder](../scripts/modeling/run_embedding_sensitivity.py) trong Residual Attention. |
| 11 | Chốt [Residual Attention 8 chiều mỗi nhánh](../configs/attention_final.json) và [kiểm tra lại 25 lượt validation](../scripts/modeling/run_final_attention.py). |
| 12 | [Đánh giá trên 5 tập test](../scripts/modeling/run_attention_test.py) cùng ba mô hình đối chứng. |

### Kết quả validation

Thí nghiệm dùng 5 fold, 5 seed, 5 thành phần PCA cho MRI và tối đa 500 epoch. Có 102 người khác nhau trong các tập validation. Lấy trung bình qua seed trong mỗi fold rồi trung bình đều các fold. Bảng trích các cấu hình tiêu biểu từ bước 7 và 9.

| Cấu hình | C-index ↑ | IBS 0–36 tháng ↓ |
|---|---:|---:|
| Early Fusion | 0,7696 | 0,04560 |
| Attention gốc | 0,7567 | 0,04571 |
| Additive + KL | 0,7576 | 0,04544 |
| Residual gốc | 0,7657 | 0,04554 |
| Residual + KL + modality dropout | 0,7687 | 0,04558 |

Với Residual, kết hợp hai kỹ thuật giảm độ lệch chuẩn trọng số MRI của cùng người qua seed từ 9,67 xuống 8,27 điểm phần trăm. Tương quan hạng của trọng số tăng từ 0,116 lên 0,144 và vẫn thấp. C-index cao hơn Residual gốc ở 4/5 fold và cao hơn Early Fusion ở 2/5 fold.

Các kết quả trên dùng để phát triển mô hình. Validation cũng được dùng để dừng sớm, và một người có thể xuất hiện trong nhiều fold. Bước 11 chốt cấu hình cho nhánh Attention. [Bước 12](#bước-12-đánh-giá-trên-tập-test) báo cáo riêng kết quả test nội bộ.

## DeepSurv kết hợp MRI và dữ liệu lâm sàng

Từ thư mục gốc, chạy [multimodal_deepsurv.py](multimodal_deepsurv.py) với môi trường đã cài PyTorch.

```powershell
.\.venv\Scripts\python.exe -m deepsurv_mlp.multimodal_deepsurv --fold 1 --fusion all
```

Chọn `--fusion` với một trong các giá trị `early`, `mean`, `global_weighted`, `gated`, `attention`, `additive`, `residual` để chạy riêng một phương pháp. Mỗi lượt dùng cùng phân hoạch và seed. Hai encoder học cùng lớp fusion và mạng dự báo nguy cơ bằng Cox loss trên toàn bộ tập train. Mô hình khôi phục trọng số tại epoch có Cox loss thấp nhất trên validation và ước lượng hazard nền trên train. Lệnh trên chỉ in kết quả validation, không chấm điểm test hoặc ghi mô hình ra đĩa.

```python
from deepsurv_mlp.fusion.inputs import load_fold
from deepsurv_mlp.multimodal_deepsurv import MultimodalDeepSurv

data = load_fold(1, n_components=5)
model = MultimodalDeepSurv(fusion="attention").fit(data.train, data.validation)
risk = model.predict_risk(data.validation)
survival = model.predict_survival(data.validation, [12, 24, 36])
weights = model.predict_weights(data.validation)
```

`weights` có hai cột theo thứ tự lâm sàng và MRI. Early Fusion trả về `None`. Khi dùng `model.save(path)` và `MultimodalDeepSurv.load(path)`, checkpoint chứa mạng và hazard nền. Cần giữ riêng `data.clinical_pipeline` và `data.mri_pipeline` đã học trên train để biến đổi dữ liệu mới. Các hàm dự báo cũng nhận cặp mảng `(clinical, mri)` đã biến đổi theo cùng thứ tự người tham gia.

## So sánh năm mô hình qua nhiều fold và seed

[run_fusion_experiment.py](../scripts/modeling/run_fusion_experiment.py) chạy hai mô hình DeepSurv đơn nguồn (lâm sàng, MRI) và ba mô hình dùng cả hai nguồn (Early, Gated, Attention). Chạy từ thư mục gốc trên Windows.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_fusion_experiment --seeds 5
```

Lệnh mặc định huấn luyện 125 lượt trên 5 fold với seed 0–4. Mỗi fold giữ nguyên danh sách người tham gia trong manifest. Seed chỉ thay đổi quá trình huấn luyện. Mỗi fold học các phép biến đổi trên train một lần và dùng chung cho tất cả mô hình. Mô hình đơn nguồn nhận trực tiếp 9 biến lâm sàng hoặc 5 thành phần MRI. Ba mô hình fusion có thêm hai encoder học được. Khi so sánh với mô hình đơn nguồn, cần tính đến khác biệt về kiến trúc này.

- Chạy nhanh với `--folds 1 --seeds 1 --max-epochs 5`.
- Chọn số thành phần MRI bằng `--n-components`, kích thước encoder bằng `--embedding-dim`, giới hạn epoch bằng `--max-epochs` và số epoch chờ dừng sớm bằng `--patience`.
- Mặc định `--evaluate validation` dùng validation để chọn epoch và báo cáo kết quả thăm dò. Một người có thể xuất hiện trong validation của nhiều fold. Chỉ dùng `--evaluate test` khi đã chốt quy trình đánh giá. Ở chế độ đó, validation vẫn quyết định epoch dừng.
- Mỗi lần chạy tạo một thư mục mới trong `results/fusion_experiments/`. Đặt tên bằng `--run-name`. Nếu tên đã tồn tại, chương trình dừng để giữ kết quả trước.

Mở `REPORT.md` trong thư mục kết quả để xem C-index, Brier tại tháng 12/24/36, IBS từ tháng 0 đến 36, đồ thị huấn luyện và trọng số theo nguồn. `metrics_summary.csv` lấy trung bình seed trong mỗi fold rồi trung bình các fold. Các tệp chỉ ghi chỉ số tổng hợp, cấu hình và lịch sử huấn luyện. Không xuất RID, dự đoán của từng người hoặc checkpoint.

## Bước 6. Kiểm tra tác dụng của trọng số theo từng người

Chạy [run_attention_ablation.py](../scripts/modeling/run_attention_ablation.py) từ thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_attention_ablation --seeds 5
```

Script dùng cùng quy trình của bước 5 và chỉ đánh giá trên validation. Để kiểm tra nhanh, thêm `--folds 1 --seeds 1 --max-epochs 5` thay cho `--seeds 5`. Mỗi lượt dùng hai encoder riêng cho lâm sàng và MRI, khởi tạo lại theo seed và huấn luyện đồng thời với mạng dự báo. Các biến thể khác nhau về số tham số và cơ chế kết hợp.

| Phương pháp | Cách kết hợp | Số chiều mặc định | Tham số riêng của lớp fusion |
|---|---|---:|---:|
| [Mean Fusion](fusion/mean_fusion.py) | Trung bình hai nhánh | 8 | 0 |
| [Global Weighted](fusion/global_weighted_fusion.py) | Một logit học từ train, khởi tạo 50/50 và dùng chung cho mọi người | 8 | 1 |
| Gated Fusion | Một cổng sigmoid riêng theo đầu vào mỗi người | 8 | 17 |
| Attention Fusion | Trọng số attention trên hai nguồn của từng người | 8 | 136 |
| Early Fusion | Ghép cột sau encoder | 16 | 0 |

Mở `REPORT.md` trong thư mục mới dưới `results/attention_ablation/`. Xem `paired_deltas.csv` để đối chiếu từng cặp cùng fold và seed. Trong `paired_summary.csv`, chênh lệch bằng điểm phương pháp đang xét trừ điểm đối chứng. Δ C-index dương và Δ IBS âm cho thấy cải thiện. Đếm số fold sau khi lấy trung bình các seed. Mỗi người có thể nằm trong validation ở nhiều fold. Trọng số chỉ mô tả cách kết hợp các vector đã học.

## Bước 7. So sánh Additive Attention và Residual Attention

Chạy riêng từng biến thể trên fold 1 hoặc dùng `--extended` để so sánh cả bảy phương pháp trên validation.

```powershell
.\.venv\Scripts\python.exe -m deepsurv_mlp.multimodal_deepsurv --fold 1 --fusion additive
.\.venv\Scripts\python.exe -m deepsurv_mlp.multimodal_deepsurv --fold 1 --fusion residual
.\.venv\Scripts\python.exe -m scripts.modeling.run_attention_ablation --extended --seeds 5 --max-epochs 500
```

Hai biến thể cùng tạo query `q` từ hai vector lâm sàng và MRI của một người. Softmax chuẩn hóa hai điểm thành hai trọng số `w` theo đúng thứ tự đó.

| Biến thể | Cách tính | Đối chứng cùng số chiều | Tham số lớp fusion khi D = 8 |
|---|---|---|---:|
| [Additive Attention](fusion/additive_attention.py) | Tính điểm `vᵀ tanh(zᵢ + q)` cho từng nguồn, rồi cộng hai vector theo trọng số | Attention Fusion, 8 chiều | 144 |
| [Residual Attention](fusion/residual_attention.py) | Dùng điểm tích vô hướng như Attention Fusion. Cộng `(wᵢ − 0.5) zᵢ` vào từng vector gốc, rồi ghép cột | Early Fusion, 16 chiều | 136 |

Với Residual, khi hai trọng số đều bằng 0,5, đầu ra trùng với Early Fusion cho cùng cặp vector. `predict_weights` và `fusion_weights.csv` ghi trọng số softmax trước đường tắt. Hệ số nhân thực tế của mỗi vector là `0.5 + wᵢ`.

Mở `REPORT.md` và `attention_deltas.png` trong thư mục kết quả. Đọc hai cặp cùng số chiều trước. Mỗi cặp dùng cùng fold, seed và dữ liệu đầu vào. Số tham số và thứ tự khởi tạo các lớp có thể khác nhau. Kết quả trên validation chỉ dùng để lựa chọn mô hình. Lệnh không có `--extended` vẫn chạy năm phương pháp ở bước 6.

## Bước 8. Độ ổn định và khả năng giải thích của attention

Chạy [run_attention_analysis.py](../scripts/modeling/run_attention_analysis.py) từ thư mục gốc. Mặc định dùng 5 fold, 5 seed, tối đa 500 epoch và dừng sớm sau 25 epoch không cải thiện. Để chạy thử, dùng lệnh thứ hai.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_attention_analysis
.\.venv\Scripts\python.exe -m scripts.modeling.run_attention_analysis --folds 1 --seeds 2 --max-epochs 5
```

Bước 7 lưu thống kê tổng hợp. Bước 8 huấn luyện lại Attention, Additive và Residual để so sánh cùng người qua các seed. Khi đối chiếu hai bước, dùng cùng dữ liệu, manifest, kích thước PCA, encoder và cấu hình huấn luyện. Chương trình yêu cầu ít nhất hai seed, chỉ đánh giá trên validation và không xuất RID, trọng số từng người, dự báo cá nhân hay checkpoint.

[attention_analysis.py](../scripts/modeling/attention_analysis.py) thực hiện bốn phép kiểm tra.

1. **Phân bố**. Đếm tỷ lệ người trong từng khoảng trọng số rộng 10 điểm phần trăm, riêng cho lâm sàng và MRI.
2. **Độ ổn định**. Tính SD trọng số MRI qua seed cho từng người trong một fold, tỷ lệ đổi nguồn có trọng số cao hơn và tương quan hạng Spearman giữa từng cặp seed. So sánh độ ổn định của trọng số với độ ổn định của điểm dự báo. Hai nguồn có trọng số bù nhau nên chỉ cần xét một nguồn ở bước này.
3. **Độ nhạy**. Lần lượt thay đầu vào lâm sàng hoặc MRI bằng vector 0 sau chuẩn hóa theo train. Mô hình tính lại attention trên đầu vào mới. Một phép thử riêng giữ đủ hai nguồn và ép trọng số về 50/50. Cả ba phép thử giữ nguyên encoder, mạng dự báo và hazard nền. Mức giảm C-index và mức tăng IBS dương nghĩa là dự báo kém đi.
4. **Đối chiếu với thay đổi dự báo**. Đo độ thay đổi tuyệt đối của log-risk khi che từng nguồn. Kiểm tra xem nguồn được gán trọng số cao hơn có gây thay đổi lớn hơn không và so sánh với quy tắc luôn chọn lâm sàng. Loại trường hợp hòa khỏi cả hai tỷ lệ.

[attention_report.py](../scripts/modeling/attention_report.py) tạo `REPORT.md`, ba biểu đồ và các bảng tổng hợp trong thư mục mới dưới `results/attention_analysis/`. Xem `metrics_by_fold.csv`, `interventions_by_fold.csv` và `seed_pairs.csv` để kiểm tra biến động theo fold và seed. Mỗi fold đóng góp như nhau sau khi lấy trung bình qua các seed hoặc cặp seed hợp lệ.

Các phân tích này đo hành vi của mô hình. Vector 0 tương ứng với mức trung bình trên train và có thể không giống đầu vào thật. Kết quả che nguồn không dự đoán hiệu năng khi huấn luyện lại mô hình đơn nguồn. Tránh diễn giải trọng số như phần trăm đóng góp lâm sàng của từng nguồn.

## Bước 9. Regularized Attention

[run_regularized_attention.py](../scripts/modeling/run_regularized_attention.py) so sánh riêng tác động của phạt KL và modality dropout, sau đó kết hợp cả hai. Mỗi kiến trúc Attention, Additive và Residual có bốn cấu hình dùng chung fold và seed. Thí nghiệm mặc định chạy 300 lượt (3 × 4 × 5 fold × 5 seed) với tối đa 500 epoch và patience 25.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_regularized_attention --workers 2
```

Chạy nhanh với `--folds 1 --seeds 2 --max-epochs 5`. Mặc định dùng một tiến trình. `--workers 2` cho phép chạy hai cấu hình cùng lúc trên CPU. Để thử một mô hình riêng trên fold 1, dùng lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m deepsurv_mlp.multimodal_deepsurv --fold 1 --fusion residual --attention-lambda 0.1 --modality-dropout 0.2 --max-epochs 500
```

| Cấu hình | Hệ số KL | Xác suất che một nguồn |
|---|---:|---:|
| Đối chứng bước 8 | 0 | 0 |
| KL | 0,1 | 0 |
| Modality dropout | 0 | 20% |
| Kết hợp | 0,1 | 20% |

[regularization.py](fusion/regularization.py) định nghĩa hai phép biến đổi chỉ dùng trong huấn luyện.

- **Phạt KL** cộng `λ × mean(KL(w || uniform))` vào Cox loss. Phân phối đích chia đều cho hai nguồn. Chỉ lấy trung bình trên các hàng đủ hai nguồn. Nếu cả batch bị che, phần phạt bằng 0. Mọi hàng vẫn tham gia tính Cox loss.
- **Modality dropout** lấy một số ngẫu nhiên cho mỗi người trong mỗi lượt đi qua mạng. Với xác suất tổng 20%, che lâm sàng 10% hoặc che MRI 10%. Cả hai vector được giữ nguyên trong 80% còn lại. Nguồn bị che được thay bằng 0 sau chuẩn hóa theo train, trước encoder. Bộ sinh số riêng cho phép dùng cùng mặt nạ giữa hai cấu hình có dropout khi cùng seed và thứ tự batch.

Hai tham số trong `MultimodalDeepSurv` mặc định bằng 0 để giữ hành vi các bước trước. Dừng sớm dùng Cox loss gốc trên validation đủ hai nguồn. Mô hình ước lượng hazard nền trên train đủ hai nguồn. Các phép che và ép 50/50 của bước 8 được thực hiện riêng khi phân tích độ nhạy.

[regularization_report.py](../scripts/modeling/regularization_report.py) xuất `REPORT.md` và `changes.png` trong thư mục mới dưới `results/regularized_attention/`. Các bảng `paired_by_fold.csv` và `paired_summary.csv` lấy chỉ số của cấu hình đang xét trừ đối chứng cùng kiến trúc. SD trong người và IBS giảm là tốt. Tương quan hạng của trọng số và C-index tăng là tốt. Kiểm tra thêm SD giữa người, vì phạt KL có thể làm mọi trọng số co về 50/50. Kết quả chỉ dùng cho phát triển trên validation.

## Bước 10. Độ nhạy theo số chiều của encoder

[Thí nghiệm bước 10](../scripts/modeling/run_embedding_sensitivity.py) giữ nguyên cấu hình Residual kết hợp KL và modality dropout ở bước 9. Chỉ thay đổi số chiều D của mỗi encoder. Ba kích thước dùng cùng 5 fold và 5 seed, tổng cộng 75 lượt. Với mỗi chỉ số, lấy trung bình qua seed trong mỗi fold rồi trung bình đều 5 fold.

| D mỗi nhánh | Tham số học được | C-index ↑ | IBS 0–36 tháng ↓ | SD trọng số MRI qua seed ↓ | ρ trọng số MRI ↑ | ρ điểm nguy cơ ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 180 | 0,76144 | 0,045512 | 7,94 điểm % | 0,185 | 0,918 |
| **8** | **408** | **0,76870** | **0,045583** | **8,27 điểm %** | **0,144** | **0,930** |
| 16 | 1.056 | 0,77106 | 0,046063 | 8,60 điểm % | 0,362 | 0,951 |

SD đo dao động trọng số của cùng người qua các seed. ρ là tương quan hạng Spearman giữa các cặp seed. Bảng dựa trên 102 người khác nhau trong validation. Để chạy lại toàn bộ so sánh, dùng lệnh sau từ thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_embedding_sensitivity --seeds 5
```

## Bước 11. Chốt cấu hình Attention

**Chọn Residual Attention DeepSurv với D = 8 cho mỗi nhánh.** Nhóm cân nhắc khả năng xếp hạng nguy cơ, sai số xác suất sống còn và số tham số sau khi xem kết quả validation.

- So với D = 4, C-index trung bình tăng 0,00725. IBS tăng 0,000071 so với mức thấp nhất.
- D = 16 có C-index trung bình cao nhất, hơn D = 8 khoảng 0,00237. Khi so cùng fold, D = 8 có C-index cao hơn ở 3/5 fold và IBS thấp hơn ở 4/5 fold. D = 8 cũng dùng ít hơn 648 tham số.
- Tương quan hạng trọng số MRI của D = 8 còn thấp (ρ = 0,144). Cần thận trọng khi diễn giải trọng số của từng người. Những so sánh này chưa chứng minh ưu thế trước Early Fusion hoặc khả năng tổng quát hóa.

[Cấu hình đã chốt](../configs/attention_final.json) dùng 9 đặc trưng lâm sàng sau xử lý và 5 thành phần PCA từ embedding MRI 512 chiều. Hai encoder tạo hai vector 8 chiều. Residual Attention ghép thành vector 16 chiều, đi qua lớp ẩn 8 nút với tanh và dropout 0,1 để dự báo log-risk. Hệ số KL bằng 0,1 và xác suất che một nguồn trong huấn luyện bằng 20%.

Huấn luyện bằng Adam trên toàn bộ tập train trong mỗi bước cập nhật, với learning rate và weight decay đều bằng 0,001. Dừng sau 25 epoch không cải thiện Cox loss trên validation, tối đa 500 epoch. Mỗi lượt khôi phục trọng số tốt nhất của chính lượt đó. Cấu hình giữ cả 5 seed (0–4) và 5 fold (1–5), không chọn seed hay checkpoint theo điểm số.

Chạy lại 25 lượt từ cấu hình đã chốt bằng lệnh sau. Chương trình chỉ chấm validation và in các chỉ số tổng hợp.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_final_attention
```

Nếu có sẵn thư mục bước 10, có thể dùng lệnh dưới đây để kiểm tra cả mã băm của dữ liệu, cấu hình và các chỉ số theo từng cặp fold, seed. Thay đường dẫn bằng thư mục kết quả tương ứng nếu chạy lại bước 10. Lần kiểm tra trên CPU khớp 25/25 lượt trong giới hạn làm tròn CSV.

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_final_attention --verify-step10 results/attention_sensitivity/step10_d4_d8_d16
```

## Bước 12. Đánh giá trên tập test

[Chương trình đánh giá](../scripts/modeling/run_attention_test.py) dùng trực tiếp [cấu hình bước 11](../configs/attention_final.json). Cả bốn mô hình cùng dùng 5 fold, seed 0–4, Adam và quy tắc dừng sớm theo Cox loss trên validation. Mỗi mô hình chỉ học từ train của fold tương ứng, bao gồm chuẩn hóa, PCA và hazard nền. Tập test chỉ dùng để chấm điểm sau khi đã khôi phục trọng số tốt nhất theo validation.

Hai mô hình đơn nguồn nhận 9 đặc trưng lâm sàng hoặc 5 thành phần PCA của MRI. Early Fusion và Residual Attention đều dùng hai encoder 8 chiều. Chỉ Residual Attention dùng phạt KL và modality dropout. So sánh ở đây đánh giá hiệu quả của **toàn bộ cấu hình** đã chọn, bao gồm hai kỹ thuật này.

Mỗi người trong số 149 người tham gia thuộc đúng một tập test. Có 38 biến cố, với 7–8 biến cố mỗi fold. C-index đo khả năng xếp hạng nguy cơ. Brier và IBS dùng trọng số IPCW ước lượng trên train. IBS tích phân trên lưới từng tháng từ 0 đến 36. Mỗi chỉ số lấy trung bình 5 seed trong từng fold, sau đó lấy trung bình đều 5 fold. Độ lệch chuẩn (SD) tính giữa 5 trung bình fold.

### Kết quả test nội bộ

| Mô hình DeepSurv | C-index ↑ (TB ± SD) | Brier 12 tháng ↓ | 24 tháng ↓ | 36 tháng ↓ | IBS 0–36 tháng ↓ |
|---|---:|---:|---:|---:|---:|
| Lâm sàng | **0,8271 ± 0,0657** | 0,01355 | **0,05538** | **0,09174** | **0,040815** |
| MRI | 0,5928 ± 0,1165 | **0,01337** | 0,06926 | 0,13381 | 0,050099 |
| Early Fusion | 0,8058 ± 0,0877 | 0,01350 | 0,05963 | 0,09666 | 0,042397 |
| Residual Attention | 0,8093 ± 0,0940 | 0,01349 | 0,05896 | 0,09734 | 0,041766 |

![C-index và IBS của bốn mô hình qua năm fold](../docs/audits/attention_step12/performance.png)

**Residual Attention cải thiện nhẹ so với Early Fusion.** Khi ghép cùng fold và seed, C-index trung bình tăng 0,00348 (cao hơn ở 4/5 fold) và IBS giảm 0,000631 (thấp hơn ở 3/5 fold). Ở mốc 36 tháng, Early Fusion có Brier thấp hơn.

**Mô hình chỉ dùng dữ liệu lâm sàng dẫn đầu về C-index và IBS trung bình.** So với mô hình này, Residual Attention có C-index thấp hơn 0,01779 và IBS cao hơn 0,000951. Với cách trích xuất đặc trưng hiện tại, kết quả chưa cho thấy lợi ích dự báo bổ sung rõ ràng của MRI.

Đã kiểm tra mã băm của cohort và manifest. Epoch tốt nhất của cả 100 lượt khớp với các lần chạy validation trước đó (75 lượt đối chứng và 25 lượt Residual Attention). Tuy nhiên, 102 người từng thuộc validation ở fold khác khi chọn cấu hình. Các tập train chồng lắp và các seed dùng lại cùng người tham gia. Chênh lệch giữa các mô hình chỉ mang tính mô tả. Cần một cohort độc lập để đánh giá khả năng tổng quát hóa.

[Bảng tổng hợp](../docs/audits/attention_step12/metrics_summary.csv) · [Điểm theo fold](../docs/audits/attention_step12/metrics_by_fold.csv) · [So sánh ghép cặp](../docs/audits/attention_step12/paired_summary.csv)

### Chạy lại bước 12

```powershell
.\.venv\Scripts\python.exe -m scripts.modeling.run_attention_test
```

Thư mục mặc định `results/attention_test/step12/` chứa `REPORT.md`, `performance.png`, cấu hình từng mô hình, lịch sử huấn luyện và các bảng điểm tổng hợp. Chương trình không ghi RID, dự báo từng người hay checkpoint. Dùng `--out` với đường dẫn mới nếu thư mục đã tồn tại. Lệnh chỉ cho thay đổi nơi lưu kết quả.

## Cấu trúc
| File | Vai trò |
|---|---|
| `deepsurv.py` | Loss Cox (xử lý ties kiểu Breslow), MLP, lớp `DeepSurv` (fit / predict_risk / predict_survival / predict_event_prob / **predict_median_time / predict_time_to_prob / predict_rmst** / **save / load**), early stopping, hazard nền Breslow |
| `metrics.py` | C-index, Kaplan-Meier, Brier có IPCW, Integrated Brier, **AUC@H** (`binary_auc_at_horizon`, cùng quy tắc nhãn với `ml_classification`) |
| `synthetic_data.py` | Dữ liệu giả lập giống ADNI (có ties, missing, censoring) + định nghĩa 3 tier đặc trưng `TIERS` |
| `run_experiment.py` | Chia 60/20/20, tiền xử lý (fit trên train), huấn luyện, so với Cox tuyến tính, xuất CSV + 4 biểu đồ vào **thư mục riêng mỗi lần chạy** `results/deepsurv/<tên_lần_chạy>/` (kèm `config.json`) |
| `survival_prediction.py` | Huấn luyện mô hình cuối, lưu/nạp (`load_predictor`), dự đoán 1 bệnh nhân: nhóm nguy cơ, P(chuyển đổi 12/24/36 tháng), thời gian trung vị, RMST, đường sống sót – dùng cho demo Streamlit |

## Chạy
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # lifelines, scikit-survival chỉ để đối chiếu, có thể xóa khỏi file nếu cài lỗi
python run_experiment.py                      # hiện menu chọn bộ dữ liệu (không cần gõ đường dẫn)
python run_experiment.py --data synthetic     # dữ liệu giả lập, ~10 giây
python run_experiment.py --search 20          # random search siêu tham số
python deepsurv_mlp/run_experiment.py --data adni_baseline --data-dir results/cohort --tier A --patient-col RID --run-name dsv_v1
```

### Kết quả mỗi lần chạy
Được tạo ở `<gốc dự án>/results/deepsurv/<tên_lần_chạy>/` sau khi chạy (không ghi đè lần trước; đổi gốc bằng `--out`). Thư mục này hiện chưa có kết quả ADNI:
`metrics_summary.csv` (mean ± sd), `metrics_per_seed.csv`, `config.json` (dữ liệu, đặc trưng, tham số, phiên bản thư viện),
`learning_curves.png`, `km_risk_groups.png`, **`predicted_survival_curves.png`** (đường sống sót dự đoán vs Kaplan-Meier thật theo nhóm nguy cơ), `calibration_24m.png`.

Các chỉ số: `c_index`, `brier_{12,24,36}m` (so với `brier_km_*`), và **`auc_{12,24,36}m`** – AUC của bài toán "chuyển đổi trong H tháng" với *cùng quy tắc nhãn và cùng bệnh nhân test* như `ml_classification` (seed giống nhau → chia giống nhau), nên so sánh trực tiếp được với Logistic/RF/MLP phân loại. AUC@H lấy xác suất `1 - S(H|x)` của mô hình sống sót.

### Dự đoán thời gian & demo
Lệnh `train` tạo artifact ở `results/deepsurv/final_model/`; thư mục chưa tồn tại trước khi chạy.
```bash
python deepsurv_mlp/survival_prediction.py train --data adni_baseline --data-dir results/cohort --tier A --out results/deepsurv/final_model
python deepsurv_mlp/survival_prediction.py predict --model results/deepsurv/final_model --json '{"AGE": 74, "MMSE": 24, "FAQ": 8}'
```
```python
from survival_prediction import load_predictor
pred = load_predictor("results/deepsurv/final_model")
pred.predict({"AGE": 74, "MMSE": 24})        # risk_group, p_convert_12/24/36m, median_time_m, rmst_48m
t, S = pred.survival_curve({"AGE": 74, "MMSE": 24})   # vẽ đường sống sót
```
- `median_time_m` = thời điểm đầu tiên `S(t|x) ≤ 0.5`; **NaN** nếu bệnh nhân nguy cơ thấp chưa tới 50% trong thời gian theo dõi (không ngoại suy) – demo nên hiển thị "chưa đạt 50% trong X tháng".
- `rmst_48m` = số tháng trung bình chưa chuyển sang AD trong 48 tháng đầu (luôn xác định, tối đa 48); `--tau` đổi mốc.
- Cột thiếu khi dự đoán được coi là missing (impute median + cột đánh dấu thiếu như lúc train). Nên nhập đủ đặc trưng để dự đoán đáng tin.
- `preprocess.joblib` là file pickle: chỉ nạp file do nhóm tự tạo. Mô hình cuối khác mô hình đánh giá: đánh giá chính thức vẫn là `run_experiment.py` trên tập test.
- Các số này là **ước lượng của mô hình, không phải thời gian chắc chắn**; thời gian tiến triển thật phụ thuộc lịch khám (dữ liệu ADNI khám mỗi ~6–12 tháng nên `time` có bậc thang).

### Chọn dữ liệu bằng tên (không gõ đường dẫn dài)
1. Bỏ file `.csv` vào một thư mục dữ liệu. Có 3 cách, theo thứ tự ưu tiên:
   - `--data-dir "D:/adni"` trên dòng lệnh;
   - biến môi trường `DEEPSURV_DATA_DIR` (đặt một lần, khỏi gõ lại);
   - tự tìm `data/` cạnh code, rồi `../data` (thư mục **ngoài** dự án), lấy thư mục nào có file `.csv`.
   `data/.gitignore` không tồn tại. `.gitignore` ở repository root hiện không bảo vệ toàn bộ thư mục `data/`, nên không coi CSV đặt trong repo là tự động local-only; xem [`data/README.md`](../data/README.md) trước khi xử lý dữ liệu thật.
   `datasets.json` là file cấu hình tùy chọn đặt cùng thư mục với cohort CSV; file này chưa có sẵn.
2. Chạy `python run_experiment.py` → menu liệt kê các file, nhập số để chọn. Hoặc gõ tên file (không cần `.csv`):
```bash
python run_experiment.py --list                       # xem các bộ dữ liệu
python run_experiment.py --data adni_baseline --tier A
```
3. Nếu tên cột trong file khác mặc định (`time`, `event`), tạo `datasets.json` trong thư mục chứa CSV (ví dụ `results/cohort/datasets.json` khi dùng `--data-dir results/cohort`); file cấu hình này hiện chưa tồn tại và không cần cho schema mặc định:
```json
{"adni_baseline": {"time_col": "TIME_MONTHS", "event_col": "CONVERTED", "patient_col": "RID", "tier": "A"}}
```
Tham số dòng lệnh (`--tier`, `--time-col`...) luôn ghi đè lên `datasets.json`. Cách cũ `--csv đường_dẫn` vẫn dùng được.

CSV thật: 1 dòng / bệnh nhân, chỉ đặc trưng tại baseline; `time` (tháng) > 0; `event` = 1 nếu chuyển sang AD, 0 nếu censored. Sửa tên cột đặc trưng trong `TIERS` (`synthetic_data.py`) cho khớp file thật (tên hiện tại là giả định). Chỉ chạy trên máy mình, không đưa dữ liệu vào chat/AI/git.

### Cohort đầu vào

Dùng exporter hiện hành [`build_cohort.py`](build_cohort.py) và hướng dẫn tại [`README.md`](../README.md); không dùng ví dụ `build_cohort.py --dx ...` từ phiên bản cũ của tài liệu này. Ngày 2026-12-16, exporter đã tạo cohort clinical tổng thể trong `results/cohort/` và validation đạt `PASS`; output chưa được nối thành joined cohort 150 MRI. Trước khi dùng CNN + DeepSurv, cần nối cohort với manifest MRI theo participant mapping đã được audit.

## Đã kiểm chứng gì (trên dữ liệu giả lập)
- Mô hình tuyến tính (`hidden=()`) hội tụ về **đúng hệ số** của `CoxPHSurvivalAnalysis(ties="breslow")` của scikit-survival (khớp 3 chữ số). lifelines mặc định dùng Efron nên hệ số hơi khác – không phải lỗi.
- Kaplan-Meier khớp lifelines (sai khác ~1e-16).
- C-index lệch scikit-survival ~0.002 (khác cách xử lý ties thời gian). Brier lệch ~0.001–0.007 (khác quy ước IPCW ở mốc censoring). Đều chấp nhận được, nên **ghi rõ trong báo cáo** là dùng cài đặt nào.
- Cả hai mô hình đều thắng baseline KM về Brier. Trên dữ liệu giả lập, MLP ≈ Cox tuyến tính (hợp lý vì dữ liệu chủ yếu tuyến tính) – **đừng kỳ vọng MLP thắng lớn trên ADNI thật**; ADNI chỉ vài trăm bệnh nhân.

## Ghi chú học MLP / DeepSurv (tuần này)
**1. MLP là gì.** Chuỗi `Linear → kích hoạt → (Dropout) → Linear → ...`. Mỗi lớp ẩn học tổ hợp phi tuyến của đặc trưng. Không có kích hoạt phi tuyến thì cả mạng chỉ là 1 phép tuyến tính.

**2. DeepSurv = MLP có đúng 1 đầu ra `f(x)` = log-hazard.** Hazard `h(t|x)=h0(t)·exp(f(x))`. Cox cổ điển là `f(x)=βᵀx`; DeepSurv thay bằng MLP để bắt tương tác/phi tuyến. Không có `h0(t)` trong mạng – nó được ước lượng *sau* khi train (Breslow) để ra `S(t|x)=exp(-H0(t)·exp(f(x)))`.

**3. Loss.** Negative partial log-likelihood: với mỗi bệnh nhân có event, so `f(x_i)` với log-sum-exp của `f` trên *tập nguy cơ* (người còn theo dõi tại thời điểm đó). Chỉ cần **thứ tự** thời gian, nên không cần dự đoán số tháng trực tiếp. Dữ liệu ADNI khám 6/12 tháng → nhiều thời gian trùng nhau → dùng Breslow (đã cài).

**4. Chống overfit (quan trọng nhất khi N nhỏ).** Weight decay (1e-4–1e-2), dropout (0.1–0.3), mạng nhỏ (1–2 lớp, 16–64 nút), early stopping theo validation, full-batch (mặc định `batch_size=None`). Mini-batch làm tập nguy cơ chỉ tính trong batch → xấp xỉ, kém ổn khi ít event.

**5. Đầu vào.** Impute theo median + cột chỉ báo thiếu, chuẩn hóa z-score, đều **fit trên train** (không rò rỉ). Giữ số đặc trưng sao cho events/đặc trưng ≳ 10 (in ra là `EPV`). Nếu EPV thấp, dùng tier A hoặc A+B.

**6. Đầu ra dùng cho báo cáo.** `predict_risk` (xếp hạng), `predict_survival(X, times)` (đường sống sót), `predict_event_prob(X, 24)` (xác suất chuyển đổi trong 24 tháng).

**7. Đánh giá.** C-index (xếp hạng), Brier @12/24/36 tháng (hiệu chuẩn + phân biệt, so với baseline KM), KM theo 3 nhóm nguy cơ, calibration. Chỉ đánh giá ở mốc nằm trong thời gian theo dõi.

**8. Hạn chế cần nêu.** Random search trên validation nhỏ dễ overfit validation (lúc test thử, test C còn thấp hơn cấu hình mặc định) → dùng cross-validation hoặc nhiều seed khi chạy thật. Ghi baseline: Cox tuyến tính (+ Random Survival Forest nếu phân công cho người khác).

**Tài liệu đọc:** Katzman et al. 2018, *DeepSurv* (arXiv 1606.00931; chú ý các số liệu trong bản mình đọc là từ văn bản bị lỗi định dạng, hãy tự kiểm tra lại); scikit-survival docs (Cox, Brier, C-index); phần giải thích partial likelihood & Breslow trong tài liệu lifelines.
