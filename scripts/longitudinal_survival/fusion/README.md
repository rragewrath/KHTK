# Masked Modality Fusion và GRU Survival

Bước 2 kết hợp ba nguồn ở cùng một mốc thời gian. [Lớp Fusion](masked_modality_fusion.py) trả về một vector cho mỗi lần khám để đưa vào GRU ở bước 3. Các mô hình đối chứng trong `models.py` giữ nguyên.

## Dữ liệu và mask

[Hàm ghép chuỗi](inputs.py) dùng lại `assemble_padded_sequences` và các bộ tiền xử lý đã fit trên train. Truyền đủ lịch sử của mỗi người theo phân hoạch RID để tính tốc độ thay đổi SynthSeg từ các mốc trước. Các mốc được sắp theo `RID` và `event_order`. Mỗi cặp khóa phải duy nhất.

| Nguồn | Kích thước đầu vào | Điều kiện có dữ liệu |
|---|---|---|
| Clinical | `(B, T, D_clin)` | `mask_clin` của timeline bằng 1 |
| MedicalNet | `(B, T, 512)` hoặc `(B, T, 32)` sau PCA | Có chụp và tra được vector theo mã ảnh tại mốc đó |
| SynthSeg | `(B, T, 15)` | Có chụp và tra được đặc trưng giải phẫu theo mã ảnh tại mốc đó |

Hai nguồn MRI mô tả cùng ảnh theo hai cách. Mỗi nguồn có mask riêng vì có thể thiếu kết quả của một phương pháp. Giá trị SynthSeg được giữ lại từ lần trước không làm bật mask ở mốc hiện tại. Vector toàn số 0 vẫn có thể là quan sát hợp lệ.

## Bước 2 · Cách hoạt động của Masked Attention

Mỗi nhánh dùng một phép chiếu tuyến tính và tanh vào cùng số chiều H, mặc định 48. [Bộ mã hóa](base.py) đặt nguồn thiếu về 0 cả trước và sau phép chiếu. Query được học từ ba vector đã che tại cùng lần khám. Tích vô hướng chia cho căn bậc hai của H cho điểm của từng nguồn. Softmax chỉ phân bổ trọng số giữa những nguồn có mặt.

- `fused` có dạng `(B, T, H)`. `weights` có dạng `(B, T, 3)`, theo thứ tự Clinical, MedicalNet, SynthSeg.
- Khi chỉ có một nguồn, trọng số của nguồn đó bằng 1. Khi có nhiều nguồn, tổng trọng số bằng 1.
- Khi thiếu cả ba nguồn hoặc `valid_mask` bằng 0, vector đầu ra và ba trọng số đều bằng 0. Giữ riêng `batch.timeline.valid_mask` và các nhãn survival khi tích hợp mô hình chuỗi.
- Chỉ diễn giải trọng số như cách mạng phối hợp các biểu diễn đã học. Hai nhánh MRI không phải hai phép đo độc lập.

## Dùng trong Python

```python
from scripts.longitudinal_survival.fusion import (
    MaskedModalityFusion, assemble_fusion_sequences, fit_fusion_synthseg,
)

# Chỉ fit trên train của fold. Mỗi mốc có ảnh SynthSeg được tính một lần.
# Dùng lại cùng bộ chuẩn hóa cho mọi tập của fold.
synthseg_preprocessor = fit_fusion_synthseg(train_events, biomarkers)
batch = assemble_fusion_sequences(
    events_df, clinical_preprocessor,
    medicalnet_lookup=medicalnet_vectors, medicalnet_dim=512,
    synthseg_biomarkers=biomarkers, synthseg_preprocessor=synthseg_preprocessor,
)
inputs = batch.model_inputs()
layer = MaskedModalityFusion(
    clin_dim=inputs["clin"].shape[-1],
    medicalnet_dim=inputs["medicalnet"].shape[-1],
    hidden_dim=48,
)
fused, weights = layer(**inputs, return_weights=True)
```

Để dùng MedicalNet sau PCA, thay bảng vector bằng kết quả `pca.transform_dict(...)` và đặt `medicalnet_dim=pca.output_dim_`. Để bỏ một nguồn MRI trong thí nghiệm, bỏ đối số `medicalnet_lookup` hoặc bỏ đồng thời hai đối số SynthSeg. Dùng cùng lớp đã khởi tạo giữa các batch của một lần huấn luyện.

## Kiểm tra từ thư mục gốc KHTK

```powershell
python -m unittest discover -s tests -p "test_longitudinal_fusion.py"
python -m scripts.longitudinal_survival.fusion --folds 0
```

Lệnh đầu dùng dữ liệu giả. Lệnh sau kiểm tra đầu ra và gradient trên phần train của fold 0 với cả MedicalNet 512D và PCA 32D. Bỏ `--folds 0` để kiểm tra cả 5 fold (0–4). Lệnh chỉ in kích thước và số đếm tổng hợp, không cập nhật trọng số, chấm điểm test hay ghi dữ liệu ra đĩa.

## Bước 3 · GRU Survival

[FusionGRUSurvivalNet](gru_survival.py) nhận một trong hai giá trị cho `fusion`.

| Giá trị | Trọng số trong một lần khám |
|---|---|
| `"mean"` | Mỗi nguồn hiện có nhận trọng số 1/k với k là số nguồn có mặt |
| `"attention"` | Học trọng số cho từng nguồn hiện có bằng scaled dot-product attention |

Cả hai dùng cùng bộ mã hóa, GRU một chiều 48 chiều, [Attention theo thời gian](../models.py) với 4 đầu và dropout 0,3, rồi một lớp tuyến tính trả về log-risk. Trọng số `weights` chỉ mô tả cách kết hợp ba nguồn trong từng lần khám. Attention theo thời gian chỉ sử dụng lịch sử đến mốc đang xét.

GRU bỏ qua mốc thiếu cả ba nguồn. Nếu đó là một khoảng theo dõi thực, mô hình giữ điểm nguy cơ gần nhất để khoảng đó vẫn tham gia tập nguy cơ Cox. Trước quan sát đầu tiên, điểm mặc định là 0. Padding có điểm 0 và bị loại khỏi hàm mất mát. Điểm 0 trên thang log-risk không có nghĩa là xác suất biến cố bằng 0.

### Một lần cập nhật trên train

Dùng `batch` đã ghép cho toàn bộ tập huấn luyện của fold để giữ đúng tập nguy cơ Cox. Cấu hình gọn dùng Clinical 17D, MedicalNet PCA 32D và SynthSeg 15D. Khi dùng validation để dừng sớm, chỉ fit các bộ tiền xử lý và PCA trên phần train sau khi tách validation theo RID.

```python
import torch
from scripts.longitudinal_survival.fusion import FusionGRUSurvivalNet

inputs = batch.model_inputs()
torch.manual_seed(42)
model = FusionGRUSurvivalNet(
    fusion="attention",  # đổi thành "mean" cho mô hình đối chứng
    clin_dim=inputs["clin"].size(-1),
    medicalnet_dim=inputs["medicalnet"].size(-1),
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
torch.manual_seed(42)  # đồng bộ dropout khi so sánh hai lần chạy
model.train()
optimizer.zero_grad(set_to_none=True)
risk = model(**inputs)  # (B, T)
loss = batch.cox_loss(risk)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
optimizer.step()

model.eval()
with torch.no_grad():
    risk, weights = model(**inputs, return_weights=True)
```

Khởi tạo từng mô hình với cùng seed trước khi tạo lớp và đặt lại seed một lần trước vòng huấn luyện. Cách này giữ nguyên khởi tạo các tham số chung và đồng bộ chuỗi dropout. Không đặt lại seed ở mỗi epoch. Khi đánh giá, giữ nguyên thứ tự khoảng theo dõi của `batch.timeline` và chỉ lấy các mốc `valid_mask` cho TD C-index.

### Kiểm tra nhanh

```powershell
python -m unittest discover -s tests -p "test_longitudinal_fusion*.py"
python -m scripts.longitudinal_survival.fusion --gru --folds 0
```

Lệnh thứ hai chạy đúng một lần cập nhật AdamW cho mỗi biến thể trên phần train của fold 0. Lệnh kiểm tra trọng số, log-risk và gradient Cox, sau đó bỏ các mô hình tạm. Bỏ `--folds 0` để kiểm tra cả 5 fold. Lệnh này không chấm tập test hoặc lưu checkpoint. Đánh giá khả năng dự báo bằng huấn luyện đầy đủ thuộc bước 4.

## Bước 4 · So sánh 5 fold

[Xem báo cáo đã kiểm tra](../../../results/longitudinal_survival/fusion_5fold/REPORT.md) hoặc [mã chạy thí nghiệm](run_experiment.py). Lệnh dưới đây tạo thư mục mới cho mỗi lần chạy từ gốc KHTK. Dùng môi trường Python có các gói của dự án.

```powershell
$run = Join-Path $env:LOCALAPPDATA ("KHTK\fusion-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
python -m scripts.longitudinal_survival.fusion.run_experiment --output-dir "$run\results" --checkpoint-dir "$run\checkpoints"
```

Lệnh này dùng CPU, 2 luồng PyTorch. Cần có timeline, hai bảng đặc trưng MedicalNet và SynthSeg và tệp chia fold đa phương thức của nhóm. Chương trình kiểm tra khớp phân hoạch theo RID rồi chạy cả hai mô hình trong từng fold. Tập validation được tách trước khi fit các bộ tiền xử lý. Hàm `fit_model` chỉ nhận train và validation. Tất cả các thư mục đầu ra phải trống để tránh ghi đè kết quả của lần chạy trước.

Thư mục kết quả chứa `fold_metrics.csv`, `summary.json`, `history.csv`, `protocol.json` và `complete_weights.csv`. Hai tệp báo cáo Markdown và biểu đồ trong repo ghi nhận lần chạy đã bàn giao. Tùy chọn `--checkpoint-dir` lưu 10 bộ trọng số PyTorch ở dạng `state_dict`. Giữ chúng ngoài Git. Muốn dùng lại trọng số của một fold, tái tạo đúng dữ liệu và phép chuẩn hóa với `prepare_fold`, khởi tạo `FusionGRUSurvivalNet(fusion=method, **MODEL)`, rồi dùng `load_state_dict(torch.load(path, map_location="cpu", weights_only=True))` trên mô hình trước khi gọi `eval()`.
