# Dự báo Alzheimer ở mốc 12 tháng

## Kết quả

Trong 1.090 người còn được theo dõi và chưa có sa sút trí tuệ sau 365,25 ngày kể từ lần đầu ghi nhận MCI, 1.088 người đã có ít nhất một điểm lâm sàng hợp lệ. Trong 365,25 ngày tiếp theo có 121 ca AD, 2 ca sa sút trí tuệ nguyên nhân khác, 181 ca bị kiểm duyệt và 784 người được quan sát quá thời hạn dự báo. Tỷ lệ mắc AD tích lũy tại thời hạn này theo Aalen–Johansen là 12,37%.

| Đầu vào mô hình | Brier có trọng số kiểm duyệt ↓ | AUC phụ thuộc thời gian ↑ |
|---|---:|---:|
| Tuổi, giới, học vấn và điểm ban đầu | 0,08914 | 0,8242 |
| Thêm điểm gần nhất và thời gian từ lần đo | 0,07872 | 0,8739 |
| Thêm tốc độ thay đổi từ hai lần đo gần nhất | 0,07806 | 0,8790 |

Cập nhật điểm lâm sàng cải thiện Brier thêm −0,01042 (KTC 95% từ −0,01604 đến −0,00520). Phần cải thiện khi thêm tốc độ thay đổi là −0,00066 (KTC 95% từ −0,00331 đến 0,00150). Ước lượng này còn bất định. Khi bỏ CDR-SB, thêm xu hướng cho chênh lệch 0,00046 (KTC 95% từ −0,00215 đến 0,00279). Khi bỏ các biến thời gian từ lần đo ở cả hai mô hình, chênh lệch là −0,00054 (KTC 95% từ −0,00288 đến 0,00107).

## Đối soát timeline

- Tái dựng từ bản ghi DXSUM cùng ngày và ngày `VISDATE` của từng điểm lâm sàng. Điểm ban đầu là phép đo hợp lệ gần nhất trong 90 ngày đến ngày MCI đầu tiên. Đặc trưng lâm sàng theo dõi xuất hiện tại ngày đo của chính nó. Các phép đo trùng ngày được gộp theo nguồn và trường dữ liệu. MRI giữ ngày chụp riêng và được lọc tại điểm dừng theo dõi. Một số ảnh sàng lọc trước MCI trong danh sách MRI đã lọc có thể dùng từ ngày MCI, với ngày ảnh gốc lưu riêng.
- So với bản lịch sử, số nhãn AD toàn bộ theo dõi tăng từ 303 lên 414. Đã đối chiếu đủ 111 nhãn thay đổi với bản ghi đúng ngày biến cố của ADNI1 có `DXAD = 1` và `DXAPP ∈ {1,2}`. Không có ca AD trước đây được gán lại thành không biến cố. Trong 1.285 người thuộc quần thể ứng viên theo manifest và DXSUM, 51 người thiếu thời gian theo dõi dương và một người có bằng chứng sa sút trí tuệ trước hoặc tại mốc MCI.
- Timeline đã kiểm tra có 1.233 người và 7.544 khoảng. Bản lịch sử có 853 khoảng bằng 0 và 41 khoảng âm. Bản dựng mới có 0 khoảng không dương, 0 ngày quan sát trùng theo người, 0 khoảng gián đoạn hoặc chồng lấn và 0 sai lệch tại ngày kết thúc.

## Thiết kế đánh giá

Dùng 5 fold theo RID. Trong mỗi fold, chọn cường độ ridge bằng 3 fold nội bộ. Mô hình Cox ước lượng hazard AD theo đặc trưng, xử lý biến cố trùng ngày theo Breslow. Hai biến cố cạnh tranh trong cửa sổ dự báo chỉ đủ để ước lượng hazard chung theo thời gian trong tập huấn luyện. Kết hợp hai hazard cho xác suất tích lũy AD. Điền trung vị, chỉ báo thiếu, chuẩn hóa và trọng số nghịch xác suất kiểm duyệt (IPCW) được tính trong tập huấn luyện tương ứng. Brier và AUC được tính từ dự báo ngoài fold ghép lại. KTC của chênh lệch Brier dùng 2.000 mẫu bootstrap ghép cặp theo người trên dự báo đã fit, nên phản ánh độ bất định có điều kiện trên các mô hình đã huấn luyện. Đường hiệu chuẩn dùng 5 nhóm dự báo theo từng mô hình với tỷ lệ mắc quan sát theo Aalen–Johansen. [Đánh giá dự báo có biến cố cạnh tranh](https://www.bmj.com/content/377/bmj-2021-069249)

## Tái chạy và đọc đầu ra

```bash
python -m scripts.audit_longitudinal_timeline
python -m scripts.run_clinical_landmark
```

Các lệnh dùng snapshot `29Nov2026` trên máy và ghi vào `results/longitudinal_12m/`. Thư mục này nằm trong Git ignore.

| Tệp | Nội dung |
|---|---|
| `timeline_audit.json` | Số liệu đối soát nguồn, thay đổi nhãn và kiểm tra khoảng theo dõi. |
| `audited_subjects.csv`, `audited_timeline.csv` | Cohort theo người và timeline theo ngày. `status` và `event_interval` dùng mã 0 cho không có biến cố, 1 cho AD và 2 cho nguyên nhân cạnh tranh. |
| `clinical_cohort_summary.json` | Số người, biến cố, độ thiếu đặc trưng và tham số theo fold. |
| `clinical_metrics.csv`, `clinical_paired_brier.csv` | Chỉ số tổng hợp và chênh lệch ghép cặp. |
| `clinical_calibration.png`, `clinical_calibration.csv` | Đồ thị hiệu chuẩn và dữ liệu đã tổng hợp theo nhóm. |
| `clinical_oof_predictions.csv` | Dự báo ngoài fold theo RID, tình trạng theo dõi và trọng số IPCW. |
