# Kết quả dự báo chuyển MCI sang Alzheimer

Thí nghiệm chính dự báo nguy cơ chuyển sang sa sút trí tuệ do Alzheimer (AD) trong 12 tháng tới, tính từ tháng thứ 12 sau lần đầu ghi nhận MCI. Cập nhật điểm lâm sàng cải thiện Brier score ở cả ba mốc. Ở mốc chính, đặc trưng MRI gần nhất cho mức cải thiện nhỏ và còn bất định. Nhóm có hai lần chụp đã xác minh ghi nhận một biến cố AD trong 12 tháng sau ảnh thứ hai. [Thiết kế](KE_HOACH_THU_NGHIEM_LONGITUDINAL.md) · [Đối soát timeline và kết quả lâm sàng chính](KET_QUA_LAM_SANG_MOC_12_THANG.md)

## Lâm sàng qua nhiều lần khám

Brier càng thấp thì xác suất dự báo càng chính xác theo chỉ số này. Mỗi cặp mô hình dùng chung người tham gia và fold. Các khoảng tin cậy bên dưới là bootstrap ghép cặp theo người trên dự báo ngoài fold đã fit.

| Mốc | Người | AD / biến cố cạnh tranh / kiểm duyệt sớm | Brier ban đầu | Brier cập nhật điểm | Brier thêm xu hướng | Δ Brier cập nhật điểm so với ban đầu (KTC 95%) |
|---|---:|---:|---:|---:|---:|---|
| 6 tháng | 1.181 | 137 / 3 / 186 | 0,09655 | 0,08991 | 0,09119 | −0,00664 [−0,01101, −0,00262] |
| **12 tháng** | **1.088** | **121 / 2 / 181** | **0,08914** | **0,07872** | **0,07806** | **−0,01042 [−0,01604, −0,00520]** |
| 24 tháng | 785 | 76 / 4 / 117 | 0,08800 | 0,08011 | 0,07797 | −0,00789 [−0,01508, −0,00082] |

Khoảng tin cậy của chênh lệch Brier khi thêm xu hướng so với chỉ cập nhật điểm bao gồm 0 ở cả ba mốc. Cột xu hướng dùng độ dốc của hai phép đo gần nhất. Số người có hai ngày đo hợp lệ cho MMSE, ADAS13, FAQ và CDR-SB lần lượt là 244/259/259/244 ở tháng 6, 731/738/737/728 ở tháng 12 và 731/731/732/736 ở tháng 24. Bảng độ thiếu từng biến nằm trong các tệp `clinical_cohort_summary.json`.

## Thêm MRI gần nhất trên cùng nhóm người

Đối chiếu 918 ảnh chính trong timeline với hai thư mục batch trên Drive. Có 904 ảnh mang trạng thái `COMPLETE` với bước MedicalNet `PASS`, khớp mã băm và checkpoint, mỗi ảnh có đúng một vector hữu hạn 512 chiều. Có 14 ảnh chưa thấy thư mục ca trong hai batch, gồm 2 ảnh ADNI2, 6 ảnh P1, 3 ảnh P7 và 3 ảnh P8. Trong mỗi tập huấn luyện nội bộ, chọn 4, 8 hoặc 16 thành phần PCA cùng hệ số ridge. Mỗi mô hình được fit lại trên đúng tập con có MRI của mốc tương ứng. [Thư mục Drive](https://drive.google.com/drive/u/0/folders/1WHODE9ptCzWrSql7zl4rCl0DjGw7in6v)

| Mốc | Người có MRI | AD / biến cố cạnh tranh / kiểm duyệt sớm | Brier lâm sàng | Brier thêm MRI | Δ Brier (KTC 95%) | AUC lâm sàng → thêm MRI |
|---|---:|---:|---:|---:|---|---|
| 6 tháng | 605 | 48 / 2 / 64 | 0,06501 | 0,06286 | −0,00215 [−0,00565, 0,00102] | 0,878 → 0,876 |
| **12 tháng** | **564** | **27 / 1 / 51** | **0,04435** | **0,04375** | **−0,00060 [−0,00199, 0,00071]** | **0,841 → 0,813** |
| 24 tháng | 485 | 40 / 0 / 49 | 0,06654 | 0,06301 | −0,00352 [−0,00707, −0,00008] | 0,881 → 0,895 |

Ở tháng 24, chênh lệch Brier chỉ vừa dưới 0 trong so sánh thăm dò với mô hình lâm sàng. Khi cả hai mô hình đã có thông tin thời gian từ lần chụp, chênh lệch do embedding là −0,00336 [−0,00695, 0,00013]. Khi bỏ thời gian từ lần chụp khỏi cả hai mô hình, chênh lệch là −0,00291 [−0,00647, 0,00052]. Kết quả tháng 24 còn bất định khi xét riêng thông tin từ embedding. Các mốc 6 và 24 là phân tích phụ, không hiệu chỉnh cho nhiều phép so sánh.

## Hai lần chụp và mô hình chuỗi

- Trong nhóm có ít nhất hai ngày MRI với embedding đã xác minh, có 3 người ở mốc 6, 7 ở mốc 12 và 55 ở mốc 24. Tính từ ngày chụp MRI thứ hai của mỗi người, có 127 người, 1 biến cố AD, 0 biến cố cạnh tranh và 20 trường hợp kiểm duyệt trong 12 tháng. Khoảng cách trung vị giữa hai ảnh là 466 ngày (IQR 389–1.174,5). Khoảng cách Euclid trung vị giữa hai vector là 0,1570 và cosine trung vị là 0,999965. Một biến cố AD không thể phân bổ để vừa huấn luyện vừa đánh giá ngoài mẫu. Phần MRI lặp dừng ở thống kê mô tả và các phép so sánh mô hình chuỗi MRI hoặc attention chưa khả thi trong nhóm này.
- GRU lâm sàng thăm dò đọc chuỗi điểm, mặt nạ thiếu và khoảng cách giữa lần đo. Mô hình dùng 8 nút ẩn và 40 epoch cố định, với đầu ra xác suất biến cố theo 12 khoảng thời gian. Trên đúng 1.088 người và 5 fold đã dùng cho Cox tháng 12, GRU đạt Brier 0,09686 và AUC 0,8434. Cox có xu hướng đạt Brier 0,07806 và AUC 0,8790. Δ Brier của GRU so với Cox là +0,01881 [0,00977, 0,02850]. Kết quả áp dụng cho cấu hình GRU đã chạy.

## Đầu ra và tái chạy

Các đầu ra nằm trong `results/longitudinal_12m/`. `mri_embedding_manifest.csv` lưu mã ảnh, ngày ảnh, nguồn, trạng thái và mã băm. `mri_coverage_audit.json` lưu số liệu độ phủ, biến cố và thống kê hai lần chụp. Các thư mục phân tích chứa dự báo ngoài fold, bảng hiệu năng, chênh lệch Brier và đồ thị hiệu chuẩn.

```bash
python -m scripts.audit_longitudinal_timeline
python -m scripts.run_clinical_landmark --landmark-months 6
python -m scripts.run_clinical_landmark --landmark-months 12
python -m scripts.run_clinical_landmark --landmark-months 24
python -m scripts.run_mri_landmark
python -m scripts.run_clinical_gru
```

Lệnh MRI sử dụng các vector và bản kiểm tra tải đã lưu trong `drive_embeddings/`. Các tệp theo người và vector MRI nằm trong thư mục kết quả được Git bỏ qua.
