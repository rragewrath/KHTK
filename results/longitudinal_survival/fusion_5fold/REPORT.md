# So sánh Masked Mean và Masked Attention trên GRU Survival

**Masked Attention đạt TD C-index trung bình 0,85054, cao hơn Masked Mean 0,00164 trên 5 fold.** Attention có điểm cao hơn ở 4 fold. Khoảng tin cậy 95% của chênh lệch từ −0,00341 đến +0,00689 bao gồm 0. Với dữ liệu và cấu hình này, bằng chứng về lợi ích của việc học trọng số theo từng lần khám còn hạn chế.

![TD C-index của hai mô hình trên từng fold và khoảng tin cậy của chênh lệch trung bình](comparison.png)

## Kết quả trên các fold kiểm tra

Các ô điểm là trung bình không trọng số ± độ lệch chuẩn của 5 fold (ddof = 0). Chênh lệch được tính bằng điểm Attention trừ điểm Mean trước khi làm tròn.

| Chỉ số | Masked Mean | Masked Attention | Chênh lệch | Fold Attention cao hơn |
|---|---:|---:|---:|---:|
| **TD C-index** | 0,84890 ± 0,02785 | 0,85054 ± 0,02804 | +0,00164 | 4/5 |
| AUC 0 → 24 tháng | 0,79712 ± 0,04368 | 0,80410 ± 0,04396 | +0,00698 | 3/5 |
| AUC 12 → 36 tháng | 0,86679 ± 0,02326 | 0,87030 ± 0,01941 | +0,00351 | 4/5 |
| C-index tại tháng 0 | 0,75279 ± 0,01734 | 0,75930 ± 0,01411 | +0,00651 | 4/5 |
| C-index tại tháng 12 | 0,82266 ± 0,01262 | 0,82536 ± 0,01502 | +0,00270 | 4/5 |

Tại mốc 0 và 12 tháng, mỗi mô hình dự báo từ lần khám gần nhất đến mốc đó cho những người còn được theo dõi và chưa có biến cố. AUC xét 24 tháng tiếp theo. Theo [hàm đánh giá của KHTK](../../../scripts/longitudinal_survival/metrics.py), các trường hợp kết thúc theo dõi mà chưa có biến cố trong cửa sổ dự báo không được tính là âm tính. AUC và C-index tại hai mốc là chỉ số phụ.

| Fold | Train / validation / test | Biến cố test | Epoch chọn Mean / Attention | TD Mean | TD Attention | Chênh lệch |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 788 / 198 / 247 | 60 | 55 / 69 | 0,82836 | 0,83123 | +0,00287 |
| 1 | 788 / 198 / 247 | 61 | 50 / 45 | 0,89409 | 0,89605 | +0,00196 |
| 2 | 788 / 198 / 247 | 61 | 36 / 37 | 0,86901 | 0,87043 | +0,00141 |
| 3 | 789 / 198 / 246 | 61 | 35 / 17 | 0,82436 | 0,82360 | −0,00076 |
| 4 | 789 / 198 / 246 | 60 | 41 / 25 | 0,82870 | 0,83140 | +0,00270 |

## Ảnh hưởng của tình trạng thiếu nguồn

Trong 6.521 mốc quan sát ngoài fold, có 5.282 mốc chỉ có Clinical, 249 mốc có hai nguồn và 990 mốc đủ ba nguồn. Khi chỉ có một nguồn, hai quy tắc gộp đều gán trọng số 1 cho nguồn đó. Dự báo vẫn có thể khác vì tham số sau huấn luyện và lịch sử trước mốc đó có thể khác nhau.

Ở 990 mốc đủ ba nguồn, trọng số Attention trung bình theo lần khám là 38,71% cho Clinical, 29,09% cho MedicalNet và 32,20% cho SynthSeg. Mean chia đều một phần ba. Các giá trị này mô tả cách phối hợp các biểu diễn đã học. Không thể suy ra đóng góp nhân quả hoặc lợi ích riêng của từng nguồn MRI từ trọng số. Hai nhánh MRI cùng mô tả một lần chụp.

## Thiết kế thí nghiệm

- 1.233 người có thời gian theo dõi dương và 303 biến cố. Từng người xuất hiện đúng một lần ở tập test. Phân hoạch ngoài trùng với `patient_5fold_split_multimodal.csv` của KHTK.
- Trong mỗi fold, tách 20% số người ngoài test làm validation theo trạng thái biến cố. Chỉ dùng tập train còn lại để ước lượng giá trị thiếu, chuẩn hóa và PCA. Cả hai mô hình dùng cùng dữ liệu và cùng mặt nạ quan sát.
- Clinical 17 chiều, MedicalNet 32 chiều sau PCA và SynthSeg 15 chiều. GRU một chiều 48 nút ẩn, Attention theo thời gian 4 đầu, dropout 0,3. Chỉ thay quy tắc gộp nguồn tại từng mốc. Seed của chia fold ngoài là 42. Mỗi cặp mô hình dùng seed 42 + số fold để đồng bộ khởi tạo phần chung và dropout.
- Huấn luyện toàn bộ tập train trong mỗi bước với Cox dạng khoảng thời gian, AdamW, tốc độ học 0,001, weight decay 0,003 và giới hạn chuẩn gradient 2. Dừng sau 15 epoch không cải thiện TD C-index validation quá 0,0001 hoặc đạt 80 epoch. Cả hai bộ trọng số được chọn trước khi tính điểm test của fold.
- Khoảng tin cậy dùng 2.000 lần bootstrap ghép cặp theo người trong từng fold. Mỗi lần lấy mẫu giữ toàn bộ lịch sử và cả hai dự báo của cùng người, tính lại chênh lệch trong mỗi fold rồi lấy trung bình đều. Báo cáo phân vị 2,5% và 97,5%. Khoảng này cố định các mô hình đã huấn luyện, chưa phản ánh dao động khi đổi seed, chia lại fold hoặc huấn luyện lại.
- Tổng cộng 556 epoch trong 10 lượt huấn luyện trên CPU. Đã nạp lại 10 bộ trọng số và tái lập đủ 50 điểm test cùng 10 điểm validation đã chọn. Đây là đánh giá chéo trên cùng bộ dữ liệu KHTK. Cần thận trọng khi ngoại suy sang quần thể khác.

## Tệp đối chiếu

[Chỉ số từng fold](fold_metrics.csv) · [Tổng hợp](summary.json) · [Lịch sử train và validation](history.csv) · [Trọng số trung bình khi đủ ba nguồn](complete_weights.csv) · [Cấu hình và mã kiểm tra dữ liệu](protocol.json) · [Hướng dẫn chạy](../../../scripts/longitudinal_survival/fusion/README.md)
