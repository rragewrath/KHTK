# Kế hoạch thử nghiệm dự đoán chuyển MCI sang sa sút trí tuệ do Alzheimer

Kết quả triển khai gồm đối soát timeline, phân tích lâm sàng và MRI ở ba mốc, GRU lâm sàng và kiểm tra khả thi của MRI lặp. [Báo cáo kết quả](KET_QUA_THU_NGHIEM_LONGITUDINAL.md)

## Mục tiêu và quần thể

Ở người đã được ghi nhận suy giảm nhận thức nhẹ (MCI), còn được theo dõi và chưa xuất hiện sa sút trí tuệ ở tháng thứ 12, ước tính xác suất ghi nhận sa sút trí tuệ do Alzheimer (AD) trong 12 tháng tiếp theo. Thời gian tính từ ngày MCI đầu tiên. Câu hỏi chính là lịch sử điểm lâm sàng cải thiện dự báo bao nhiêu so với chỉ dùng dữ liệu ban đầu. Câu hỏi phụ là MRI gần nhất bổ sung bao nhiêu thông tin. Thay đổi MRI qua nhiều lần chụp là phân tích thăm dò.

Timeline hiện có 1.284 người, 6.511 mốc quan sát và 303 người được gắn nhãn chuyển AD trong toàn bộ thời gian theo dõi. Bảng dưới đếm trực tiếp từ CSV hiện tại. Điều kiện sơ bộ là đã có ít nhất một quan sát tại hoặc trước mốc và thời gian biến cố/kiểm duyệt lớn hơn mốc. Cột MRI đếm các ngày quan sát MRI khác nhau đã có tới thời điểm dự báo. Mỗi ô ghi **số người / số biến cố AD quan sát trong 12 tháng tiếp theo**.

| Mốc dự báo | Toàn nhóm đủ điều kiện sơ bộ | Đã có ≥1 ngày MRI | Đã có ≥2 ngày MRI |
|---|---:|---:|---:|
| Tháng 6 | 1.184 / 82 | 607 / 48 | 5 / 1 |
| Tháng 12 (chính) | 1.089 / 69 | 566 / 27 | 8 / 1 |
| Tháng 24 | 786 / 59 | 487 / 40 | 58 / 4 |

Các số trên dùng nhãn và ngày trong timeline trước kiểm tra ngày đo, quy tắc chẩn đoán và chất lượng embedding. Tổng 144 người có nhiều lần MRI ở một thời điểm nào đó trong suốt quá trình theo dõi không đại diện cho số người đã có hai ảnh tại tháng 12. [Timeline nguồn](../data/manifests/master/unified_mci_multimodal_timeline_downloaded.csv) · [Tổng hợp](../data/manifests/master/unified_mci_multimodal_timeline_summary.json)

## Giai đoạn 1 — Khóa dữ liệu và nhãn

1. Đối chiếu ngày MCI đầu, ngày khám cuối và ngày sa sút trí tuệ đầu với DXSUM. Gán nguyên nhân từ đúng bản ghi cùng ngày và theo quy tắc từng pha ADNI, gồm cả ADNI1. Tách AD, sa sút trí tuệ nguyên nhân khác và mất theo dõi. Khi nguyên nhân không xác định, dùng lần xác nhận chưa sa sút trí tuệ gần nhất làm ngày kiểm duyệt trong phân tích chính và báo cáo số trường hợp. Ghi rõ số nhãn thay đổi so với 303 ca ban đầu. [Mã tạo timeline](../scripts/build_longitudinal_multimodal_timeline.py) · [Quy tắc cohort hiện có](../deepsurv_mlp/build_cohort.py)
2. Kiểm tra thời điểm thực đo của từng điểm MMSE, ADAS, FAQ, CDR và ngày MRI. Mã hiện có ghép điểm theo mã lượt khám hoặc ngày gần nhất trong ±30 ngày. Lưu ngày đo gốc và chỉ mở từng đặc trưng sau ngày đo. Khi hai phép đo được dùng chung tại một mốc, lấy ngày muộn hơn. Cột kết cục, thời gian theo dõi cuối cùng và thông tin tương lai chỉ dùng để tạo nhãn.
3. Tái dựng khoảng theo dõi theo ngày. CSV hiện có 853 dòng với `t_stop = t_start` và 41 dòng với `t_stop < t_start`. Đối chiếu nguồn, gộp các quan sát hợp lệ cùng ngày, loại phép đo sau ngày kết thúc và tái tạo khoảng; ghi số người, biến cố và dòng bị ảnh hưởng. Điều kiện nghiệm thu là mọi khoảng dùng trong mô hình có độ dài dương, không chồng lấn và mỗi người có tối đa một biến cố đầu tiên.
4. Ghép mã ảnh chính của từng ngày MRI với embedding 512 chiều trên Drive. Kiểm tra trạng thái thành công, vector hữu hạn, đúng kích thước và không trùng ca. Lưu phiên bản manifest và thống kê ảnh thiếu theo đợt thu nhận. Báo cáo 1.416/1.497 của batch đếm ca xử lý ảnh; cỡ mẫu mô hình phải đếm lại theo người và mốc sau phép ghép. [Thư mục dữ liệu trên Drive](https://drive.google.com/drive/u/0/folders/1WHODE9ptCzWrSql7zl4rCl0DjGw7in6v)

## Giai đoạn 2 — Các phép so sánh

| Mã | Mô hình và đầu vào có trước mốc | Phép so sánh |
|---|---|---|
| E0 | Cox theo từng nguyên nhân tại mốc dự báo, dùng tuổi, giới, học vấn và điểm lâm sàng ban đầu. | Đối chứng tại cùng mốc và cùng thời hạn dự báo. |
| E1 | Cùng kiến trúc, thêm điểm gần nhất, thay đổi so với lần trước, khoảng cách thời gian và chỉ báo thiếu cho MMSE, ADAS13, FAQ, CDR-SB. Chỉ tính tốc độ thay đổi khi có hai ngày đo khác nhau. Dùng regularization để hạn chế số tham số hiệu dụng. | **E1 so với E0** trên cùng người. Chạy thêm phiên bản chỉ dùng điểm gần nhất để tách tác dụng của xu hướng khỏi tác dụng của việc cập nhật điểm. |
| E2 | E1 cộng embedding MRI gần nhất từ MedicalNet đóng băng, giảm chiều bằng PCA học trên người thuộc tập huấn luyện, thêm thời gian từ ngày chụp. | **E2 so với E1** trong cùng nhóm đã có MRI đạt chất lượng. Huấn luyện lại cả hai trên cùng tập con, dùng cùng fold. |
| E3 | Tại ngày có MRI hợp lệ lần hai, dùng E2 và thêm chênh lệch đặc trưng giữa hai ảnh theo thời gian. Mỗi người đóng góp một mốc dự báo ở phân tích này. | **E3 so với E2** trên cùng người và cùng ngày chụp lần hai. Đếm lại số biến cố sau mốc. Nếu quá ít để đánh giá ngoài mẫu, chỉ mô tả khoảng cách giữa các lần chụp, phân bố thay đổi và độ phủ. |
| E4 | Nhánh học sâu thăm dò. GRU nhỏ đọc chuỗi điểm lâm sàng kèm mặt nạ thiếu và khoảng cách thời gian. Nếu đủ biến cố và ảnh lặp, bổ sung nhánh chuỗi embedding MRI và thử attention để kết hợp hai nguồn. Dùng đầu ra nguy cơ rời rạc cho AD và nguyên nhân cạnh tranh. | So GRU lâm sàng với E1, rồi so attention với ghép vector đơn giản trên cùng đầu vào. Chỉ triển khai từng bước khi có thể đánh giá ngoài mẫu với đủ biến cố ở các fold. |

Các mô hình landmark cập nhật dự báo bằng lịch sử đã quan sát đến mốc. Phân tích chính dùng mốc 12 tháng. Lặp ở tháng 6 và 24 là phân tích phụ. Với Cox theo nguyên nhân, kết hợp nguy cơ AD và nguy cơ sa sút trí tuệ nguyên nhân khác để tính xác suất tích lũy AD trong cửa sổ dự báo. [Phương pháp landmark với biến cố cạnh tranh](https://onlinelibrary.wiley.com/doi/full/10.1002/sim.5665)

## Giai đoạn 3 — Đánh giá và quyết định

- Chia tập theo người (RID) trước khi tạo mẫu huấn luyện. Giữ mọi lần khám và mọi ảnh của một người trong một fold. Dùng 5 fold nếu phân bố biến cố cho phép, cân bằng biến cố và độ phủ MRI. Nếu nhóm quá nhỏ, giảm số fold trước khi huấn luyện hoặc giữ phân tích ở mức mô tả. Chọn số thành phần PCA, mức regularization và siêu tham số trong tập huấn luyện. Khớp imputation và chuẩn hóa riêng ở từng fold.
- Chỉ số chính là Brier score ở thời hạn 12 tháng, có trọng số cho kiểm duyệt và xử lý biến cố cạnh tranh. Báo cáo chênh lệch Brier ngoài mẫu trên cùng người (mô hình mới trừ đối chứng, giá trị âm là cải thiện). Thêm AUC phụ thuộc thời gian và đồ thị hiệu chuẩn giữa xác suất dự đoán với tỷ lệ mắc tích lũy quan sát được. Ước lượng khoảng tin cậy 95% cho chênh lệch bằng bootstrap ghép cặp theo RID trên dự báo ngoài fold, ghi rõ đây là độ bất định có điều kiện trên các mô hình đã fit. [Hướng dẫn đánh giá mô hình có biến cố cạnh tranh](https://www.bmj.com/content/377/bmj-2021-069249)
- Báo cáo ở mỗi mốc và nhóm MRI số người, số AD trong cửa sổ, số biến cố cạnh tranh, số bị kiểm duyệt trước hết cửa sổ, tỷ lệ thiếu từng đặc trưng và số người thực có hai lần đo. Công bố hiệu năng E0 và E1 trên cùng tập người có dữ liệu lâm sàng. Nêu rõ phạm vi áp dụng cho nhóm có MRI khi diễn giải E2. Nếu khoảng tin cậy của chênh lệch Brier bao gồm 0, kết luận bằng chứng về cải thiện còn chưa rõ.
- Kiểm tra độ nhạy bằng cách bỏ CDR-SB, sau đó bỏ riêng các biến phản ánh tần suất thăm khám/chụp. Đối chiếu mức cải thiện để xem kết quả phụ thuộc bao nhiêu vào những biến này.

## Thứ tự bàn giao

1. Bảng kiểm tra cohort sau đối soát, danh sách đặc trưng kèm ngày khả dụng, bảng độ phủ MRI và số biến cố theo mốc, manifest chia fold.
2. Bảng kết quả E0–E1 và dự báo ngoài fold tại tháng 12. Có thể chạy phần lâm sàng ngay sau khi khóa nhãn và ngày đo.
3. Bảng E1–E2 trên cùng nhóm có MRI, đường hiệu chuẩn và chênh lệch Brier kèm khoảng tin cậy.
4. Bảng khả thi của E3 theo số người và biến cố sau MRI lần hai. Ghi quyết định có triển khai E3/E4 và căn cứ. Các kết quả baseline 149 người trong repo được giữ làm bối cảnh lịch sử vì quần thể và mốc dự báo khác.
