# Báo cáo Khoa học Dự án Cuối kỳ (`scientific_report/`)

Cấu trúc báo cáo LaTeX chuẩn **IEEE Conference 2 cột (khổ A4)** kết hợp **ưu tiên tuyệt đối các yêu cầu định dạng của Giảng viên** (TS. Nguyễn Thế Hoàng Anh — Học phần `INT 3421 55: Khoa học thần kinh`, Trường Đại học Công nghệ, ĐHQGHN), kế thừa trực tiếp định dạng đã được chấm đạt chuẩn 0 lỗi từ bài luận giữa kỳ.

## 1. Quy chuẩn định dạng đã áp dụng
- **Trình biên dịch bắt buộc:** `XeLaTeX` + `Biber` (hỗ trợ đầy đủ Unicode tiếng Việt + font `Times New Roman`).
- **Kiểu chữ & giãn dòng:** `Times New Roman`, `\setstretch{1.25}` trên `IEEEtran 10pt` (tương đương Multiple `1.3` trên MS Word), chống ngắt gạch nối vỡ âm tiết tiếng Việt (`\hyphenpenalty=10000`).
- **Bố cục chuẩn IEEE 2 cột (A4):** lề `top=18.3mm, bottom=19.3mm, left=14.5mm, right=14.5mm, columnsep=5.8mm`, đánh số trang giữa chân trang trên mọi trang, bỏ `\scshape` để chữ hoa tiếng Việt có dấu hiển thị chính xác.
- **Tài liệu tham khảo kiểu Harvard (tác giả–năm):** Quản lý tự động qua `BibLaTeX + Biber` từ `bib/references.bib`. Dùng `\citet{key}` cho dạng `Cox (1972)` và `\citep{key1,key2}` cho dạng `(Cox, 1972; Katzman et al., 2018)`.
- **Ngôn ngữ & Hình vẽ:** Toàn văn tiếng Việt; sơ đồ kiến trúc chính (`fig_architecture_overview.tex`) được vẽ bằng TikZ vector 100% tiếng Việt.

## 2. Cấu trúc thư mục
```text
scientific_report/
├── main.tex                              # File gốc duy nhất để biên dịch
├── build.ps1                             # Script biên dịch 1 lệnh trên Windows (PowerShell)
├── .latexmkrc                            # Cấu hình tự động cho latexmk / VS Code / Overleaf
├── config/
│   ├── preamble.tex                      # Định dạng IEEE + yêu cầu giảng viên + BibLaTeX Harvard
│   ├── macros.tex                        # Ký hiệu toán học, kiểu cột bảng L/C/R, bảng màu TikZ
│   └── metadata.tex                      # Tiêu đề, danh sách tác giả (4–6 SV), học phần, GVHD
├── bib/
│   └── references.bib                    # CSDL tài liệu tham khảo Harvard (17 công trình gốc)
├── sections/
│   ├── 00_abstract.tex                   # Tóm tắt & Từ khóa (không chứa công thức/footnote)
│   ├── 01_introduction.tex               # I. GIỚI THIỆU (RQ1–RQ3, đóng góp)
│   ├── 02_theoretical_background.tex     # II. NỀN TẢNG LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN
│   ├── 03_data_and_preprocessing.tex     # III. DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ ĐA PHƯƠNG THỨC
│   ├── 04_methodology.tex                # IV. PHƯƠNG PHÁP KỸ THUẬT VÀ KIẾN TRÚC MÔ HÌNH
│   ├── 05_experiments_and_results.tex    # V. THỰC NGHIỆM VÀ KẾT QUẢ
│   ├── 06_discussion_and_limitations.tex # VI. PHÂN TÍCH, THẢO LUẬN VÀ GIỚI HẠN
│   └── 07_conclusion.tex                 # VII. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
├── tables/
│   ├── tab_cohort_summary.tex            # Bảng I: Thống kê quần thể ADNI MCI (after_308)
│   ├── tab_main_benchmark.tex            # Bảng II: Kết quả 5-fold CV (N=1,233 & N=686)
│   ├── tab_synthseg_vs_medicalnet.tex    # Bảng III: Đối chứng MRI-only & Sàng lọc sớm
│   └── cv_*.csv                          # Dữ liệu CSV gốc lưu trữ đối chiếu audit
├── figures/
│   ├── diagrams/
│   │   └── fig_architecture_overview.tex # Hình 1: Sơ đồ kiến trúc tổng thể (TikZ tiếng Việt)
│   ├── longitudinal_survival/            # Hình thực nghiệm fig1–fig5
│   └── model_comparison/                 # Hình đối chứng baseline cũ
├── appendices/
│   ├── appendix_a_features_and_cohort.tex# Phụ lục A: 15 đặc trưng SynthSeg 2.0 & lâm sàng động
│   └── appendix_b_reproducibility.tex    # Phụ lục B: Siêu tham số & lệnh tái lập
└── source_drafts/                        # Tài liệu bản nháp & provenance đối chiếu lịch sử
```

## 3. Yêu cầu cài đặt để biên dịch (Prerequisites)

Để biên dịch báo cáo ra PDF mà không lỗi phông chữ hay tài liệu tham khảo, máy cần có **trình biên dịch `XeLaTeX`**, **bộ xử lý trích dẫn `Biber`**, và **phông chữ `Times New Roman`**. Bạn có thể chọn 1 trong 3 cách sau:

### Cách 1: Trên Windows (Khuyên dùng — đã kiểm chứng 0 lỗi)
1. **Tải và cài đặt MiKTeX** (https://miktex.org/download) *(hoặc TeX Live tại https://tug.org/texlive/)*.
   - Trong lúc cài MiKTeX (hoặc trong **MiKTeX Console → Settings**), chọn **"Always install missing packages on-the-fly"** để MiKTeX tự tải các gói còn thiếu ở lần biên dịch đầu tiên.
2. **Cài gói `biber`** (nếu MiKTeX chưa cài sẵn): mở **MiKTeX Console → Packages**, tìm `biber` và bấm cài đặt (`+`).
3. **Phông chữ `Times New Roman`:** Đã có sẵn mặc định trên Windows (`C:\Windows\Fonts`), không cần cài thêm.
4. **Kiểm tra nhanh trong PowerShell:**
   ```powershell
   xelatex --version
   biber --version
   ```
   *(Lưu ý: chạy qua `.\build.ps1` **không cần cài Perl**. Chỉ cần cài thêm [Strawberry Perl](https://strawberryperl.com/) nếu bạn muốn biên dịch tự động bằng `latexmk` hoặc extension **LaTeX Workshop** trên VS Code.)*

### Cách 2: Trên macOS / Linux
- **macOS:** Cài MacTeX (có sẵn `xelatex`, `biber` và font `Times New Roman` của macOS):
  ```bash
  brew install --cask mactex
  ```
- **Ubuntu / Debian Linux:**
  ```bash
  sudo apt update
  sudo apt install -y texlive-xetex texlive-bibtex-extra biber \
    texlive-publishers texlive-science texlive-latex-extra ttf-mscorefonts-installer
  ```

### Cách 3: Dùng Overleaf (Không cần cài đặt trên máy)
1. Nén toàn bộ thư mục `scientific_report/` thành file `.zip` và tải lên Overleaf.
2. Vào **Menu → Settings → Compiler** chọn **XeLaTeX** (Overleaf tự chạy `biber` cho `biblatex`).
3. *Lưu ý về phông `Times New Roman` trên Overleaf:* Vì máy chủ Overleaf chạy Linux, nếu báo lỗi không tìm thấy font `Times New Roman`, hãy tải lên 4 file `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf` (lấy từ `C:\Windows\Fonts`) vào thư mục gốc dự án Overleaf, hoặc đổi tạm `\setmainfont{Times New Roman}` trong `config/preamble.tex` thành `\setmainfont{TeX Gyre Termes}` (bản tương đương chuẩn của Times New Roman).

### Danh sách các gói LaTeX sử dụng (để tra cứu khi cài thủ công)
- **Class & phông:** `IEEEtran`, `fontspec`, `geometry`, `setspace`
- **Toán học & bảng/hình:** `amsmath`, `amssymb`, `mathtools`, `graphicx`, `booktabs`, `tabularx`, `multirow`, `array`, `enumitem`, `dblfloatfix`, `balance`, `xcolor`, `pgf`/`tikz`
- **Trích dẫn Harvard & liên kết:** `biblatex` (backend `biber`), `hyperref`

## 4. Cách biên dịch nhanh

### Trên Windows (PowerShell)
```powershell
cd scientific_report
.\build.ps1
```
Script sẽ tự động chạy đủ 4 bước (`xelatex → biber → xelatex → xelatex`) và xuất file hoàn chỉnh tại `scientific_report/main.pdf` (các file tạm nằm gọn trong `scientific_report/build/` đã được gitignore).

### Trên macOS / Linux (hoặc Windows có cài Perl + `latexmk`)
```bash
cd scientific_report
latexmk -xelatex main.tex
```

## 5. Danh mục cần nhóm kiểm tra trước khi nộp bản cuối
- [ ] (Tùy chọn) Bổ sung MSV ngay sau tên 4 thành viên trong `config/metadata.tex` nếu cần.
- [ ] Bổ sung dòng kết quả **Dual-Attention** từ nhánh `son` vào `tables/tab_main_benchmark.tex` (vị trí có đánh dấu `\pendingnote{...}`).
- [ ] (Khuyến nghị của giảng viên) Việt hóa nhãn trục của các biểu đồ `fig1`–`fig5` bằng script Python trong `scripts/longitudinal_survival/` trước khi xuất bản cuối.
- [ ] Kiểm tra số trang mục tiêu (có thể đóng/mở khối `\appendices` trong `main.tex` nếu có giới hạn trang cứng).
