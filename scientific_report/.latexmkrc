# Cấu hình latexmk cho XeLaTeX + Biber (dùng cho CLI, VS Code LaTeX Workshop và Overleaf)
$pdf_mode = 5;
$xelatex = 'xelatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
$biber = 'biber %O %B';
$bibtex_use = 2;
$out_dir = 'build';
