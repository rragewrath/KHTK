<#
.SYNOPSIS
    Biên dịch báo cáo khoa học LaTeX (XeLaTeX + Biber) chuẩn IEEE tiếng Việt.
.USAGE
    cd scientific_report
    .\build.ps1
#>

$ErrorActionPreference = "Stop"
$ReportDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ReportDir

try {
    $BuildDir = Join-Path $ReportDir "build"
    if (-not (Test-Path $BuildDir)) {
        New-Item -ItemType Directory -Path $BuildDir | Out-Null
    }

    Write-Host "[1/4] XeLaTeX pass 1..." -ForegroundColor Cyan
    xelatex -interaction=nonstopmode -file-line-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 1 failed." }

    Write-Host "[2/4] Biber (Harvard bibliography)..." -ForegroundColor Cyan
    biber --output-directory=build main
    if ($LASTEXITCODE -ne 0) { throw "Biber failed." }

    Write-Host "[3/4] XeLaTeX pass 2..." -ForegroundColor Cyan
    xelatex -interaction=nonstopmode -file-line-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 2 failed." }

    Write-Host "[4/4] XeLaTeX pass 3 (resolve cross-references)..." -ForegroundColor Cyan
    xelatex -interaction=nonstopmode -file-line-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass 3 failed." }

    Copy-Item -Force (Join-Path $BuildDir "main.pdf") (Join-Path $ReportDir "main.pdf")
    Write-Host "Hoan tat! File PDF da duoc xuat tai: $ReportDir\main.pdf" -ForegroundColor Green
}
finally {
    Pop-Location
}
