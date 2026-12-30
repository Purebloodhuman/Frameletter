$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
foreach ($tool in 'ffmpeg','ffprobe') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw 'Install FFmpeg (winget install Gyan.FFmpeg), then reopen the terminal.' }
}
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE) { throw 'Install 64-bit Python 3.13 with tkinter and retry setup.' }
}
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
# Keep the optional GPU build out of the CPU environment. Both wheels
# provide the same Python module, so only GPU workers load this directory.
if (-not (Test-Path '.runtime/directml/onnxruntime_directml-1.24.4.dist-info')) {
    & ./.venv/Scripts/python.exe -m pip install --no-deps --target .runtime/directml --upgrade onnxruntime-directml==1.24.4
    if ($LASTEXITCODE) { Write-Warning 'GPU support unavailable. Frameletter will use CPU processing.' }
}
$models = @{
    eng = '8280AED0782FE27257A68EA10FE7EF324CA0F8D85BD2FD145D1C2B560BCB66BA'
    chi_sim = '4FEF2D1306C8E87616D4D3E4C6C67FAF5D44BE3342290CF8F2F0F6E3AA7E735B'
    chi_tra = '1AA60488574CAFA69486D919284F079CA9B68FCC7F6AD8DC1FF1B318DFD97028'
    mya = '629DC3AB7ADF4321F329D99F8C737D920308DF7519734E36277B773C24DF0699'
}
New-Item -ItemType Directory -Force .runtime/tessdata | Out-Null
foreach ($lang in $models.Keys) {
    $path = ".runtime/tessdata/$lang.traineddata"
    if ((Test-Path $path) -and (Get-FileHash $path).Hash -eq $models[$lang]) { continue }
    Invoke-WebRequest "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/$lang.traineddata" -OutFile "$path.download"
    if ((Get-FileHash "$path.download").Hash -ne $models[$lang]) { throw 'OCR model checksum mismatch.' }
    Move-Item -Force "$path.download" $path
}
$v4Path = ".runtime/en_rec.onnx"
$v4Hash = "E8770C967605983D1570CDF5352041DFB68FA0C21664F49F47B155ABD3E0E318"
if (-not (Test-Path $v4Path) -or (Get-FileHash $v4Path).Hash -ne $v4Hash) {
    Invoke-WebRequest "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx" -OutFile "$v4Path.download"
    if ((Get-FileHash "$v4Path.download").Hash -ne $v4Hash) { throw "PP-OCRv4 English checksum mismatch." }
    Move-Item -Force "$v4Path.download" $v4Path
}
# Smart review compares the Chinese v6 result with an independent v5 reader.
$v5Path = ".runtime/ch_rec_mobile.onnx"
$v5Hash = "5825FC7EBF84AE7A412BE049820B4D86D77620F204A041697B0494669B1742C5"
if (-not (Test-Path $v5Path) -or (Get-FileHash $v5Path).Hash -ne $v5Hash) {
    Invoke-WebRequest "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx" -OutFile "$v5Path.download"
    if ((Get-FileHash "$v5Path.download").Hash -ne $v5Hash) { throw "PP-OCRv5 Chinese checksum mismatch." }
    Move-Item -Force "$v5Path.download" $v5Path
}
$recognizers = @{
    small = '6F327246B50388F3C176AE304BD95767EA6DC0C9AE92153EF8CBE210B3C14884'
    medium = 'EEF444829DBBE18D7FEA59A3F6EB75647518D2B3A9568D27C92E42940204894B'
}
foreach ($size in $recognizers.Keys) {
    $filename = "PP-OCRv6_rec_$size.onnx"
    $path = ".runtime/$filename"
    if ((Test-Path $path) -and (Get-FileHash $path).Hash -eq $recognizers[$size]) { continue }
    Invoke-WebRequest "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/$filename" -OutFile "$path.download"
    if ((Get-FileHash "$path.download").Hash -ne $recognizers[$size]) { throw "PP-OCRv6 $size checksum mismatch." }
    Move-Item -Force "$path.download" $path
}
& ./.venv/Scripts/python.exe -B -c "import burmese, sys; sys.exit(0 if all(burmese.available(m) for m in (burmese.KRAKEN, burmese.BURVISION)) else 1)"
if ($LASTEXITCODE) { Write-Warning 'Some Burmese readers are unavailable. Restore the models/burmese folder from the app package and restart Frameletter. Tesseract remains available.' }
Write-Host 'Setup complete. Open Launch.cmd to start Frameletter.'

