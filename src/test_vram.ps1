param(
    [ValidateSet("yolo11n","yolo11s","yolo11m")][string]$Model="yolo11s",
    [ValidateSet(4,8,16)][int]$Batch=8,
    [ValidateSet(640,960)][int]$Size=640,
    [ValidateRange(1,20)][int]$Epochs=5,
    [string]$Python=$env:ZKX_PYTHON
)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
if(-not $Python){
    $localPath=Join-Path $root '.python-path.local'
    if(Test-Path -LiteralPath $localPath){
        $Python=(Get-Content -LiteralPath $localPath -Raw).Trim()
    }else{
        $Python=(Get-Command python.exe).Source
    }
}
if(-not (Test-Path -LiteralPath $Python)){throw "Set -Python to a Python environment with torch, torchvision and ultralytics."}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$out=Join-Path $root 'experiments\vram'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log=Join-Path $out ("${Model}_${Size}_b${Batch}_${stamp}.log")
$old=$env:PYTHONUTF8
try{
    $env:PYTHONUTF8='1'
    & $Python -B -s -u (Join-Path $PSScriptRoot 'probe_vram.py') $Model $Batch --epochs $Epochs --size $Size *> $log
    if ($LASTEXITCODE -ne 0){Get-Content -LiteralPath $log -Tail 14;throw "Probe failed. See $log"}
    Get-Content -LiteralPath $log -Tail 1
}finally{$env:PYTHONUTF8=$old}
