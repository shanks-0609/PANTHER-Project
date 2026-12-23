param([string]$Output = 'v2/local/nnunet-small-tumor')
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Output already exists: $Output" }
New-Item -ItemType Directory -Path $Output | Out-Null
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONIOENCODING = 'utf-8'
$python = 'v2/local/nnunet-env/Scripts/python.exe'
foreach ($fold in 0..4) {
    $work = "v2/local/nnunet-cropfold$fold"
    $log = Join-Path $work "fold$fold.log"
    $start = Get-Content -LiteralPath $log | Select-String '^Experiment directory: ' | Select-Object -First 1
    if (!$start) { throw "Missing original fold $fold experiment" }
    $original = $start.Line.Substring('Experiment directory: '.Length)
    $resume = Join-Path $original best.json
    Write-Output "Starting targeted continuation for fold $fold"
    $trainingArgs = @('-u','-m','v2.nnunet_pilot', $work,'--split-manifest',"$work/crop_split.json",
        '--epochs','56','--final-only','--resume',$resume,'--resume-lr','0.001',
        '--small-tumor-size-manifest',"v2/local/task1-folds/fold-$fold.json")
    & $python @trainingArgs | Tee-Object -FilePath (Join-Path $Output "fold$fold.log")
    if ($LASTEXITCODE) { throw "Targeted fold $fold failed" }
}
Write-Output 'All five targeted continuations finished'
