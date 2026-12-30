param([ValidateRange(1, 4)][int]$FirstFold = 1)

$ErrorActionPreference = 'Stop'
$local = 'v2/local'
$root = "$local/transfer-ct"
$python = "$local/nnunet-env/Scripts/python.exe"
$dataset = 'Dataset771_PantherTask1'
$source = Get-Content "$local/nnunet-resenc-fold0/preprocessed/$dataset/PantherTransfer5GB.json" -Raw | ConvertFrom-Json -AsHashtable
$checkpoint = (Resolve-Path "$root/checkpoint_final.pth").Path
if ((Get-Item -LiteralPath $checkpoint).Length -ne 819541958) { throw 'Wrong transfer checkpoint size' }
$prefix = 'Experiment directory: '

foreach ($fold in $FirstFold..4) {
    $workspace = "$local/nnunet-resenc-fold$fold"
    $plansDir = "$workspace/preprocessed/$dataset"
    $plans = Get-Content "$plansDir/Panther5GB.json" -Raw | ConvertFrom-Json -AsHashtable
    $plans.plans_name = 'PantherTransfer5GB'
    foreach ($key in @('architecture', 'patch_size', 'batch_size')) {
        $plans.configurations['3d_fullres'][$key] = $source.configurations['3d_fullres'][$key]
    }
    $plans | ConvertTo-Json -Depth 100 | Set-Content "$plansDir/PantherTransfer5GB.json"
    $options = @($workspace, '--split-manifest', "$local/task1-folds/fold-$fold.json", '--plans-identifier', 'PantherTransfer5GB', '--final-only')
    $log = "$root/fold-$fold-25.log"
    & $python -u -m v2.nnunet_pilot @options --pretrained $checkpoint --initial-lr 0.001 --epochs 25 > $log 2> "$root/fold-$fold-25.err.log"
    if ($LASTEXITCODE) { throw "Fold $fold epoch 25 failed" }
    $line = Get-Content $log | Where-Object { $_.StartsWith($prefix) } | Select-Object -First 1
    if (!$line) { throw "Fold $fold did not report an experiment directory" }
    $resume = Join-Path $line.Substring($prefix.Length) best.json
    $log = "$root/fold-$fold-50.log"
    & $python -u -m v2.nnunet_pilot @options --resume $resume --resume-lr 0.0005 --epochs 50 > $log 2> "$root/fold-$fold-50.err.log"
    if ($LASTEXITCODE) { throw "Fold $fold epoch 50 failed" }
    & $python -m v2.pool_resenc_transfer --through $fold --out "$root/standalone-results.md"
    if ($LASTEXITCODE) { throw "Fold $fold paired report failed" }
}
