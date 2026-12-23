$ErrorActionPreference='Stop'
$work=(Resolve-Path v2/local/nnunet-resenc-fold0).Path
$env:nnUNet_raw=Join-Path $work raw
$env:nnUNet_preprocessed=Join-Path $work preprocessed
$env:nnUNet_results=Join-Path $work results
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUNBUFFERED='1'
& v2/local/nnunet-env/Scripts/nnUNetv2_plan_and_preprocess.exe -d 771 -pl nnUNetPlannerResEncM -c 3d_fullres -np 1 -npfp 1 -gpu_memory_target 5 --verify_dataset_integrity -overwrite_plans_name Panther5GB --no_pbar
if($LASTEXITCODE){throw "Fold preparation failed with exit code $LASTEXITCODE"}
& v2/local/nnunet-env/Scripts/python.exe -u -m v2.nnunet_pilot v2/local/nnunet-resenc-fold0 --split-manifest v2/local/task1-folds/fold-0.json --epochs 50 --final-only
if($LASTEXITCODE){throw "Fold training failed with exit code $LASTEXITCODE"}
