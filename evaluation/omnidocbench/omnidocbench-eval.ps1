param(
    [Parameter(Mandatory)][string]$GroundTruth,
    [Parameter(Mandatory)][string]$Predictions,
    [Parameter(Mandatory)][string]$Results,
    [ValidateRange(1, 128)][int]$MatchWorkers = 4
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $GroundTruth -PathType Leaf)) {
    throw "Ground truth must be an existing JSON file: $GroundTruth"
}
if (-not (Test-Path -LiteralPath $Predictions -PathType Container)) {
    throw "Predictions must be an existing directory: $Predictions"
}
if (-not (Test-Path -LiteralPath $Results -PathType Container)) {
    [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Results)) | Out-Null
}
$gtPath = (Resolve-Path -LiteralPath $GroundTruth).ProviderPath
$predictionsPath = (Resolve-Path -LiteralPath $Predictions).ProviderPath
$resultsPath = (Resolve-Path -LiteralPath $Results).ProviderPath

$command = @"
cat > configs/custom.yaml << 'EOF'
end2end_eval:
  metrics:
    text_block:
      metric: [Edit_dist]
    display_formula:
      metric: [Edit_dist, CDM]
    table:
      metric: [TEDS, Edit_dist]
    reading_order:
      metric: [Edit_dist]
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: ./gt/OmniDocBench.json
    prediction:
      data_path: ./data_md/predictions
    match_method: quick_match
    match_workers: $MatchWorkers
    quick_match_truncated_timeout_sec: 300
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
EOF
python pdf_validation.py --config configs/custom.yaml
"@

$dockerArgs = @(
    'run', '--rm', '--entrypoint', 'bash',
    '--volume', "${gtPath}:/workspace/gt/OmniDocBench.json:ro",
    '--volume', "${predictionsPath}:/workspace/data_md/predictions:ro",
    '--volume', "${resultsPath}:/workspace/result",
    'ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204',
    '-c', ($command -replace "`r`n", "`n")
)
& docker @dockerArgs
exit $LASTEXITCODE
