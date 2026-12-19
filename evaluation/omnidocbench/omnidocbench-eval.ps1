param(
    [Parameter(Mandatory)][string]$GroundTruth,
    [Parameter(Mandatory)][string]$Predictions,
    [Parameter(Mandatory)][string]$Results,
    [ValidateRange(1, 128)][int]$MatchWorkers = 4,
    [ValidateSet('forkserver', 'spawn')][string]$StartMethod = 'forkserver'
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

$launcher = Join-Path $PSScriptRoot 'docker_score.py'
$dockerArgs = @(
    'run', '--rm', '--entrypoint', 'python',
    '--volume', "${launcher}:/workspace/docker_score.py:ro",
    '--volume', "${gtPath}:/workspace/gt/OmniDocBench.json:ro",
    '--volume', "${predictionsPath}:/workspace/data_md/predictions:ro",
    '--volume', "${resultsPath}:/workspace/result",
    'ghcr.io/zeng-weijun/omnidocbench-eval:repro-ubuntu2204',
    '/workspace/docker_score.py', $StartMethod.ToLowerInvariant(), "$MatchWorkers"
)
& docker @dockerArgs
exit $LASTEXITCODE
