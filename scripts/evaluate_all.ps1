param(
    [string]$Python = "python",
    [string]$ProjectRoot = "Q:\Seq2Seq\artifacts",
    [switch]$SkipBertScore
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Join-Path $PSScriptRoot "..\src")
$env:HF_HOME = (Join-Path $ProjectRoot "cache\huggingface")

foreach ($name in @("gru_no_attention", "gru_attention", "transformer")) {
    $arguments = @("-m", "seq2seq_lab.evaluate", "--config", "configs\$name.yaml", "--project-root", $ProjectRoot)
    if ($SkipBertScore) { $arguments += "--skip-bertscore" }
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $name" }
}
