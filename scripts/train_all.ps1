param(
    [string]$Python = "python",
    [string]$ProjectRoot = "Q:\Seq2Seq\artifacts"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = (Join-Path $PSScriptRoot "..\src")
$env:HF_HOME = (Join-Path $ProjectRoot "cache\huggingface")
$env:TORCH_HOME = (Join-Path $ProjectRoot "cache\torch")

foreach ($name in @("gru_no_attention", "gru_attention", "transformer")) {
    & $Python -m seq2seq_lab.train --config "configs\$name.yaml" --project-root $ProjectRoot --resume auto
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $name" }
}
