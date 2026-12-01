# One-time setup. Builds %USERPROFILE%\photo-ai-live with the layout demo\server.py expects:
#   photo-ai-live\            team repo code + weights   (ROOT)
#   photo-ai-live\experiments   this repo, cloned here (a junction would be resolved away by Path.resolve())
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Work = Join-Path $env:USERPROFILE "photo-ai-live"
$Rel  = "https://github.com/junha100/photo-verification/releases/download/models-v1"

function Need($cmd, $hint) { if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found. $hint" } }
Need git "Install Git for Windows."
Need python "Install Python 3.12 from python.org (tick 'Add to PATH')."

if (-not (Test-Path (Join-Path $Work "AI"))) {
    Write-Host "[1/5] cloning team repo code ..."
    git clone --depth 1 https://github.com/junha100/photo-verification.git $Work
    # the team repo tracks a leaked shared API key in .env: never keep it
    Remove-Item -Recurse -Force (Join-Path $Work ".git"), (Join-Path $Work ".env"), (Join-Path $Work "UI"), (Join-Path $Work "Admin"), (Join-Path $Work "tools") -ErrorAction SilentlyContinue
} else { Write-Host "[1/5] team code already present" }

function Get-Model($url, $path, $sha) {
    if ((Test-Path $path) -and ((Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -eq $sha)) { Write-Host "  ok  $path"; return }
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    Write-Host "  downloading $url"
    Invoke-WebRequest $url -OutFile $path
    if ((Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -ne $sha) { Remove-Item $path; throw "sha256 mismatch for $path" }
}
Write-Host "[2/5] model files (1.2 GB, sha256 checked) ..."
Get-Model "$Rel/dda-pretrained.pth"  (Join-Path $Work ".local\dda-detector\DDA_ckpt.pth") "b27a31d39374803ddeff02bfabb2be76e190b04300490cddfafb24f683f37e3e"
Get-Model "$Rel/dda-adapted-head.pt" (Join-Path $Work ".local\dda-head-adaptation\candidate-head.pt") "204c7d97ec6c07e38674c5543a48afda03f757766c5b153f57e78ef50d443721"

Write-Host "[3/5] this repo as 'experiments' ..."
$Exp = Join-Path $Work "experiments"
if (Test-Path (Join-Path $Exp ".git")) { git -C $Exp pull --ff-only } else { git clone https://github.com/GnarMaster/photo-ai-detector-v32.git $Exp }

Write-Host "[4/5] python environment ..."
$Venv = Join-Path $Work ".venv"
if (-not (Test-Path $Venv)) { python -m venv $Venv }
$Py = Join-Path $Venv "Scripts\python.exe"
& $Py -m pip install --upgrade pip | Out-Null
& $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) {
    Write-Host "CUDA wheel failed, falling back to CPU torch"
    & $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}
& $Py -m pip install numpy pillow

Write-Host "[5/5] check ..."
& $Py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
Write-Host "Setup done. Run start.cmd"
