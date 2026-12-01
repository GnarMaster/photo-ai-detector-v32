# Starts the demo server + a free Cloudflare quick tunnel and prints the public URL.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Work = Join-Path $env:USERPROFILE "photo-ai-live"
$Py   = Join-Path $Work ".venv\Scripts\python.exe"
$Run  = Join-Path $Work ".run"
$Port = 7860
if (-not (Test-Path $Py)) { throw "Run setup.cmd first." }
New-Item -ItemType Directory -Force $Run | Out-Null
if (Test-Path (Join-Path $Run "pids.txt")) { Write-Host "Already running? Run stop.cmd first."; exit 1 }

$Cf = Join-Path $Run "cloudflared.exe"
if (-not (Test-Path $Cf)) {
    Write-Host "downloading cloudflared (once) ..."
    Invoke-WebRequest "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $Cf
}

$env:HOST = "127.0.0.1"; $env:PORT = "$Port"
$srv = Start-Process $Py -ArgumentList "-B","-u","experiments\demo\server.py" -WorkingDirectory $Work -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Run "server.log") -RedirectStandardError (Join-Path $Run "server.err.log")
Write-Host "loading model (about 1 minute) ..."
$ok = $false
for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep 2
    if ($srv.HasExited) { throw "server exited. See $Run\server.err.log" }
    try { if ((Invoke-WebRequest "http://127.0.0.1:$Port/healthz" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $ok = $true; break } } catch {}
}
if (-not $ok) { Stop-Process -Id $srv.Id -Force; throw "server did not become ready." }

$tlog = Join-Path $Run "tunnel.log"
$tun = Start-Process $Cf -ArgumentList "tunnel","--no-autoupdate","--url","http://127.0.0.1:$Port" -PassThru -WindowStyle Hidden -RedirectStandardError $tlog
"$($srv.Id)`n$($tun.Id)" | Set-Content (Join-Path $Run "pids.txt")

$url = $null
for ($i = 0; $i -lt 30 -and -not $url; $i++) {
    Start-Sleep 1
    if (Test-Path $tlog) { $m = Select-String -Path $tlog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1; if ($m) { $url = $m.Matches[0].Value } }
}
if ($url) { Write-Host ""; Write-Host "LIVE:  $url"; Set-Content (Join-Path $Run "url.txt") $url }
else { Write-Host "tunnel started but URL not found yet. See $tlog" }
Write-Host "Local: http://127.0.0.1:$Port   Stop with stop.cmd"
