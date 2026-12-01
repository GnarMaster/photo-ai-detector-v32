$Run = Join-Path (Join-Path $env:USERPROFILE "photo-ai-live") ".run"
$f = Join-Path $Run "pids.txt"
if (Test-Path $f) {
    Get-Content $f | Where-Object { $_ } | ForEach-Object { Stop-Process -Id ([int]$_) -Force -ErrorAction SilentlyContinue }
    Remove-Item $f, (Join-Path $Run "url.txt") -ErrorAction SilentlyContinue
    Write-Host "stopped."
} else { Write-Host "not running." }
