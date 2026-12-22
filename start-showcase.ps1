# Starts the ClearScore case-study site on this PC.
#
#   .\start-showcase.ps1          # dev mode, http://localhost:3000
#   .\start-showcase.ps1 -Prod    # production build (use this when sharing)
#   .\start-showcase.ps1 -Prod -Share   # also opens a Cloudflare quick tunnel
#
# The scoring API (showcase_api.py) runs on 127.0.0.1:8000 and is reached only
# through the site's /api proxy, so the tunnel exposes a single port.
param([switch]$Prod, [switch]$Share)

$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Missing .venv - the API must run with the pinned packages in requirements.txt (lightgbm 4.6.0)." }

$api = Start-Process -FilePath $python -ArgumentList "-m", "uvicorn", "showcase_api:app", "--host", "127.0.0.1", "--port", "8000" `
  -WorkingDirectory $root -PassThru -NoNewWindow
Write-Host "API started (pid $($api.Id)) on 127.0.0.1:8000"

Push-Location (Join-Path $root "web")
try {
  if ($Prod) {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Build failed." }
    $web = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "start", "--", "--port", "3000" -PassThru -NoNewWindow
  } else {
    $web = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev", "--", "--port", "3000" -PassThru -NoNewWindow
  }
  Write-Host "Site starting (pid $($web.Id)) on http://localhost:3000"

  if ($Share) {
    if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
      Write-Warning "cloudflared is not installed. Install it with: winget install Cloudflare.cloudflared"
    } else {
      Write-Host "Opening a Cloudflare quick tunnel; the public https://...trycloudflare.com address appears below."
      cloudflared tunnel --url http://localhost:3000
    }
  }
  Write-Host "Press Ctrl+C to stop."
  Wait-Process -Id $web.Id
} finally {
  Pop-Location
  # /T also stops the node process npm started
  foreach ($p in @($web, $api)) { if ($p -and -not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null } }
}
