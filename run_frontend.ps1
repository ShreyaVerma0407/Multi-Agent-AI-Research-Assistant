$envFile = "frontend\.env"
if (-not (Test-Path $envFile)) { Write-Error "Create frontend\.env first (see frontend\.env.example)"; exit 1 }

$line = Get-Content $envFile | Where-Object { $_ -match '^\s*BACKEND_URL\s*=' } | Select-Object -First 1
$url = ($line -replace '^\s*BACKEND_URL\s*=\s*', '').Trim().Trim('"').Trim("'")
if (-not $url) { Write-Error "BACKEND_URL is missing in frontend\.env"; exit 1 }

Set-Content -Path "frontend\js\env.js" -Value "window.BACKEND_URL = '$url';" -Encoding ascii
Write-Host "Frontend will call: $url"

Set-Location frontend
python -m http.server 5500