# Fish Lens API 실행: uvicorn(내부 http 127.0.0.1:8000) + Caddy(외부 https 443, Let's Encrypt IP 인증서 자동 갱신)
#   외부 https://<공인IP>/docs  ->  공유기 443  ->  이 PC 443 (Caddy)  ->  127.0.0.1:8000 (uvicorn)
# 사용:  powershell -ExecutionPolicy Bypass -File run_api.ps1      (Ctrl+C 로 둘 다 종료)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$caddy = (Get-Command caddy -ErrorAction SilentlyContinue).Source
if (-not $caddy) {
    $caddy = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter caddy.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $caddy) { throw "caddy.exe 가 없습니다: winget install CaddyServer.Caddy" }

$python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
$api = Start-Process $python -NoNewWindow -PassThru -ArgumentList @(
    "-m", "uvicorn", "fish_api:app", "--host", "127.0.0.1", "--port", "8000",
    "--proxy-headers", "--forwarded-allow-ips=127.0.0.1")
Write-Host "uvicorn PID $($api.Id) (127.0.0.1:8000), Caddy 시작..."
try {
    & $caddy run --config Caddyfile
} finally {
    if (-not $api.HasExited) { Stop-Process -Id $api.Id -Force }
}
