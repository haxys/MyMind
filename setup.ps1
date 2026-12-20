# Installs MyMind on Windows, then sets it up. Run it through setup.bat:
#
#   setup.bat           the server and push-to-talk (setup then asks how this computer will be used)
#   setup.bat client    push-to-talk only, for a MyMind server on another computer
#
# It installs uv (https://docs.astral.sh/uv/) if need be, which brings its own Python; then MyMind from this folder
# (or from MYMIND_FROM: another folder, or a git URL), with the speech packages for Windows; then runs
# `mymind setup`. Run it again at any time: it installs this copy over the last one and keeps your settings.
param([string]$Use = "server")
$ErrorActionPreference = "Stop"

if ($Use -notin @("server", "client")) {
    Write-Error "usage: setup.bat [client]"
    exit 2
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv, which installs MyMind and its Python..."
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

$extras = if ($Use -eq "client") { "client" } else { "server,client,stt-faster,tts-piper" }

$from = if ($env:MYMIND_FROM) { $env:MYMIND_FROM } else { $PSScriptRoot }
$source = if ($from -like "git+*") { $from }
    elseif ($from -like "*://*") { "git+$from" }
    else { ([Uri](Resolve-Path $from).Path).AbsoluteUri }

# Windows won't replace the files of a program that's running: stop the MyMind installed last time (setup starts
# the new one).
$installed = Join-Path (uv tool dir) "mymind"
Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith("$installed\") } | Stop-Process -Force

Write-Host "Installing MyMind ($extras)..."
uv tool install --force --reinstall-package mymind --python 3.13 "mymind[$extras] @ $source"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv tool update-shell | Out-Null  # `mymind` and `mymind-client` in new terminals

& (Join-Path (uv tool dir --bin) "mymind.exe") setup
exit $LASTEXITCODE
