@echo off
rem Installs MyMind on Windows, then sets it up: setup.bat (server and push-to-talk) or setup.bat client.
rem The work is done in setup.ps1, beside this file.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
exit /b %ERRORLEVEL%
