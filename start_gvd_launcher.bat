@echo off
setlocal EnableExtensions
title GVD supervisor launcher
cd /d "%~dp0"

rem Watches the GVD bus folder for the in-game GVD app's "Open Supervisor" button.
rem Starts play_gvd.bat / play_gvd_tech.bat only when the supervisor is not already live.
rem Leave this window open while you play. Extra args pass through (--once, --dry-run, ...).
set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
  echo [GVD] Python 3 not found. Install Python 3 from python.org and tick "Add to PATH".
  exit /b 1
)
%PY% "%~dp0python\runtime\supervisor_launcher.py" %*
exit /b %errorlevel%
