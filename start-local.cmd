@echo off
setlocal
set "LAB_PORT=%~1"
if not defined LAB_PORT set "LAB_PORT=4173"

if exist "%~dp0scripts\serve-local.mjs" (
    if not exist "%~dp0dist\index.html" (
        echo Build output is missing. Run npm.cmd ci and npm.cmd run build, then try again.
        pause
        exit /b 1
    )
    node "%~dp0scripts\serve-local.mjs" "%LAB_PORT%" "%~dp0dist"
) else (
    node "%~dp0serve-local.mjs" "%LAB_PORT%"
)

set "LAB_EXIT=%ERRORLEVEL%"
if not "%LAB_EXIT%"=="0" pause
exit /b %LAB_EXIT%
