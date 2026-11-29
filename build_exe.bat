@echo off
rem ======================================================================
rem  SchoolScanner reproducible Windows build
rem   1. venv + pinned deps   2. icon   3. headless pipeline tests
rem   4. PyInstaller (onedir + onefile)   5. run self-test inside both .exe
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
rem Output folder (override with "set DISTDIR=..." e.g. while an older copy in dist\ is running,
rem because Windows locks a running .exe and the build could not replace it).
if not defined DISTDIR set "DISTDIR=dist"
rem "build_exe.bat verify" re-runs only the binary verification step.
if /i "%~1"=="verify" goto :verify

set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" if exist "%~dp0..\.venv\Scripts\python.exe" set "VENV=%~dp0..\.venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo [1/5] Creating virtual environment...
    py -3.12 -m venv "%VENV%" 2>nul || python -m venv "%VENV%" || goto :fail
)
set "PY=%VENV%\Scripts\python.exe"

echo [1/5] Installing pinned dependencies...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt || goto :fail

echo [2/5] Generating icon...
"%PY%" tools\make_icon.py || goto :fail

echo [3/5] Running headless pipeline and UI tests...
"%PY%" test_pipeline.py || goto :fail
"%PY%" test_ui.py || goto :fail

echo [4/5] Building executables with PyInstaller...
"%PY%" -m PyInstaller --noconfirm --clean --log-level WARN --distpath "%DISTDIR%" SchoolScanner.spec || goto :fail

rem Optional code signing (the real fix for SmartScreen / Smart App Control blocks).
rem   set SIGN_ARGS=/fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a
rem   (or /f cert.pfx /p password, or your Trusted Signing dlib arguments)
if defined SIGN_ARGS (
    echo Signing executables...
    signtool sign %SIGN_ARGS% "%DISTDIR%\SchoolScanner\SchoolScanner.exe" || goto :fail
    signtool sign %SIGN_ARGS% "%DISTDIR%\SchoolScanner_Standalone.exe" || goto :fail
)

:verify
echo [5/5] Verifying compiled binaries...
rem Verify from a short path: deeply nested folders can exceed Windows' 260-char MAX_PATH
rem for the bundled DLLs (the same advice applies to where users unzip the folder build).
rem robocopy (unlike xcopy) copes with long source paths; exit codes < 8 mean success.
set "VERIFY=%TEMP%\ssverify"
if exist "%VERIFY%" rmdir /s /q "%VERIFY%"
robocopy "%DISTDIR%\SchoolScanner" "%VERIFY%\SchoolScanner" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :fail
robocopy "%DISTDIR%" "%VERIFY%" "SchoolScanner_Standalone.exe" /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :fail
start "" /wait "%VERIFY%\SchoolScanner\SchoolScanner.exe" --selftest "%VERIFY%\onedir"
if errorlevel 1 goto :fail_verify
if not exist "%VERIFY%\onedir\selftest_scan.pdf" goto :fail_verify
start "" /wait "%VERIFY%\SchoolScanner_Standalone.exe" --selftest "%VERIFY%\onefile"
if errorlevel 1 goto :fail_verify
if not exist "%VERIFY%\onefile\selftest_scan.pdf" goto :fail_verify
rem Real window: demo pages, screenshot, clean close (fails if anything is logged as an error)
start "" /wait "%VERIFY%\SchoolScanner_Standalone.exe" --smoke-gui "%VERIFY%\gui"
if errorlevel 1 goto :fail_verify

echo.
echo BUILD OK
echo   %DISTDIR%\SchoolScanner_Standalone.exe
echo   %DISTDIR%\SchoolScanner\SchoolScanner.exe
exit /b 0

:fail_verify
echo Self-test of the compiled .exe failed - see %VERIFY%\*\selftest_result.json
:fail
echo BUILD FAILED
exit /b 1
