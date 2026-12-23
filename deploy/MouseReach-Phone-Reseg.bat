@echo off
REM ============================================================
REM MouseReach Phone Re-seg - the phone-shaped re-segmentation window
REM ============================================================
REM Activates the MouseReach conda environment and runs
REM the window in this (visible) console, as whoever double-clicks
REM it. It runs the module itself, so it works before the
REM mousereach-phone-reseg command is installed. The window opens full screen; through Remote
REM Desktop from a phone it takes the phone's screen.
REM
REM Install: copy this file to the Desktop (or make a shortcut to it).
REM Environment: set MOUSEREACH_ENV to the environment's name or folder
REM if it is not called "mousereach". Options given to this file are
REM passed on (for example --group or --windowed).
REM ============================================================

title MouseReach Phone Re-seg

REM An environment kept in the envs folder two levels above the tool's folder is
REM used by its full path: conda does not find such a folder by name.
if not defined MOUSEREACH_ENV if exist "%~dp0..\..\..\envs\mousereach\python.exe" for %%E in ("%~dp0..\..\..\envs\mousereach") do set "MOUSEREACH_ENV=%%~fE"
if not defined MOUSEREACH_ENV set "MOUSEREACH_ENV=mousereach"

REM --- Find conda: on PATH, else a usual install folder ---
set "ACTIVATE="
where conda >nul 2>nul && set "ACTIVATE=conda activate"
if not defined ACTIVATE (
    for %%R in (
        "%ProgramData%\anaconda3"
        "%ProgramData%\miniconda3"
        "%USERPROFILE%\anaconda3"
        "%USERPROFILE%\miniconda3"
        "%LOCALAPPDATA%\anaconda3"
        "%LOCALAPPDATA%\miniconda3"
    ) do (
        if exist "%%~R\Scripts\activate.bat" if not defined ACTIVATE set "ACTIVATE=%%~R\Scripts\activate.bat"
    )
)
if not defined ACTIVATE (
    echo ERROR: conda was not found. Open Anaconda Prompt, run
    echo   conda activate %MOUSEREACH_ENV%
    echo   python -m mousereach.review.phone_reseg.window
    pause
    exit /b 1
)

if "%ACTIVATE%"=="conda activate" (
    call conda activate "%MOUSEREACH_ENV%"
) else (
    call "%ACTIVATE%" "%MOUSEREACH_ENV%"
)
if %errorlevel% neq 0 (
    echo ERROR: could not activate the environment "%MOUSEREACH_ENV%".
    pause
    exit /b 1
)

python -m mousereach.review.phone_reseg.window %*
echo.
pause
