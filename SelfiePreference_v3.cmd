@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "HF_HUB_OFFLINE="
set "HF_HUB_DISABLE_TELEMETRY=1"
set "APP_PY=runtime\python.exe"
if exist "%APP_PY%" goto launch
set "APP_PY=.venv\Scripts\python.exe"
if exist "%APP_PY%" goto dependencies

echo SelfiePreference - Python 3.12 환경을 준비합니다.
py -3.12 -V >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
    goto checkenv
)
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv
    goto checkenv
)
python -c "import sys, struct; sys.exit(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8)" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .venv
:checkenv
if errorlevel 1 goto failed
if not exist "%APP_PY%" goto failed

:dependencies
"%APP_PY%" -c "import sys, struct; sys.exit(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8)" || goto missing
fc /b requirements.txt .venv\installed-windows.txt >nul 2>&1
if not errorlevel 1 goto models
echo 필요한 패키지를 설치합니다. 첫 실행에는 시간이 걸립니다.
"%APP_PY%" -m pip install -r requirements.txt || goto failed
copy /y requirements.txt .venv\installed-windows.txt >nul || goto failed

:models
echo 모델 파일을 확인합니다.
"%APP_PY%" -X utf8 prepare_models.py || goto failed

:launch
set "HF_HUB_OFFLINE=1"
echo SelfiePreference v4 - Starting local service...
"%APP_PY%" -B -X utf8 -m src.v3_server %*
if errorlevel 1 goto failed
exit /b 0

:missing
echo Python 3.12 64비트가 필요합니다. 설치 후 다시 실행해 주세요.
echo https://www.python.org/downloads/release/python-31210/
:failed
echo 실행에 실패했습니다. 위 오류 메시지를 확인해 주세요.
pause
exit /b 1
