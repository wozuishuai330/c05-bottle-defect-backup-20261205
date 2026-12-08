@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m streamlit run app.py
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        py -3.11 -X utf8 -m streamlit run app.py
    ) else (
        python -X utf8 -m streamlit run app.py
    )
)
set "c05exit=%errorlevel%"
popd
if not "%c05exit%"=="0" pause
exit /b %c05exit%
