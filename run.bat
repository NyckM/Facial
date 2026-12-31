@echo off
rem Facial: o unico arquivo para abrir. Na primeira vez ele prepara o proprio app; o rastreador
rem (GNM Prediction) e os modelos sao instalados de dentro do app, na aba Configuracoes.
setlocal
cd /d "%~dp0"
title Facial
if not exist .venv\Scripts\python.exe goto prepare
.venv\Scripts\python -c "import fastapi, uvicorn, numpy, scipy, PIL" >nul 2>nul
if errorlevel 1 goto packages
goto open

:prepare
echo Preparando o Facial pela primeira vez. Leva um ou dois minutos...
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto nopython
%PY% -m venv .venv
if errorlevel 1 goto failed

:packages
echo Instalando o que o Facial usa...
.venv\Scripts\python -m pip install --upgrade pip -q
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto failed

:open
set "MESH_OPEN=1"
echo Facial em http://127.0.0.1:8765  -  deixe esta janela aberta enquanto usa; feche para encerrar.
.venv\Scripts\python -m uvicorn app:app --app-dir server --host 127.0.0.1 --port 8765
goto :eof

:nopython
echo.
echo O Facial precisa do Python 3.10 ou mais novo.
echo Instale de https://www.python.org/downloads/ marcando "Add python.exe to PATH" e abra este arquivo de novo.
echo.
pause
exit /b 1

:failed
echo.
echo A preparacao nao terminou. As mensagens acima dizem o motivo; com internet, abra este arquivo de novo.
echo.
pause
exit /b 1
