@echo off
chcp 65001 >nul
if "%~1"=="" (
  echo 把视频文件或文件夹拖到这个脚本图标上即可自动打码。
  pause
  exit /b 1
)
:loop
if "%~1"=="" goto done
python "%~dp0blur_faces.py" "%~1"
shift
goto loop
:done
echo.
echo 全部处理完成！
pause
