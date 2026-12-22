@echo off
chcp 65001 >nul
start "" pythonw "%~dp0blur_faces_gui.py" %*
