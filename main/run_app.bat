@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"
title 手语翻译系统启动器

echo ========================================
echo   手语翻译系统 - 启动中...
echo ========================================

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 找不到 .venv\Scripts\python.exe
    echo 请先创建虚拟环境并安装依赖：
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [1/5] 数据库迁移...
".venv\Scripts\python.exe" backend\manage.py migrate --noinput
if errorlevel 1 (
    echo [错误] 数据库迁移失败，请查看上方报错信息。
    pause
    exit /b 1
)

echo [2/5] 启动 Django 后端 (端口 8000)...
start "Django后端" cmd /k ".venv\Scripts\python.exe backend\manage.py runserver 0.0.0.0:8000"

echo       等待后端就绪（首次需加载 TFNet 模型，请耐心等待）...
powershell -NoProfile -Command "for($i=0;$i -lt 180;$i++){try{$c=New-Object Net.Sockets.TcpClient('127.0.0.1',8000);$c.Close();exit 0}catch{Start-Sleep -Seconds 1}};exit 1"
if errorlevel 1 echo [警告] 后端 180 秒内未就绪，请查看「Django后端」窗口中的报错。

echo [3/5] 启动 Web 前端 (端口 5173)...
start "Vue前端" cmd /k "cd sign_language && npm run dev"

echo [4/5] 启动 GPT-SoVITS 音色克隆引擎 (端口 9870)...
if exist "..\voice_clone_server\GPT-SoVITS\api_v2.py" (
    start "GPT-SoVITS" cmd /k "cd /d ..\voice_clone_server\GPT-SoVITS && ..\..\main\.venv\Scripts\python.exe api_v2.py -a 127.0.0.1 -p 9870 -c GPT_SoVITS/configs/tts_infer.yaml"
    echo       真实音色克隆引擎已启动
) else (
    echo       GPT-SoVITS 未安装，将使用 fallback 模式
)

echo [5/5] 启动音色克隆代理服务 (端口 9880)...
if exist "..\voice_clone_server\api_server.py" (
    start "音色克隆" cmd /k ".venv\Scripts\python.exe ..\voice_clone_server\api_server.py --port 9880"
)

echo ========================================
echo   启动完成！
echo   后端:      http://127.0.0.1:8000
echo   前端:      http://localhost:5173
echo   音色克隆:  http://localhost:9880
echo   GPT-SoVITS: http://localhost:9870
echo ========================================
echo 提示：等「Django后端」窗口出现 Starting development server 后，再打开前端页面操作。
pause
