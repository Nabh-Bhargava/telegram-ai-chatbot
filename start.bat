@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setup has not been run yet. Double-click install.bat first.
    pause
    exit /b 1
)
echo Starting the bot. Keep this window open. Press Ctrl+C to stop it.
echo.
".venv\Scripts\python.exe" -m localchat
echo.
echo The bot has stopped. If something went wrong, see logs\bot.log
pause