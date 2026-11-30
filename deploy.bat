@echo off
rem Publishes to GitHub and deploys to Vercel
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy.ps1" %*
pause
