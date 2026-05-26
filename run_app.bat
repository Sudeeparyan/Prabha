@echo off
cd /d "%~dp0"
"C:\Users\Dell\anaconda3\Scripts\streamlit.exe" run thesis_chatbot.py --server.fileWatcherType=none
