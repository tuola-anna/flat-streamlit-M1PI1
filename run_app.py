import subprocess
import sys
import time
import urllib.request

# Start streamlit
proc = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py",
     "--server.headless=true",
     "--server.address=127.0.0.1",
     "--server.port=8501"],
    cwd=r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

# Wait for startup
time.sleep(5)

# Check health
try:
    resp = urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=5)
    print(f"Health: {resp.read().decode()}")
except Exception as e:
    print(f"Health check failed: {e}")

# Read stdout
import os
import select

# Print what streamlit output
stdout_lines = []
while proc.poll() is None:
    line = proc.stdout.readline()
    if line:
        stdout_lines.append(line.strip())
        print(line, end="")
    else:
        break

print("\n--- Process exit code:", proc.poll(), "---")
