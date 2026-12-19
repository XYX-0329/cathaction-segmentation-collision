"""Run preflight and the full experiment sequentially under one VS Code task."""
import subprocess,sys
from protocol import ROOT
if (ROOT/'runs/PAUSE').exists():sys.exit('已暂停')
if not (ROOT/'checks/preflight.json').exists():
    subprocess.run([sys.executable,'-u',str(ROOT/'preflight.py')],cwd=ROOT,check=True)
subprocess.run([sys.executable,'-u',str(ROOT/'run.py')],cwd=ROOT,check=True)
