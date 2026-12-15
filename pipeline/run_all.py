"""Run every step in order."""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
for cmd in (["s1_split.py"], ["-m", "pytest", "-q", "test_quantum.py"], ["s2_features.py"], ["s3_train.py"], ["s4_noise.py"], ["s5_report.py"]):
    print("==", *cmd, flush=True)
    subprocess.run([sys.executable, *cmd], cwd=here, check=True)
