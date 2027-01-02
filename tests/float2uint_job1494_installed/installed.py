import subprocess
import sys
import tempfile
from pathlib import Path

fixture = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='float2uint-job1494-') as scratch:
    subprocess.run(['bash', fixture / 'run.sh', sys.argv[1], sys.argv[2],
                    Path(scratch) / 'replay'], check=True)
