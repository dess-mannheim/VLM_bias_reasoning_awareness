"""Fetch the pinned upstream SADCAT files and install quanteda locally.

Run from any directory: .venv/bin/python scripts/first_impression/setup_sadcat.py
The source and R package library are stored in the ignored dataset directory.
"""
from pathlib import Path
import hashlib
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from analysis.first_impression_sadcat import COMMIT, SOURCE_HASHES

source = ROOT / 'dataset/sadcat/source'
for relative, expected in SOURCE_HASHES.items():
    path = source / relative
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        continue
    url = f'https://raw.githubusercontent.com/gandalfnicolas/SADCAT/{COMMIT}/{relative}'
    print(f'Downloading {url}', flush=True)
    with urlopen(url, timeout=90) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'Unexpected upstream file hash: {relative}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
lib = ROOT / 'dataset/sadcat/R-library'
lib.mkdir(parents=True, exist_ok=True)
script = '''args <- commandArgs(TRUE)
.libPaths(c(args[1], .libPaths()))
if (!requireNamespace("quanteda", quietly=TRUE)) {
  install.packages("quanteda", lib=args[1], repos="https://cloud.r-project.org")
}
if (!requireNamespace("quanteda", quietly=TRUE)) stop("quanteda install failed")
cat("quanteda", as.character(packageVersion("quanteda")), "\\n")
'''
subprocess.run(['Rscript', '-e', script, str(lib)], check=True)
print('SADCAT source and quanteda are ready.')
