"""Prepare downstream and pre-training windows for the four main datasets."""
import argparse
from pathlib import Path
import subprocess
import sys

LENGTHS = {"PEMS03": 864, "PEMS04": 2016, "PEMS07": 864, "PEMS08": 2016}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(LENGTHS), default=list(LENGTHS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for dataset in args.datasets:
        script = root / "scripts" / "data_preparation" / dataset / "generate_training_data.py"
        for length in (12, LENGTHS[dataset]):
            subprocess.run([sys.executable, str(script), "--history_seq_len", str(length),
                            "--future_seq_len", "12"], cwd=str(root), check=True)

if __name__ == "__main__":
    main()
