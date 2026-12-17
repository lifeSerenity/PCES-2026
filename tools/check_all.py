"""Verify the distribution, recalculate the reported statistics and replay public decisions."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print("\nRunning", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-S", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Additional reconstructed inputs")
    options = parser.parse_args()
    run("tools/verify.py")
    run("tools/check_data.py")
    run("tools/check_theory.py")
    run("-m", "unittest", "discover", "-s", "tests", "-t", ".", "-q")
    run("-m", "unittest", "checks.test_zero_budget", "-q")
    run("tools/verify_results.py")
    run("tools/check_decisions.py")
    if options.inputs:
        run("tools/check_decisions.py", "--inputs", str(options.inputs.resolve()))
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
