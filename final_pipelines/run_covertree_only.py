import os
import sys
import subprocess
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser(description="Run only the CoverTree (shared_covertreeDT) pipeline on all datasets")
    ap.add_argument('--iters', '-n', type=int, default=10, help='Number of iterations')
    args = ap.parse_args()

    script1 = os.path.join(HERE, 'run_paper18_gclm.py')
    script2 = os.path.join(HERE, 'run_adbench10.py')

    print("=" * 60)
    print(f"Running CoverTree on Group 1 (18 Datasets) - {args.iters} Iters")
    print("=" * 60)
    cmd1 = [sys.executable, script1, '--iters', str(args.iters), '--covertree-only']
    subprocess.run(cmd1, check=True)

    print("\n" + "=" * 60)
    print(f"Running CoverTree on Group 2 (ADBench + Bryce) - {args.iters} Iters")
    print("=" * 60)
    cmd2 = [sys.executable, script2, '--iters', str(args.iters), '--covertree-only']
    subprocess.run(cmd2, check=True)

    print("\nAll CoverTree benchmarks completed successfully.")

if __name__ == '__main__':
    main()
