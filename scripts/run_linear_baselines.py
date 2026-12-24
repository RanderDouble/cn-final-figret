#!/usr/bin/env python3
"""Run the reproducible FIGRET linear baselines."""

import argparse
import os
import sys
from types import SimpleNamespace


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGRET_ROOT = os.path.join(PROJECT_ROOT, 'figret')
LINEAR_DIR = os.path.join(FIGRET_ROOT, 'benchmarks', 'linear')
sys.path.insert(0, FIGRET_ROOT)
sys.path.insert(0, LINEAR_DIR)

from benchmarks.linear.oblivious_algorithm_run import benchmark as run_oblivious
from benchmarks.linear.predict_algorithm_run import benchmark as run_predict
from benchmarks.linear.window_algorithm_run import benchmark as run_window


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--topo', nargs='+',
        choices=['Facebook_pod_a', 'Facebook_pod_b', 'GEANT'],
        default=['Facebook_pod_a', 'Facebook_pod_b', 'GEANT'],
    )
    parser.add_argument(
        '--algo', nargs='+',
        choices=['Jupiter', 'oblivious', 'COPE', 'predict'],
        default=['Jupiter', 'oblivious', 'COPE', 'predict'],
    )
    parser.add_argument('--solver-backend', choices=['highs', 'gurobi'], default='highs')
    parser.add_argument('--hist-len', type=int, default=12)
    parser.add_argument('--spread', type=float, default=0.5)
    parser.add_argument('--beta', type=float, default=1.5)
    parser.add_argument('--budget', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ['FIGRET_LINEAR_SOLVER'] = args.solver_backend
    runners = {
        'Jupiter': run_window,
        'oblivious': run_oblivious,
        'COPE': run_oblivious,
        'predict': run_predict,
    }
    original_directory = os.getcwd()
    os.chdir(LINEAR_DIR)
    try:
        for topo in args.topo:
            for algo in args.algo:
                props = SimpleNamespace(
                    topo_name=topo,
                    paths_file='tunnels.txt',
                    path_num=3,
                    hist_len=args.hist_len,
                    TE_solver=algo,
                    spread=args.spread,
                    beta=args.beta,
                    budget=args.budget,
                )
                print(f'Running {topo} {algo} with {args.solver_backend}', flush=True)
                runners[algo](props)
    finally:
        os.chdir(original_directory)


if __name__ == '__main__':
    main()
