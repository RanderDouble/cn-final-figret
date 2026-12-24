#!/usr/bin/env python3
"""Train and evaluate the FIGRET baseline for the bundled topologies."""

import argparse
import json
import os
import subprocess
import sys


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIGRET_DIR = os.path.join(PROJECT_DIR, 'figret')
DEFAULT_TOPOS = ('Facebook_pod_a', 'Facebook_pod_b', 'GEANT')


def run_figret(topo, mode, args):
    command = [
        sys.executable,
        'figret.py',
        '--topo_name', topo,
        '--mode', mode,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--alpha', str(args.alpha),
        '--num_layer', str(args.num_layer),
        '--hist_len', str(args.hist_len),
    ]
    if args.opt_name:
        command += ['--opt_name', args.opt_name]
    subprocess.run(command, cwd=FIGRET_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topos', nargs='+', default=list(DEFAULT_TOPOS), choices=DEFAULT_TOPOS)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--alpha', type=float, default=0.03)
    parser.add_argument('--num_layer', type=int, default=3)
    parser.add_argument('--hist_len', type=int, default=12)
    parser.add_argument('--opt_name', type=str, default='')
    args = parser.parse_args()

    algo_name = args.opt_name if args.opt_name else 'figret'
    for topo in args.topos:
        run_figret(topo, 'train', args)
        run_figret(topo, 'test', args)

    for topo in args.topos:
        summary_path = os.path.join(PROJECT_DIR, 'results', 'figret', topo, f'{algo_name}_summary.json')
        with open(summary_path) as f:
            summary = json.load(f)
        print(json.dumps(summary, sort_keys=True))


if __name__ == '__main__':
    main()
