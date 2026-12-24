import argparse
import csv
import json
import os

import numpy as np

def add_default_args(parser):

    parser.add_argument('--topo_name', type=str, default = 'Facebook_tor_a')
    parser.add_argument('--paths_file', type=str, default = 'tunnels.txt')
    parser.add_argument('--path_num', type=int, default=3)
    
    parser.add_argument('--hist_len', type=int, default = 12)

    parser.add_argument('--TE_solver', type=str, default = 'Jupiter')

    # Jupiter
    parser.add_argument('--spread', type=float, default = 0.5)

    # COPE
    parser.add_argument('--beta', type=float, default = 1.5)
    parser.add_argument('--budget', action='store_true', default=False)

    return parser

def parse_args(args):
    parser = argparse.ArgumentParser()
    parser = add_default_args(parser)
    
    return parser.parse_args(args)


def write_linear_metrics(topo, algo, rows, solver_backend, total_solve_time_s):
    """Write the common CSV and summary format used by all linear baselines."""
    result_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'linear')
    )
    output_dir = os.path.join(result_root, topo)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f'{algo}_metrics.csv')
    fields = ['step', 'opt_mlu', 'mlu', 'normalized_mlu', 'decision_time_ms']
    with open(csv_path, 'w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    normalized = np.asarray([row['normalized_mlu'] for row in rows], dtype=float)
    summary = {
        'topo': topo,
        'algo': algo,
        'solver_backend': solver_backend,
        'num_steps': len(rows),
        'mean_norm_mlu': float(np.mean(normalized)),
        'p50_norm_mlu': float(np.percentile(normalized, 50)),
        'p95_norm_mlu': float(np.percentile(normalized, 95)),
        'p99_norm_mlu': float(np.percentile(normalized, 99)),
        'max_norm_mlu': float(np.max(normalized)),
        'avg_decision_time_ms': float(
            np.mean([row['decision_time_ms'] for row in rows])
        ),
        'total_solve_time_s': float(total_solve_time_s),
    }
    summary_path = os.path.join(output_dir, f'{algo}_summary.json')
    with open(summary_path, 'w') as output:
        json.dump(summary, output, indent=2)
    return summary
