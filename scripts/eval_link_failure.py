#!/usr/bin/env python3
"""Evaluate Paper Section 4.5 & 5.3 (Fig. 7): random link failures (1, 2, 3 failed links)."""

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
import torch

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIGRET_DIR = os.path.join(PROJECT_DIR, 'figret')
LINEAR_DIR = os.path.join(FIGRET_DIR, 'benchmarks', 'linear')
sys.path.insert(0, FIGRET_DIR)
sys.path.insert(0, LINEAR_DIR)

from figret_helper import parse_args as figret_parse_args
from src.config import MODEL_DIR
from src.figret_env import FigretEnv
from src.figret_model import Figret, FigretDataset
from src.figret_net import FigretNetWork
from linear_helper import parse_args as linear_parse_args
from linear_src.linear_env import LinearEnv
from linear_src.linear_window_algorithm import Jupiter
from linear_src.linear_oblivious_algorithm import oblivious
from linear_src.utils import Get_edge_to_path, Get_peak_demand


def load_neural_model(topo, opt_name, env, props, device):
    model_path = (
        os.path.join(MODEL_DIR, f'{topo}_{opt_name}.pt')
        if opt_name else os.path.join(MODEL_DIR, f'{topo}.pt')
    )
    model = FigretNetWork(
        props.hist_len * env.num_nodes * (env.num_nodes - 1),
        env.num_paths,
        props.num_layer,
    ).double()
    try:
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
    except (RuntimeError, ValueError, pickle.UnpicklingError):
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    else:
        model = ckpt
    return model.to(device).eval()


def neural_weights_dict(model, figret_obj, x, device, path_keys):
    ctp = figret_obj.commodities_to_paths
    ctp_t = ctp.transpose(0, 1)
    with torch.no_grad():
        inp = torch.tensor(x, dtype=torch.float64, device=device).unsqueeze(0)
        y_pred = model(inp) + 1e-16
        pw = y_pred.transpose(0, 1)
        total = ctp.matmul(pw)
        inv_total = ctp_t.matmul(1.0 / total)
        sr = pw.mul(inv_total).squeeze(1).cpu().numpy()
    return {k: float(sr[i]) for i, k in enumerate(path_keys)}


def failed_paths_set(routing, failed_edge_ids):
    failed = set()
    for eid in failed_edge_ids:
        edge = routing.edge_list[eid]
        for (src, dst, k) in routing.edge_to_path[edge]:
            failed.add((src, dst, k))
    return failed


def is_failure_set_survivable(routing, failed_edge_ids):
    """Every SD pair must retain at least 1 surviving candidate path."""
    failed = failed_paths_set(routing, failed_edge_ids)
    for src, dst in routing.od_list:
        k_count = len(routing.candidate_path[(src, dst)])
        if all((src, dst, k) in failed for k in range(k_count)):
            return False
    return True


def sample_valid_failure_sets(routing, k_fail, num_sets, rng):
    edge_count = len(routing.edge_list)
    valid = []
    seen = set()
    attempts = 0
    max_attempts = max(2000, num_sets * 200)
    while len(valid) < num_sets and attempts < max_attempts:
        attempts += 1
        cand = tuple(sorted(rng.choice(edge_count, size=k_fail, replace=False).tolist()))
        if cand in seen:
            continue
        seen.add(cand)
        if is_failure_set_survivable(routing, cand):
            valid.append(list(cand))
    return valid


def reroute_proportional(weights, routing, failed_edge_ids):
    """Paper Section 4.5 proportional rerouting on surviving candidate paths."""
    failed = failed_paths_set(routing, failed_edge_ids)
    rerouted = {}
    for src, dst in routing.od_list:
        k_count = len(routing.candidate_path[(src, dst)])
        alive = [k for k in range(k_count) if (src, dst, k) not in failed]
        for k in range(k_count):
            if (src, dst, k) in failed:
                rerouted[f'w_{src}_{dst}_{k}'] = 0.0
        alive_sum = sum(weights[f'w_{src}_{dst}_{k}'] for k in alive)
        if alive_sum > 1e-12:
            for k in alive:
                rerouted[f'w_{src}_{dst}_{k}'] = weights[f'w_{src}_{dst}_{k}'] / alive_sum
        else:
            uniform = 1.0 / len(alive)
            for k in alive:
                rerouted[f'w_{src}_{dst}_{k}'] = uniform
    return rerouted


def oracle_mlu_under_failure(routing, demand, failed_edge_ids):
    """Failure-aware Oracle OPT (exact LP minimizing MLU with failed paths forced to 0)."""
    matrix = np.asarray(demand, dtype=np.float64).reshape(
        len(routing.node_list), len(routing.node_list)
    )
    failed = failed_paths_set(routing, failed_edge_ids)
    nvars = len(routing.path_keys) + 1
    mlu_index = len(routing.path_keys)
    eq_rows, eq_rhs, ub_rows, ub_rhs = [], [], [], []

    for src, dst in routing.od_list:
        eq_rows.append({
            routing.path_index[(src, dst, k)]: 1.0
            for k in range(len(routing.candidate_path[(src, dst)]))
        })
        eq_rhs.append(1.0)

    for edge in routing.edge_list:
        row = {
            routing.path_index[(src, dst, k)]: float(matrix[src, dst])
            for src, dst, k in routing.edge_to_path[edge]
        }
        row[mlu_index] = -float(routing.topology.edges[edge]['capacity'])
        ub_rows.append(row)
        ub_rhs.append(0.0)

    bounds = [
        (0.0, 0.0) if (src, dst, k) in failed else (0.0, 1.0)
        for src, dst, k in routing.path_keys
    ]
    bounds.append((0.0, None))
    objective = [0.0] * nvars
    objective[mlu_index] = 1.0
    val, _ = routing._solve_lp(objective, bounds, eq_rows, eq_rhs, ub_rows, ub_rhs)
    return float(val)


def summarize(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {
        'count': int(len(arr)),
        'mean': float(np.mean(arr)),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'max': float(np.max(arr)),
    }


def evaluate_topo(topo, num_steps, num_failure_sets, seed, device):
    rng = np.random.default_rng(seed)

    f_props = figret_parse_args(['--topo_name', topo, '--mode', 'test', '--hist_len', '12'])
    f_env = FigretEnv(f_props)
    figret_obj = Figret(f_props, f_env, device)
    test_ds = FigretDataset(f_props, f_env, 'test')

    l_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'Jupiter', '--hist_len', '12'])
    l_env = LinearEnv(l_props)
    edge_to_path = Get_edge_to_path(l_env.G, l_env.pij)
    jupiter = Jupiter(l_props, l_env.G, l_env.pij, edge_to_path)
    routing = jupiter.routing

    num_nodes = l_env.num_nodes
    path_keys = [
        f'w_{src}_{dst}_{k}'
        for src in range(num_nodes)
        for dst in range(num_nodes)
        if src != dst
        for k in range(len(l_env.pij[(src, dst)]))
    ]

    dm_list = l_env.simulator.test_hist.tms
    n_test = len(dm_list) - l_props.hist_len
    actual_steps = min(num_steps, n_test) if num_steps > 0 else n_test
    sample_indices = np.linspace(0, n_test - 1, actual_steps, dtype=int)

    figret_model = load_neural_model(topo, '', f_env, f_props, device)
    dote_model = load_neural_model(topo, 'dote', f_env, f_props, device)

    ob_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'oblivious', '--hist_len', '12'])
    _, ob_w = oblivious(ob_props, l_env.G, l_env.pij, edge_to_path, l_env.simulator.train_hist.tms).solve_traffic_engineering()

    # Precompute nominal weights & peak demands per sampled step
    base_weights = {'figret': [], 'dote': [], 'Jupiter': [], 'oblivious': []}
    peak_demands = []
    true_demands = []
    for idx in sample_indices:
        x, _ = test_ds[int(idx)]
        base_weights['figret'].append(neural_weights_dict(figret_model, figret_obj, x, device, path_keys))
        base_weights['dote'].append(neural_weights_dict(dote_model, figret_obj, x, device, path_keys))
        hist_dms = dm_list[int(idx):int(idx) + l_props.hist_len]
        peak_dm = Get_peak_demand(hist_dms)
        peak_demands.append(peak_dm)
        _, jup_w = jupiter.solve_traffic_engineering(hist_dms)
        base_weights['Jupiter'].append(jup_w)
        base_weights['oblivious'].append(ob_w)
        true_demands.append(dm_list[int(idx) + l_props.hist_len])

    summary = {
        'topo': topo,
        'num_sampled_steps': actual_steps,
        'num_failure_sets_requested': num_failure_sets,
        'seed': seed,
        'failures': {},
    }
    csv_rows = []

    for k_fail in (1, 2, 3):
        f_sets = sample_valid_failure_sets(routing, k_fail, num_failure_sets, rng)
        if not f_sets:
            summary['failures'][str(k_fail)] = {'note': 'No survivable failure sets found'}
            continue

        algos = ('figret', 'dote', 'Jupiter', 'FA_Jupiter', 'oblivious')
        norm_scores = {a: [] for a in algos}
        fa_infeasible_count = 0

        for f_idx, f_edges in enumerate(f_sets):
            for s_i in range(actual_steps):
                dm = true_demands[s_i]
                opt_fail = oracle_mlu_under_failure(routing, dm, f_edges)
                if opt_fail <= 1e-12:
                    continue

                for algo in ('figret', 'dote', 'Jupiter', 'oblivious'):
                    rw = reroute_proportional(base_weights[algo][s_i], routing, f_edges)
                    mlu = routing.Get_MLU(rw, dm)
                    norm_val = mlu / opt_fail
                    norm_scores[algo].append(norm_val)

                # FA_Jupiter: fault-aware Des TE knowing failed links ahead of time
                try:
                    _, fa_w = routing.Spread_traffic_engineering_link_faliure(
                        peak_demands[s_i], l_props.spread, f_edges
                    )
                    fa_mlu = routing.Get_MLU(fa_w, dm)
                    norm_scores['FA_Jupiter'].append(fa_mlu / opt_fail)
                except RuntimeError:
                    fa_infeasible_count += 1

        k_summary = {'num_valid_failure_sets': len(f_sets), 'fa_jupiter_infeasible': fa_infeasible_count, 'algorithms': {}}
        for algo in algos:
            if norm_scores[algo]:
                st = summarize(norm_scores[algo])
                k_summary['algorithms'][algo] = st
                csv_rows.append([
                    topo, k_fail, algo, st['count'],
                    st['mean'], st['p50'], st['p90'], st['p95'], st['p99'], st['max'],
                ])
        summary['failures'][str(k_fail)] = k_summary

    out_dir = os.path.join(PROJECT_DIR, 'results', 'eval_failure', topo)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'link_failure_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, 'link_failure.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'topo', 'num_failures', 'algo', 'eval_pairs',
            'mean_norm_mlu', 'p50_norm_mlu', 'p90_norm_mlu', 'p95_norm_mlu', 'p99_norm_mlu', 'max_norm_mlu',
        ])
        writer.writerows(csv_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topos', nargs='+', default=['Facebook_pod_a', 'Facebook_pod_b', 'GEANT'])
    parser.add_argument('--num-steps', type=int, default=80)
    parser.add_argument('--num-failure-sets', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for topo in args.topos:
        res = evaluate_topo(topo, args.num_steps, args.num_failure_sets, args.seed, device)
        print(f'=== Link Failure Evaluation: {topo} ===')
        for k_str, k_res in res['failures'].items():
            if 'algorithms' not in k_res:
                print(f'  k={k_str}: {k_res.get("note")}')
                continue
            print(f'  k={k_str} (sets={k_res["num_valid_failure_sets"]}, fa_infeas={k_res["fa_jupiter_infeasible"]}):')
            for algo, st in k_res['algorithms'].items():
                print(
                    f"    {algo:<11} mean={st['mean']:.4f} p90={st['p90']:.4f} "
                    f"p95={st['p95']:.4f} max={st['max']:.4f}"
                )


if __name__ == '__main__':
    main()
