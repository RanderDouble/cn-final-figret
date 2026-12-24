#!/usr/bin/env python3
"""Evaluate Paper Section 5.4 (Tables 3 & 5): traffic fluctuation and worst-case variance reversal."""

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
from linear_src.linear_oblivious_algorithm import oblivious, COPE
from linear_src.utils import Get_edge_to_path


FACTORS = (0.2, 0.5, 1.0, 2.0)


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


def build_od_index(num_nodes):
    return [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j]


def flat_offdiag_to_full(vec, num_nodes):
    mat = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    idx = 0
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                mat[i, j] = vec[idx]
                idx += 1
    return mat.flatten()


def full_to_offdiag(vec_full, num_nodes):
    mat = np.asarray(vec_full, dtype=np.float64).reshape(num_nodes, num_nodes)
    mask = ~np.eye(num_nodes, dtype=bool)
    return mat[mask]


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


def summarize_norm(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(np.mean(arr)),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'max': float(np.max(arr)),
    }


def evaluate_topo(topo, num_steps, seed, include_cope, device):
    rng = np.random.default_rng(seed)

    # Neural env (normalized TMs/capacities) & Linear env (raw TMs/capacities — MLU ratio is scale-invariant)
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
    opt_list = l_env.simulator.test_hist.opts
    n_test = len(dm_list) - l_props.hist_len
    actual_steps = min(num_steps, n_test) if num_steps > 0 else n_test
    sample_indices = np.linspace(0, n_test - 1, actual_steps, dtype=int)

    # Training std (in raw linear units, matching dm_list)
    train_offdiag = np.vstack([full_to_offdiag(tm, num_nodes) for tm in l_env.simulator.train_hist.tms])
    train_std = np.std(train_offdiag, axis=0)
    # Reversed std for Paper Table 5 worst-case test:
    # Pair smallest historical std with largest perturbation std and vice versa
    order = np.argsort(train_std)
    reversed_std = np.empty_like(train_std)
    reversed_std[order] = train_std[order[::-1]]

    # Precompute routing weights ONCE per sampled test step (since burst arrives at D_t after R_t is set)
    step_weights = {algo: [] for algo in ('figret', 'dote', 'Jupiter', 'oblivious')}
    if include_cope and topo != 'GEANT':
        step_weights['COPE'] = []

    figret_model = load_neural_model(topo, '', f_env, f_props, device)
    dote_model = load_neural_model(topo, 'dote', f_env, f_props, device)

    ob_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'oblivious', '--hist_len', '12'])
    _, ob_w = oblivious(ob_props, l_env.G, l_env.pij, edge_to_path, l_env.simulator.train_hist.tms).solve_traffic_engineering()

    cope_w = None
    if 'COPE' in step_weights:
        cope_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'COPE', '--hist_len', '12'])
        _, cope_w = COPE(cope_props, l_env.G, l_env.pij, edge_to_path, l_env.simulator.train_hist.tms).solve_traffic_engineering()

    clean_dms = []
    clean_opts = []
    for idx in sample_indices:
        x, _ = test_ds[int(idx)]
        step_weights['figret'].append(neural_weights_dict(figret_model, figret_obj, x, device, path_keys))
        step_weights['dote'].append(neural_weights_dict(dote_model, figret_obj, x, device, path_keys))
        _, jup_w = jupiter.solve_traffic_engineering(dm_list[int(idx):int(idx) + l_props.hist_len])
        step_weights['Jupiter'].append(jup_w)
        step_weights['oblivious'].append(ob_w)
        if cope_w is not None:
            step_weights['COPE'].append(cope_w)
        clean_dms.append(full_to_offdiag(dm_list[int(idx) + l_props.hist_len], num_nodes))
        clean_opts.append(float(opt_list[int(idx) + l_props.hist_len]))

    clean_dms = np.asarray(clean_dms, dtype=np.float64)

    # Clean baseline stats on the exact same sampled indices
    clean_stats = {}
    for algo, w_list in step_weights.items():
        vals = [
            routing.Get_MLU(w_list[i], flat_offdiag_to_full(clean_dms[i], num_nodes)) / clean_opts[i]
            for i in range(actual_steps)
        ]
        clean_stats[algo] = summarize_norm(vals)

    # Standard normal base draws (fixed across algorithms for fair paired comparison)
    z_base = rng.standard_normal(size=clean_dms.shape)

    scenarios = {
        'fluctuation_table3': train_std,
        'worst_case_reversal_table5': reversed_std,
    }
    output = {
        'topo': topo,
        'num_sampled_steps': actual_steps,
        'seed': seed,
        'clean': clean_stats,
        'scenarios': {},
    }
    csv_rows = []

    for scen_name, std_vec in scenarios.items():
        output['scenarios'][scen_name] = {}
        for factor in FACTORS:
            pert_dms = np.clip(clean_dms + factor * z_base * std_vec[None, :], 0.0, None)
            pert_opts = np.empty(actual_steps, dtype=np.float64)
            for i in range(actual_steps):
                full_dm = flat_offdiag_to_full(pert_dms[i], num_nodes)
                opt_val, _ = routing.MLU_traffic_engineering([full_dm])
                pert_opts[i] = max(float(opt_val), 1e-12)

            factor_key = str(factor)
            output['scenarios'][scen_name][factor_key] = {}
            for algo, w_list in step_weights.items():
                vals = [
                    routing.Get_MLU(w_list[i], flat_offdiag_to_full(pert_dms[i], num_nodes)) / pert_opts[i]
                    for i in range(actual_steps)
                ]
                st = summarize_norm(vals)
                c = clean_stats[algo]
                st['mean_decline_pct'] = float((st['mean'] - c['mean']) / c['mean'] * 100.0)
                st['p90_decline_pct'] = float((st['p90'] - c['p90']) / c['p90'] * 100.0)
                st['p95_decline_pct'] = float((st['p95'] - c['p95']) / c['p95'] * 100.0)
                output['scenarios'][scen_name][factor_key][algo] = st
                csv_rows.append([
                    topo, scen_name, factor, algo,
                    st['mean'], st['p90'], st['p95'], st['p99'], st['max'],
                    st['mean_decline_pct'], st['p90_decline_pct'],
                ])

    out_dir = os.path.join(PROJECT_DIR, 'results', 'eval_robustness', topo)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'demand_robustness_summary.json'), 'w') as f:
        json.dump(output, f, indent=2)
    with open(os.path.join(out_dir, 'demand_robustness.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'topo', 'scenario', 'factor', 'algo',
            'mean_norm_mlu', 'p90_norm_mlu', 'p95_norm_mlu', 'p99_norm_mlu', 'max_norm_mlu',
            'mean_decline_pct', 'p90_decline_pct',
        ])
        writer.writerows(csv_rows)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topos', nargs='+', default=['Facebook_pod_a', 'Facebook_pod_b', 'GEANT'])
    parser.add_argument('--num-steps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-cope', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for topo in args.topos:
        res = evaluate_topo(topo, args.num_steps, args.seed, not args.no_cope, device)
        print(f'=== Demand Robustness: {topo} (steps={res["num_sampled_steps"]}) ===')
        for scen in ('fluctuation_table3', 'worst_case_reversal_table5'):
            print(f'  [{scen}] factor=2.0:')
            for algo, st in res['scenarios'][scen]['2.0'].items():
                print(
                    f"    {algo:<10} mean={st['mean']:.4f} ({st['mean_decline_pct']:+6.2f}%) "
                    f"p90={st['p90']:.4f} ({st['p90_decline_pct']:+6.2f}%) max={st['max']:.4f}"
                )


if __name__ == '__main__':
    main()
