#!/usr/bin/env python3
"""Evaluate Paper Section 5.5 (Fig. 8): path sensitivity vs. traffic variance."""

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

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
from linear_src.utils import Get_edge_to_path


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
    model = model.to(device).eval()
    return model


def get_neural_split_ratios(model, figret_obj, dataset, step_indices, device):
    """Return average split ratio vector across selected test steps, shape (num_paths,)."""
    ratios_sum = np.zeros(figret_obj.env.num_paths, dtype=np.float64)
    ctp = figret_obj.commodities_to_paths
    ctp_t = ctp.transpose(0, 1)
    with torch.no_grad():
        for idx in step_indices:
            x, _ = dataset[idx]
            inp = torch.tensor(x, dtype=torch.float64, device=device).unsqueeze(0)
            y_pred = model(inp) + 1e-16
            pw = y_pred.transpose(0, 1)
            total = ctp.matmul(pw)
            inv_total = ctp_t.matmul(1.0 / total)
            sr = pw.mul(inv_total).squeeze(1).cpu().numpy()
            ratios_sum += sr
    return ratios_sum / len(step_indices)


def get_path_metadata(env):
    """Return per-path (sd_idx, src, dst, k, bottleneck_cap, norm_cap)."""
    min_cap = min(env.capacity)
    rows = []
    sd_idx = 0
    for src in range(env.num_nodes):
        for dst in range(env.num_nodes):
            if src == dst:
                continue
            for k, edge_list in enumerate(env.pij[(src, dst)]):
                cap = min(env.capacity[env.edges_map[e]] for e in edge_list)
                rows.append((sd_idx, src, dst, k, float(cap), float(cap / min_cap)))
            sd_idx += 1
    return rows


def evaluate_topo(topo, jupiter_steps, device):
    f_props = figret_parse_args(['--topo_name', topo, '--mode', 'test', '--hist_len', '12'])
    f_env = FigretEnv(f_props)
    figret_obj = Figret(f_props, f_env, device)
    test_ds = FigretDataset(f_props, f_env, 'test')
    all_indices = np.arange(len(test_ds))

    # Normalized training variance per SD pair (matches Paper §5.5 Fig. 8)
    train_tms = np.asarray(f_env.simulator.train_hist.tms, dtype=np.float64)
    sd_var = np.var(train_tms, axis=0)
    sd_std = np.std(train_tms, axis=0)
    max_var = float(np.max(sd_var)) if float(np.max(sd_var)) > 0 else 1.0
    norm_var = sd_var / max_var

    path_meta = get_path_metadata(f_env)
    results_ratios = {}

    # 1. FIGRET & DOTE (full test set)
    for algo, opt_name in (('figret', ''), ('dote', 'dote')):
        model_path = (
            os.path.join(MODEL_DIR, f'{topo}_{opt_name}.pt')
            if opt_name else os.path.join(MODEL_DIR, f'{topo}.pt')
        )
        if not os.path.exists(model_path):
            continue
        model = load_neural_model(topo, opt_name, f_env, f_props, device)
        results_ratios[algo] = get_neural_split_ratios(model, figret_obj, test_ds, all_indices, device)

    # 2. Jupiter (uniformly sampled steps for fast LP)
    l_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'Jupiter', '--hist_len', '12'])
    l_env = LinearEnv(l_props)
    edge_to_path = Get_edge_to_path(l_env.G, l_env.pij)
    jupiter = Jupiter(l_props, l_env.G, l_env.pij, edge_to_path)
    dm_list = l_env.simulator.test_hist.tms
    n_test = len(dm_list) - l_props.hist_len
    step_count = min(jupiter_steps, n_test) if jupiter_steps > 0 else n_test
    j_indices = np.linspace(0, n_test - 1, step_count, dtype=int)
    jup_sum = np.zeros(len(path_meta), dtype=np.float64)
    for idx in j_indices:
        demands = dm_list[idx:idx + l_props.hist_len]
        _, weights = jupiter.solve_traffic_engineering(demands)
        for p_idx, (_, src, dst, k, _, _) in enumerate(path_meta):
            jup_sum[p_idx] += weights[f'w_{src}_{dst}_{k}']
    results_ratios['Jupiter'] = jup_sum / len(j_indices)

    # 3. Oblivious (static single solve)
    ob_props = linear_parse_args(['--topo_name', topo, '--TE_solver', 'oblivious', '--hist_len', '12'])
    ob_algo = oblivious(ob_props, l_env.G, l_env.pij, edge_to_path, l_env.simulator.train_hist.tms)
    _, ob_weights = ob_algo.solve_traffic_engineering()
    results_ratios['oblivious'] = np.array(
        [ob_weights[f'w_{src}_{dst}_{k}'] for _, src, dst, k, _, _ in path_meta],
        dtype=np.float64,
    )

    out_dir = os.path.join(PROJECT_DIR, 'results', 'eval_sensitivity', topo)
    os.makedirs(out_dir, exist_ok=True)

    # Write per-path points CSV (ready for Fig. 8 scatter plots)
    csv_path = os.path.join(out_dir, 'sensitivity_points.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'algo', 'sd_idx', 'src', 'dst', 'path_k',
            'traffic_var', 'norm_var', 'traffic_std',
            'avg_split_ratio', 'norm_path_cap', 'avg_path_sensitivity',
        ])
        for algo, sr_vec in results_ratios.items():
            for p_idx, (sd_idx, src, dst, k, _, norm_cap) in enumerate(path_meta):
                r_p = float(sr_vec[p_idx])
                sens = r_p / norm_cap
                writer.writerow([
                    algo, sd_idx, src, dst, k,
                    float(sd_var[sd_idx]), float(norm_var[sd_idx]), float(sd_std[sd_idx]),
                    r_p, norm_cap, sens,
                ])

    # Compute SD-level summary statistics & Spearman correlation
    num_sd = f_env.num_nodes * (f_env.num_nodes - 1)
    summary = {'topo': topo, 'num_sd_pairs': num_sd, 'num_paths': len(path_meta), 'algorithms': {}}
    for algo, sr_vec in results_ratios.items():
        sd_max_r = np.zeros(num_sd, dtype=np.float64)
        sd_max_s = np.zeros(num_sd, dtype=np.float64)
        for p_idx, (sd_idx, _, _, _, _, norm_cap) in enumerate(path_meta):
            r_p = float(sr_vec[p_idx])
            sd_max_r[sd_idx] = max(sd_max_r[sd_idx], r_p)
            sd_max_s[sd_idx] = max(sd_max_s[sd_idx], r_p / norm_cap)

        rho_r, p_r = spearmanr(norm_var, sd_max_r)
        rho_s, p_s = spearmanr(norm_var, sd_max_s)
        # Split SD pairs into bottom 50% (stable) vs top 25% (bursty) by variance
        q50 = np.percentile(norm_var, 50)
        q75 = np.percentile(norm_var, 75)
        stable_mask = norm_var <= q50
        bursty_mask = norm_var >= q75

        summary['algorithms'][algo] = {
            'spearman_var_vs_max_ratio': None if np.isnan(rho_r) else float(rho_r),
            'spearman_var_vs_max_sensitivity': None if np.isnan(rho_s) else float(rho_s),
            'p_value_ratio': None if np.isnan(p_r) else float(p_r),
            'p_value_sensitivity': None if np.isnan(p_s) else float(p_s),
            'mean_max_ratio_all': float(np.mean(sd_max_r)),
            'mean_max_ratio_stable_bottom50': float(np.mean(sd_max_r[stable_mask])),
            'mean_max_ratio_bursty_top25': float(np.mean(sd_max_r[bursty_mask])),
            'mean_max_sens_all': float(np.mean(sd_max_s)),
            'mean_max_sens_stable_bottom50': float(np.mean(sd_max_s[stable_mask])),
            'mean_max_sens_bursty_top25': float(np.mean(sd_max_s[bursty_mask])),
            'global_max_path_sensitivity': float(np.max(sd_max_s)),
        }

    with open(os.path.join(out_dir, 'sensitivity_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topos', nargs='+', default=['Facebook_pod_a', 'Facebook_pod_b', 'GEANT'])
    parser.add_argument('--jupiter-steps', type=int, default=200)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for topo in args.topos:
        res = evaluate_topo(topo, args.jupiter_steps, device)
        print(f'=== Sensitivity Analysis: {topo} ===')
        for algo, st in res['algorithms'].items():
            print(
                f"  {algo:<10} rho(var,max_r)={st['spearman_var_vs_max_ratio']!s:<8} "
                f"stable_max_r={st['mean_max_ratio_stable_bottom50']:.4f} "
                f"bursty_max_r={st['mean_max_ratio_bursty_top25']:.4f} "
                f"stable_sens={st['mean_max_sens_stable_bottom50']:.4f} "
                f"bursty_sens={st['mean_max_sens_bursty_top25']:.4f}"
            )


if __name__ == '__main__':
    main()
