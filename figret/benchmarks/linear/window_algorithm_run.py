import os
import time
from tqdm import tqdm
import sys
sys.path.append(os.path.join('..','..'))
from src.utils import print_to_txt
from src.config import RESULT_DIR

from linear_src.linear_env import LinearEnv
from linear_src.linear_window_algorithm import Jupiter
from linear_src.utils import Get_edge_to_path

from linear_helper import parse_args, write_linear_metrics

def benchmark(props):
    env = LinearEnv(props)
    candidate_path = env.pij
    edge_to_path = Get_edge_to_path(env.G, candidate_path)
    if props.TE_solver == 'Jupiter':
        algorithm = Jupiter(props, env.G, candidate_path, edge_to_path)

    dm_list = env.simulator.test_hist.tms
    opt_list = env.simulator.test_hist.opts
    result_list = []
    metric_rows = []
    total_solve_time_s = 0.0
    result_save_path = os.path.join(RESULT_DIR, props.topo_name, props.TE_solver, 'result.txt')
    for index in tqdm(range(len(dm_list)-props.hist_len)):
        demands = dm_list[index:index+props.hist_len]
        start = time.perf_counter()
        _, path_routing_weight = algorithm.solve_traffic_engineering(demands)
        decision_time_s = time.perf_counter() - start
        total_solve_time_s += decision_time_s
        mlu = algorithm.routing.Get_MLU(path_routing_weight, dm_list[index+props.hist_len])
        opt_mlu = float(opt_list[index+props.hist_len])
        normalized_mlu = mlu / opt_mlu
        result_list.append(normalized_mlu)
        metric_rows.append({
            'step': index,
            'opt_mlu': opt_mlu,
            'mlu': float(mlu),
            'normalized_mlu': float(normalized_mlu),
            'decision_time_ms': decision_time_s * 1000.0,
        })
    print_to_txt(result_list, result_save_path)
    return write_linear_metrics(
        props.topo_name, props.TE_solver, metric_rows,
        algorithm.routing.solver_backend, total_solve_time_s,
    )

if __name__ == '__main__':
    props = parse_args(sys.argv[1:])
    benchmark(props)
