import os
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, issparse

try:
    import gurobipy as grb
except ImportError:
    grb = None


class Routing:
    def __init__(self, topology, candidate_path, edge_to_path, solver_backend=None):
        self.topology = topology
        self.candidate_path = candidate_path
        self.edge_to_path = edge_to_path
        self.solver_backend = (
            solver_backend or os.environ.get("FIGRET_LINEAR_SOLVER", "highs")
        ).lower()
        if self.solver_backend == "auto":
            self.solver_backend = "highs"
        if self.solver_backend not in {"highs", "gurobi"}:
            raise ValueError("FIGRET_LINEAR_SOLVER must be highs or gurobi")
        self.last_solve_time_s = 0.0
        self.last_solver_backend = self.solver_backend
        self.edge_list = list(self.topology.edges)
        self.node_list = list(self.topology.nodes)
        self.od_list = [
            (src, dst)
            for src in self.node_list
            for dst in self.node_list
            if src != dst
        ]
        self.path_keys = [
            (src, dst, k)
            for src, dst in self.od_list
            for k in range(len(self.candidate_path[(src, dst)]))
        ]
        self.path_index = {key: i for i, key in enumerate(self.path_keys)}
        self.path_capacity = self.Get_path_capacity()
        self._oblivious_ratio_cache = None

    @staticmethod
    def _sparse_rows(rows, nvars):
        if not rows:
            return csc_matrix((0, nvars), dtype=np.float64)
        data, row_ids, col_ids = [], [], []
        for row_id, row in enumerate(rows):
            for col_id, value in row.items():
                if value:
                    row_ids.append(row_id)
                    col_ids.append(col_id)
                    data.append(value)
        return csc_matrix((data, (row_ids, col_ids)), shape=(len(rows), nvars))

    def _solve_lp(self, objective, bounds, eq_rows, eq_rhs, ub_rows, ub_rhs):
        start = time.perf_counter()
        eq_matrix = eq_rows if issparse(eq_rows) else self._sparse_rows(eq_rows, len(objective))
        ub_matrix = ub_rows if issparse(ub_rows) else self._sparse_rows(ub_rows, len(objective))
        if self.solver_backend == "gurobi":
            if grb is None:
                raise RuntimeError("gurobipy is not installed")
            model = grb.Model("figret_linear")
            model.Params.OutputFlag = 0
            variables = [
                model.addVar(
                    lb=0 if lower is None else lower,
                    ub=grb.GRB.INFINITY if upper is None else upper,
                )
                for lower, upper in bounds
            ]
            eq_matrix = eq_matrix.tocsr()
            ub_matrix = ub_matrix.tocsr()
            for row_index, rhs in enumerate(eq_rhs):
                row = eq_matrix.getrow(row_index)
                model.addConstr(
                    grb.quicksum(value * variables[index] for index, value in zip(row.indices, row.data))
                    == rhs
                )
            for row_index, rhs in enumerate(ub_rhs):
                row = ub_matrix.getrow(row_index)
                model.addConstr(
                    grb.quicksum(value * variables[index] for index, value in zip(row.indices, row.data))
                    <= rhs
                )
            model.setObjective(
                grb.quicksum(value * variables[index] for index, value in enumerate(objective)),
                grb.GRB.MINIMIZE,
            )
            model.optimize()
            if model.status != grb.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi failed with status {model.status}")
            solution = np.asarray([variable.X for variable in variables], dtype=np.float64)
            value = float(model.ObjVal)
        else:
            result = linprog(
                np.asarray(objective, dtype=np.float64),
                A_ub=ub_matrix,
                b_ub=np.asarray(ub_rhs, dtype=np.float64),
                A_eq=eq_matrix,
                b_eq=np.asarray(eq_rhs, dtype=np.float64),
                bounds=bounds,
                method="highs",
            )
            if not result.success:
                raise RuntimeError(f"HiGHS failed: {result.message}")
            solution = np.asarray(result.x, dtype=np.float64)
            value = float(result.fun)
        self.last_solve_time_s = time.perf_counter() - start
        self.last_solver_backend = self.solver_backend
        return value, solution

    def _path_solution(self, solution):
        path_solution = {}
        for (src, dst, k), index in self.path_index.items():
            value = float(solution[index])
            if value < -1e-8:
                raise RuntimeError(f"solver returned a negative path weight {value}")
            path_solution[f"w_{src}_{dst}_{k}"] = max(0.0, value)
        return path_solution

    def _base_path_mlu_lp(self, demands):
        path_count = len(self.path_keys)
        mlu_index = path_count
        nvars = path_count + 1
        eq_rows, eq_rhs, ub_rows, ub_rhs = [], [], [], []
        for src, dst in self.od_list:
            eq_rows.append(
                {self.path_index[(src, dst, k)]: 1.0
                 for k in range(len(self.candidate_path[(src, dst)]))}
            )
            eq_rhs.append(1.0)
        for demand in demands:
            matrix = np.asarray(demand, dtype=np.float64).reshape(
                self.topology.number_of_nodes(), self.topology.number_of_nodes()
            )
            for edge in self.edge_list:
                row = {
                    self.path_index[(src, dst, k)]: float(matrix[src, dst])
                    for src, dst, k in self.edge_to_path[edge]
                }
                row[mlu_index] = -float(self.topology.edges[edge]["capacity"])
                ub_rows.append(row)
                ub_rhs.append(0.0)
        return nvars, mlu_index, eq_rows, eq_rhs, ub_rows, ub_rhs

    def MLU_traffic_engineering(self, demands):
        """Minimize MLU for a collection of demand matrices."""
        nvars, mlu_index, eq_rows, eq_rhs, ub_rows, ub_rhs = self._base_path_mlu_lp(demands)
        bounds = [(0.0, 1.0)] * (nvars - 1) + [(0.0, None)]
        objective = [0.0] * nvars
        objective[mlu_index] = 1.0
        value, solution = self._solve_lp(
            objective, bounds, eq_rows, eq_rhs, ub_rows, ub_rhs
        )
        return value, self._path_solution(solution)

    def Spread_traffic_engineering(self, demand, Spread):
        """Minimize MLU with the path-capacity spread constraint."""
        nvars, mlu_index, eq_rows, eq_rhs, ub_rows, ub_rhs = self._base_path_mlu_lp([demand])
        for src, dst in self.od_list:
            total_capacity = sum(
                self.path_capacity[(src, dst, k)]
                for k in range(len(self.candidate_path[(src, dst)]))
            )
            for k in range(len(self.candidate_path[(src, dst)])):
                ub_rows.append({
                    self.path_index[(src, dst, k)]: float(Spread * total_capacity)
                })
                ub_rhs.append(float(self.path_capacity[(src, dst, k)]))
        bounds = [(0.0, 1.0)] * (nvars - 1) + [(0.0, None)]
        objective = [0.0] * nvars
        objective[mlu_index] = 1.0
        value, solution = self._solve_lp(
            objective, bounds, eq_rows, eq_rhs, ub_rows, ub_rhs
        )
        return value, self._path_solution(solution)

    def _dual_indices(self):
        path_count = len(self.path_keys)
        edge_count = len(self.edge_list)
        node_count = len(self.node_list)
        next_index = path_count
        f_index = {
            (l, src, dst): next_index + l * len(self.od_list) + od
            for l in range(edge_count)
            for od, (src, dst) in enumerate(self.od_list)
        }
        next_index += edge_count * len(self.od_list)
        pi_index = {
            (l, e): next_index + l * edge_count + e
            for l in range(edge_count)
            for e in range(edge_count)
        }
        next_index += edge_count * edge_count
        p_index = {
            (src, dst, l): next_index + (src * node_count + dst) * edge_count + l
            for src in self.node_list
            for dst in self.node_list
            for l in range(edge_count)
        }
        next_index += node_count * node_count * edge_count
        return f_index, pi_index, p_index, next_index

    def _dual_lp(self, ratio_limit=None, predict_dms=None):
        path_count = len(self.path_keys)
        edge_count = len(self.edge_list)
        node_count = len(self.node_list)
        f_index, pi_index, p_index, ratio_index = self._dual_indices()
        nvars = ratio_index + 1
        mapping_entries = []
        for l, edge in enumerate(self.edge_list):
            paths_by_od = {}
            for src, dst, k in self.edge_to_path[edge]:
                paths_by_od.setdefault((src, dst), []).append(
                    self.path_index[(src, dst, k)]
                )
            mapping_entries.extend(
                (l, src, dst, path_indices)
                for (src, dst), path_indices in paths_by_od.items()
            )

        prediction_count = 0 if predict_dms is None else len(predict_dms)
        edge_path_nnz = sum(len(self.edge_to_path[edge]) for edge in self.edge_list)
        eq_row_count = len(self.od_list) + len(mapping_entries) + node_count * edge_count
        eq_nnz = (
            path_count
            + sum(1 + len(path_indices) for _, _, _, path_indices in mapping_entries)
            + node_count * edge_count
        )
        ratio_nnz_per_row = edge_count + (1 if ratio_limit is None else 0)
        ub_row_count = (
            edge_count
            + edge_count * len(self.od_list)
            + edge_count * node_count * edge_count
            + prediction_count * edge_count
        )
        ub_nnz = (
            edge_count * ratio_nnz_per_row
            + 2 * edge_count * len(self.od_list)
            + 3 * edge_count * node_count * edge_count
            + prediction_count * (edge_path_nnz + edge_count)
        )

        eq_row_ids = np.empty(eq_nnz, dtype=np.int32)
        eq_col_ids = np.empty(eq_nnz, dtype=np.int32)
        eq_data = np.empty(eq_nnz, dtype=np.float64)
        eq_rhs = np.empty(eq_row_count, dtype=np.float64)
        ub_row_ids = np.empty(ub_nnz, dtype=np.int32)
        ub_col_ids = np.empty(ub_nnz, dtype=np.int32)
        ub_data = np.empty(ub_nnz, dtype=np.float64)
        ub_rhs = np.empty(ub_row_count, dtype=np.float64)
        eq_pos = 0
        eq_row = 0
        for src, dst in self.od_list:
            for k in range(len(self.candidate_path[(src, dst)])):
                eq_row_ids[eq_pos] = eq_row
                eq_col_ids[eq_pos] = self.path_index[(src, dst, k)]
                eq_data[eq_pos] = 1.0
                eq_pos += 1
            eq_rhs[eq_row] = 1.0
            eq_row += 1
        for l, src, dst, path_indices in mapping_entries:
            eq_row_ids[eq_pos] = eq_row
            eq_col_ids[eq_pos] = f_index[(l, src, dst)]
            eq_data[eq_pos] = 1.0
            eq_pos += 1
            for path_index in path_indices:
                eq_row_ids[eq_pos] = eq_row
                eq_col_ids[eq_pos] = path_index
                eq_data[eq_pos] = -1.0
                eq_pos += 1
            eq_rhs[eq_row] = 0.0
            eq_row += 1
        for l in range(edge_count):
            for node in self.node_list:
                eq_row_ids[eq_pos] = eq_row
                eq_col_ids[eq_pos] = p_index[(node, node, l)]
                eq_data[eq_pos] = 1.0
                eq_pos += 1
                eq_rhs[eq_row] = 0.0
                eq_row += 1

        ub_pos = 0
        ub_row = 0
        for l in range(edge_count):
            for e, edge in enumerate(self.edge_list):
                ub_row_ids[ub_pos] = ub_row
                ub_col_ids[ub_pos] = pi_index[(l, e)]
                ub_data[ub_pos] = float(self.topology.edges[edge]["capacity"])
                ub_pos += 1
            if ratio_limit is None:
                ub_row_ids[ub_pos] = ub_row
                ub_col_ids[ub_pos] = ratio_index
                ub_data[ub_pos] = -1.0
                ub_pos += 1
            ub_rhs[ub_row] = 0.0 if ratio_limit is None else float(ratio_limit)
            ub_row += 1
        for l, edge in enumerate(self.edge_list):
            capacity = float(self.topology.edges[edge]["capacity"])
            for src, dst in self.od_list:
                ub_row_ids[ub_pos] = ub_row
                ub_col_ids[ub_pos] = f_index[(l, src, dst)]
                ub_data[ub_pos] = 1.0
                ub_pos += 1
                ub_row_ids[ub_pos] = ub_row
                ub_col_ids[ub_pos] = p_index[(src, dst, l)]
                ub_data[ub_pos] = -capacity
                ub_pos += 1
                ub_rhs[ub_row] = 0.0
                ub_row += 1
        for l in range(edge_count):
            for src in self.node_list:
                for e, edge in enumerate(self.edge_list):
                    ub_row_ids[ub_pos] = ub_row
                    ub_col_ids[ub_pos] = pi_index[(l, e)]
                    ub_data[ub_pos] = -1.0
                    ub_pos += 1
                    ub_row_ids[ub_pos] = ub_row
                    ub_col_ids[ub_pos] = p_index[(src, edge[0], l)]
                    ub_data[ub_pos] = -1.0
                    ub_pos += 1
                    ub_row_ids[ub_pos] = ub_row
                    ub_col_ids[ub_pos] = p_index[(src, edge[1], l)]
                    ub_data[ub_pos] = 1.0
                    ub_pos += 1
                    ub_rhs[ub_row] = 0.0
                    ub_row += 1
        if predict_dms is not None:
            for demand in predict_dms:
                matrix = np.asarray(demand, dtype=np.float64).reshape(node_count, node_count)
                for edge in self.edge_list:
                    for src, dst, k in self.edge_to_path[edge]:
                        ub_row_ids[ub_pos] = ub_row
                        ub_col_ids[ub_pos] = self.path_index[(src, dst, k)]
                        ub_data[ub_pos] = float(matrix[src, dst])
                        ub_pos += 1
                    ub_row_ids[ub_pos] = ub_row
                    ub_col_ids[ub_pos] = ratio_index
                    ub_data[ub_pos] = -float(self.topology.edges[edge]["capacity"])
                    ub_pos += 1
                    ub_rhs[ub_row] = 0.0
                    ub_row += 1
        if eq_pos != eq_nnz or eq_row != eq_row_count or ub_pos != ub_nnz or ub_row != ub_row_count:
            raise RuntimeError("dual LP sparse matrix size accounting failed")

        eq_matrix = csc_matrix(
            (eq_data, (eq_row_ids, eq_col_ids)), shape=(eq_row_count, nvars)
        )
        ub_matrix = csc_matrix(
            (ub_data, (ub_row_ids, ub_col_ids)), shape=(ub_row_count, nvars)
        )
        bounds = [(0.0, 1.0)] * path_count
        bounds += [(0.0, None)] * (nvars - path_count)
        objective = [0.0] * nvars
        objective[ratio_index] = 1.0
        return self._solve_lp(objective, bounds, eq_matrix, eq_rhs, ub_matrix, ub_rhs), ratio_index

    def dual_oblivious_traffic_engineering(self, demands):
        """Solve the dual oblivious routing LP with sparse constraints."""
        (value, solution), _ = self._dual_lp()
        self._oblivious_ratio_cache = (id(demands), value)
        return value, self._path_solution(solution)

    def dual_cope_traffic_engineering(self, demands, predict_dms, beta):
        """Solve COPE using the oblivious ratio as its capacity limit."""
        if self._oblivious_ratio_cache and self._oblivious_ratio_cache[0] == id(demands):
            oblivious_ratio = self._oblivious_ratio_cache[1]
        else:
            oblivious_ratio, _ = self.dual_oblivious_traffic_engineering(demands)
        penalty_ratio = float(beta) * oblivious_ratio
        matrices = [
            np.asarray(demand, dtype=np.float64).reshape(
                self.topology.number_of_nodes(), self.topology.number_of_nodes()
            )
            for demand in predict_dms
        ]
        (value, solution), _ = self._dual_lp(
            ratio_limit=penalty_ratio, predict_dms=matrices
        )
        return value, self._path_solution(solution)

    def Get_path_capacity(self):
        """Get the bottleneck capacity of every candidate path."""
        path_capacity = {}
        for src, dst in self.od_list:
            for index, path in enumerate(self.candidate_path[(src, dst)]):
                path_capacity[(src, dst, index)] = min(
                    self.topology.edges[(path[i], path[i + 1])]["capacity"]
                    for i in range(len(path) - 1)
                )
        return path_capacity

    def Get_MLU(self, path_weights, demand):
        """Compute the maximum link utilization for a demand matrix."""
        matrix = np.asarray(demand, dtype=np.float64).reshape(
            self.topology.number_of_nodes(), self.topology.number_of_nodes()
        )
        mlu = 0.0
        for edge in self.edge_list:
            edge_load = sum(
                path_weights[f"w_{src}_{dst}_{k}"] * matrix[src, dst]
                for src, dst, k in self.edge_to_path[edge]
            )
            mlu = max(mlu, edge_load / float(self.topology.edges[edge]["capacity"]))
        return mlu

    def Spread_traffic_engineering_link_faliure(self, demand, Spread, link_faliure_list):
        """Solve spread routing while disabling paths crossing failed links."""
        nvars, mlu_index, eq_rows, eq_rhs, ub_rows, ub_rhs = self._base_path_mlu_lp([demand])
        failed_ods = set()
        failed_paths = set()
        for edge_id in link_faliure_list:
            for src, dst, k in self.edge_to_path[self.edge_list[edge_id]]:
                failed_ods.add((src, dst))
                failed_paths.add((src, dst, k))
        for path in failed_paths:
            ub_rows.append({self.path_index[path]: 1.0})
            ub_rhs.append(0.0)
        for src, dst in self.od_list:
            if (src, dst) in failed_ods:
                continue
            total_capacity = sum(
                self.path_capacity[(src, dst, k)]
                for k in range(len(self.candidate_path[(src, dst)]))
            )
            for k in range(len(self.candidate_path[(src, dst)])):
                ub_rows.append({
                    self.path_index[(src, dst, k)]: float(Spread * total_capacity)
                })
                ub_rhs.append(float(self.path_capacity[(src, dst, k)]))
        bounds = [(0.0, 1.0)] * (nvars - 1) + [(0.0, None)]
        objective = [0.0] * nvars
        objective[mlu_index] = 1.0
        value, solution = self._solve_lp(
            objective, bounds, eq_rows, eq_rhs, ub_rows, ub_rhs
        )
        return value, self._path_solution(solution)
