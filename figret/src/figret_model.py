import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
import os
import csv
import json
import time

from .config import EXPORT_RESULT_DIR, RESULT_DIR, MODEL_DIR
from .utils import print_to_txt

class Figret():
    """Figret class for training and testing the model."""
    def __init__(self, props, env, device):
        """Initialize the Figret with the properties, environment, model and device.

        Args:
            props: arguments from the command line
            env: environment for the Figret
            model: model for the Figret
            device: GPU or CPU
        """
        self.props = props
        self.env = env
        self.device = device
        ctp_coo = env.commodities_to_paths.tocoo()
        self.commodities_to_paths = torch.sparse_coo_tensor(np.vstack((ctp_coo.row, ctp_coo.col)), \
                                               torch.DoubleTensor(ctp_coo.data), 
                                               torch.Size(ctp_coo.shape)).to(device) # shape: (num_commodities, num_paths)
        pte_coo = env.paths_to_edges.tocoo()
        self.paths_to_edges = torch.sparse_coo_tensor(np.vstack((pte_coo.row, pte_coo.col)), \
                                               torch.DoubleTensor(pte_coo.data), \
                                               torch.Size(pte_coo.shape)).to(device) # shape: (num_paths, num_edges)
        self.tm_hist_std = torch.tensor(env.simulator.get_tm_histories_std()).to(device) # shape: (num_nodes * (num_nodes - 1),)
        self.edges_capacity = torch.tensor(env.capacity).unsqueeze(1).to(device) # shape: (num_edges, 1)

    def loss(self, y_pred_batch, y_true_batch):
        """Compute the loss of the model.

        Args:
            y_pred: the split ratios for the candidate paths
            y_true: the true traffic demand and the optimal mlu
        """
        num_nodes = self.env.num_nodes
        losses = []
        loss_vals = []
        batch_size = y_pred_batch.shape[0]
        for i in range(batch_size):
            loss, loss_val, _, _, _ = self._sample_metrics(y_pred_batch[[i]], y_true_batch[[i]])
            losses.append(loss)
            loss_vals.append(loss_val)
        
        ret = sum(losses) / len(losses)
        ret_val = sum(loss_vals) / len(loss_vals)
        return ret, ret_val

    def _sample_metrics(self, y_pred, y_true):
        num_nodes = self.env.num_nodes
        opt = y_true[0][num_nodes * (num_nodes - 1)].item()
        y_true = torch.narrow(y_true, 1, 0, num_nodes * (num_nodes - 1))

        y_pred = y_pred + 1e-16
        paths_weight = torch.transpose(y_pred, 0, 1)
        commodity_total_weight = self.commodities_to_paths.matmul(paths_weight)
        paths_over_total = self.commodities_to_paths.transpose(0, 1).matmul(1.0 / commodity_total_weight)
        split_ratios = paths_weight.mul(paths_over_total)
        tmp_demand_on_paths = self.commodities_to_paths.transpose(0, 1).matmul(y_true.transpose(0, 1))
        demand_on_paths = tmp_demand_on_paths.mul(split_ratios)
        flow_on_edges = self.paths_to_edges.transpose(0, 1).matmul(demand_on_paths)
        congestion = flow_on_edges.divide(self.edges_capacity)
        max_cong = torch.max(congestion.flatten(), dim=0).values

        if self.env.constant_pathlen:
            max_sensitivity = torch.max(split_ratios.view(num_nodes * (num_nodes - 1), -1), dim=1).values
        else:
            split_ratios = torch.split(split_ratios, self.env.commodities_to_path_nums)
            max_sensitivity = torch.stack([torch.max(split_ratio) for split_ratio in split_ratios])
        weight_max_sensitivity = max_sensitivity.mul(self.tm_hist_std)
        sum_wm_sens = torch.sum(weight_max_sensitivity) / len(weight_max_sensitivity)

        loss = 1.0 - max_cong if max_cong.item() == 0.0 else \
            max_cong / max_cong.item() + self.props.alpha * sum_wm_sens / sum_wm_sens.item()
        normalized_mlu = 1.0 if opt == 0.0 else max_cong.item() / opt
        return loss, normalized_mlu, opt, max_cong.item(), normalized_mlu
        
    def train(self, train_dl, model, optimizer, device):
        """Train the model with the given data.
        
        Args:
            train_dl: the train data loader
            model: the model for training
            optimizer: the optimizer for the model
            device: GPU or CPU
        """
        model = model.to(device)
        model_save_path = os.path.join(MODEL_DIR, f'{self.props.topo_name}_{self.props.opt_name}.pt') \
                if self.props.opt_name else os.path.join(MODEL_DIR, f'{self.props.topo_name}.pt')
        os.makedirs(MODEL_DIR, exist_ok=True)
        model.train()
        train_start = time.perf_counter()
        for epoch in range(self.props.epochs):
            with tqdm(train_dl) as tepoch:
                for inputs, targets in tepoch:
                    tepoch.set_description(f"Epoch {epoch + 1}/{self.props.epochs}")
                    inputs, targets = inputs.to(device), targets.to(device)
                    preds = model(inputs)
                    loss, loss_val = self.loss(preds, targets)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    tepoch.set_postfix(loss_val=loss_val)
        total_train_time_s = time.perf_counter() - train_start
        torch.save({
            'format': 'figret_state_dict_v1',
            'state_dict': model.state_dict(),
            'total_train_time_s': total_train_time_s,
            'epochs': self.props.epochs,
            'batch_size': self.props.batch_size,
            'alpha': self.props.alpha,
        }, model_save_path)
        return total_train_time_s
    
    def test(self, test_dl, model, device, checkpoint=None):
        """Test the model with the given data.

        Args:
            test_dl: the test data loader
            model: the model for testing
            device: GPU or CPU
        """
        model = model.to(device)
        algo_name = self.props.opt_name if self.props.opt_name else 'figret'
        legacy_dir = self.props.opt_name if self.props.opt_name else 'Figret'
        result_save_path = os.path.join(RESULT_DIR, self.props.topo_name, legacy_dir, 'result.txt')
        export_dir = os.path.join(EXPORT_RESULT_DIR, self.props.topo_name)
        os.makedirs(os.path.dirname(result_save_path), exist_ok=True)
        os.makedirs(export_dir, exist_ok=True)
        model.eval()
        with torch.no_grad():
            if device.type == 'cuda':
                warmup_inputs, _ = next(iter(test_dl))
                warmup_inputs = warmup_inputs.to(device)
                for _ in range(3):
                    model(warmup_inputs)
                    torch.cuda.synchronize(device)
            with tqdm(test_dl) as tests:
                test_losses = []
                metrics = []
                for step, (inputs, targets) in enumerate(tests):
                    inputs, targets = inputs.to(device), targets.to(device)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    decision_start = time.perf_counter()
                    preds = model(inputs)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    decision_time_ms = (time.perf_counter() - decision_start) * 1000.0
                    _, loss_val, opt_mlu, mlu, normalized_mlu = self._sample_metrics(preds, targets)
                    test_losses.append(loss_val)
                    metrics.append((step, opt_mlu, mlu, normalized_mlu, decision_time_ms))
        
        print_to_txt(test_losses, result_save_path)
        with open(os.path.join(export_dir, f'{algo_name}_metrics.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('step', 'opt_mlu', 'mlu', 'normalized_mlu', 'decision_time_ms'))
            writer.writerows(metrics)

        normalized = np.asarray([row[3] for row in metrics], dtype=float)
        decision_times = np.asarray([row[4] for row in metrics], dtype=float)
        checkpoint = checkpoint or {}
        summary = {
            'topo': self.props.topo_name,
            'algo': algo_name,
            'solver_backend': 'torch',
            'num_steps': len(metrics),
            'mean_norm_mlu': float(np.mean(normalized)),
            'p50_norm_mlu': float(np.percentile(normalized, 50)),
            'p95_norm_mlu': float(np.percentile(normalized, 95)),
            'p99_norm_mlu': float(np.percentile(normalized, 99)),
            'max_norm_mlu': float(np.max(normalized)),
            'avg_decision_time_ms': float(np.mean(decision_times)),
            'total_solve_time_s': float(np.sum(decision_times) / 1000.0),
            'total_train_time_s': float(checkpoint.get('total_train_time_s', 0.0)),
            'epochs': int(checkpoint.get('epochs', self.props.epochs)),
            'batch_size': int(checkpoint.get('batch_size', self.props.batch_size)),
            'alpha': float(checkpoint.get('alpha', self.props.alpha)),
        }
        summary_path = os.path.join(export_dir, f'{algo_name}_summary.json')
        legacy_summary_path = os.path.join(export_dir, 'summary.json')
        if not self.props.opt_name and os.path.exists(legacy_summary_path):
            os.remove(legacy_summary_path)
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

class FigretDataset(Dataset):
    """Dataset for the FigretNetWork."""
    def __init__(self, props, env, mode):
        env.set_mode(mode)
        tms = env.simulator.cur_hist.tms
        opts = env.simulator.cur_hist.opts
        assert len(tms) == len(opts)
        tms = [np.asarray([tm]) for tm in tms]
        np_tms = np.vstack(tms) # shape: (num_samples, num_nodes * (num_nodes - 1))
        X = []
        for histid in range(len(tms) - props.hist_len):
            X.append(np_tms[histid:histid + props.hist_len].flatten())
        self.X = np.asarray(X) # shape: (num_samples, hist_len * num_nodes * (num_nodes - 1))
        self.Y = np.asarray([np.append(tms[i], opts[i]) for i in range(props.hist_len, len(tms))]) 
    
    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
