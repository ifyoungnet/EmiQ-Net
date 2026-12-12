#!/usr/bin/python
#-*-coding:utf-8-*- 
#   Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified from PaddleHelix for EmiQ-Net.
"""
Finetune:to do some downstream task
"""

import os
from os.path import join, exists, basename
import argparse
import copy
import numpy as np
import paddle.nn.functional as F

import paddle
import paddle.nn as nn
import pgl
import math

import paddle.distributed as dist
from paddle.io import DataLoader, BatchSampler, DistributedBatchSampler, Subset
from pahelix.model_zoo.gem_model import GeoGNNModel
from pahelix.utils import load_json_config
from pahelix.datasets.inmemory_dataset import InMemoryDataset

from src.model import DownstreamModel
from src.featurizer import DownstreamTransformFn, DownstreamCollateFn
from src.utils import get_dataset, create_splitter, get_downstream_task_names, get_dataset_stat, \
        calc_rocauc_score, calc_rmse, calc_mae, exempt_parameters, calc_r2

def is_dist():
    return dist.get_world_size() > 1 if dist.is_initialized() else False

def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1

def setup_dist_and_device():
    if int(os.environ.get("PADDLE_TRAINERS_NUM", "1")) > 1:
        if not dist.is_initialized():
            dist.init_parallel_env()
        paddle.set_device(f"gpu:{dist.ParallelEnv().dev_id}")
    else:
        paddle.set_device("gpu:0" if paddle.is_compiled_with_cuda() else "cpu")


def build_loader_from_dataset(dataset, batch_size, num_workers, shuffle, collate_fn, drop_last):
    if is_dist():
        sampler = DistributedBatchSampler(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers, collate_fn=collate_fn, use_shared_memory=False)
        return loader, sampler
    else:
        loader = dataset.get_data_loader(
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            collate_fn=collate_fn)
        return loader, None

def allreduce_sum_scalar(val: float):
    t = paddle.to_tensor([float(val)], dtype='float32')
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def save_ckpt(model, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    core = model._layers if is_dist() else model
    paddle.save(core.solute_encoder.state_dict(),
                os.path.join(save_dir, 'solute_encoder.pdparams'))
    paddle.save(core.solvent_encoder.state_dict(),
                os.path.join(save_dir, 'solvent_encoder.pdparams'))
    paddle.save(core.state_dict(),
                os.path.join(save_dir, 'model.pdparams'))


def load_smiles_group_indices(dataset, seed=42, frac_train=0.8, frac_valid=0.1, frac_test=0.1, cache_dir="./cached_data/splits"):
    """Create/load SMILES-group split indices (rank0 creates; all ranks load).
    Avoids dataset[indices] slicing which may materialize/copy data and cause RAM spikes in DDP.
    """
    import os
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"smiles_group_seed{seed}_tr{frac_train:.2f}_va{frac_valid:.2f}_te{frac_test:.2f}.npz")

    if rank() == 0:
        if os.path.exists(path):
            z = np.load(path)
            train_idx = z["train_idx"].tolist()
            valid_idx = z["valid_idx"].tolist()
            test_idx  = z["test_idx"].tolist()
            print(f"[Split] Loaded SMILES-group indices: {path}", flush=True)
        else:
            N = len(dataset)
            rng = np.random.RandomState(seed)
            smiles_to_indices = {}
            for i in range(N):
                smi = dataset[i].get("smiles", None)
                if smi is None:
                    raise KeyError("split_type=smiles_group requires key 'smiles' in dataset items.")
                if isinstance(smi, bytes):
                    smi = smi.decode("utf-8")
                smiles_to_indices.setdefault(smi, []).append(i)

            smiles = list(smiles_to_indices.keys())
            rng.shuffle(smiles)

            n_total = len(smiles)
            n_train = int(frac_train * n_total)
            n_valid = int(frac_valid * n_total)

            smiles_train = smiles[:n_train]
            smiles_valid = smiles[n_train:n_train + n_valid]
            smiles_test  = smiles[n_train + n_valid:]

            train_idx = [j for smi in smiles_train for j in smiles_to_indices[smi]]
            valid_idx = [j for smi in smiles_valid for j in smiles_to_indices[smi]]
            test_idx  = [j for smi in smiles_test  for j in smiles_to_indices[smi]]

            np.savez_compressed(
                path,
                train_idx=np.array(train_idx, dtype=np.int32),
                valid_idx=np.array(valid_idx, dtype=np.int32),
                test_idx=np.array(test_idx, dtype=np.int32),
            )
            print(f"[Split] Saved SMILES-group indices: {path}", flush=True)

    if is_dist():
        dist.barrier()

    z = np.load(path)
    return z["train_idx"].tolist(), z["valid_idx"].tolist(), z["test_idx"].tolist()



def train(
        args, 
        model, label_mean, label_std,
        train_dataset, collate_fn, 
        criterion, encoder_opt, head_opt, fuse_opt, enc_lr_sched, head_lr_sched,epoch_id):
    """
    Define the train function 
    Args:
        args,model,train_dataset,collate_fn,criterion,encoder_opt,head_opt;
    Returns:
        the average of the list loss
    """
    data_gen, sampler = build_loader_from_dataset(train_dataset, args.batch_size, args.num_workers, True, collate_fn, drop_last=True)
    if is_dist() and sampler is not None and hasattr(sampler, 'set_epoch'):
        sampler.set_epoch(epoch_id)
    
    list_loss = []
    sum_y, sum_y2, ss_res, n_samples = 0.0, 0.0, 0.0, 0.0
    sum_abs = 0.0
    model.train()
    for batch in data_gen:
        if len(batch) == 5:
            atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, labels = batch
            solvent_feats = None
        elif len(batch) == 6:
            atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, solvent_feats, labels = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")
        atom_bond_graphs = atom_bond_graphs.tensor()
        bond_angle_graphs = bond_angle_graphs.tensor()
        simg_graphs = simg_graphs.tensor()
        solv_atom_bond_graphs = solv_atom_bond_graphs.tensor()
        if solvent_feats is not None:
            solvent_feats = paddle.to_tensor(solvent_feats, dtype='float32')
        labels = paddle.to_tensor(labels, 'float32')
        preds = model(atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs) if solvent_feats is None else model(atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, solvent_feats)
        loss = criterion(preds, labels)
        _pred_np = preds.numpy()
        _lab_np = labels.numpy()
        n_samples += float(_lab_np.shape[0])
        sum_y += float(_lab_np.sum())
        sum_y2 += float((_lab_np ** 2).sum())
        ss_res += float(((_lab_np - _pred_np) ** 2).sum())
        sum_abs += float(np.abs(_lab_np - _pred_np).sum())
        loss.backward()
        encoder_opt.step()
        enc_lr_sched.step()
        head_opt.step()
        fuse_opt.step()
        head_lr_sched.step()

        encoder_opt.clear_grad()
        head_opt.clear_grad()
        fuse_opt.clear_grad()
        list_loss.append(float(loss))
    if epoch_id % 20 == 0:
        try:
            r = rank()
        except:
            r = 0
        if r == 0:
            core = getattr(model, "_layers", model)
            weights = getattr(core, "last_fusion_weights", None)
            if weights is None:
                weights = getattr(core, "last_gate_weights", None)
            if weights is not None:
                w = weights.numpy()
                print(f"[fusion weights] epoch={epoch_id}  [solute, simg, solvent]={w}", flush=True)
    
    local_sum = float(np.sum(list_loss)) if list_loss else 0.0
    local_cnt = float(len(list_loss))
    global_sum = allreduce_sum_scalar(local_sum)
    global_cnt = allreduce_sum_scalar(local_cnt)
    g_n = allreduce_sum_scalar(n_samples)
    g_sum_y = allreduce_sum_scalar(sum_y)
    g_sum_y2 = allreduce_sum_scalar(sum_y2)
    g_ss_res = allreduce_sum_scalar(ss_res)
    g_sum_abs = allreduce_sum_scalar(sum_abs)
    g_mean = g_sum_y / max(g_n, 1.0)
    ss_tot = max(g_sum_y2 - g_n * (g_mean ** 2), 1e-12)
    train_r2 = 1.0 - g_ss_res / ss_tot
    train_mae = g_sum_abs / max(g_n, 1.0)
    return (global_sum / max(global_cnt, 1.0)), train_r2, train_mae


def evaluate(
        args, 
        model, label_mean, label_std,
        test_dataset, collate_fn, metric):
    data_gen, _ = build_loader_from_dataset(
        test_dataset, args.batch_size, args.num_workers, False, collate_fn, drop_last=False)

    total_pred = []
    total_label = []

    model.eval()
    with paddle.no_grad():
        for batch in data_gen:
            if len(batch) == 5:
                atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, labels = batch
                solvent_feats = None
            elif len(batch) == 6:
                atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, solvent_feats, labels = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            atom_bond_graphs = atom_bond_graphs.tensor()
            bond_angle_graphs = bond_angle_graphs.tensor()
            simg_graphs = simg_graphs.tensor()
            solv_atom_bond_graphs = solv_atom_bond_graphs.tensor()

            if solvent_feats is not None:
                solvent_feats = paddle.to_tensor(solvent_feats, dtype='float32')

            labels = paddle.to_tensor(labels, dtype='float32')

            preds = (
                model(atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs)
                if solvent_feats is None
                else model(atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs, solvent_feats)
            )

            total_pred.append(preds.numpy())
            total_label.append(labels.numpy())

    if len(total_pred) == 0:
        return {'rmse': 0.0, 'mae': 0.0, 'r2': 0.0}

    total_pred = np.concatenate(total_pred, axis=0)
    total_label = np.concatenate(total_label, axis=0)

    n = float(total_label.shape[0])
    local_rmse = calc_rmse(total_label, total_pred) * n
    local_mae  = calc_mae (total_label, total_pred) * n
    sum_y  = float(np.sum(total_label))
    sum_y2 = float(np.sum(total_label ** 2))
    ss_res = float(np.sum((total_label - total_pred) ** 2))

    g_n      = allreduce_sum_scalar(n)
    g_sum_y  = allreduce_sum_scalar(sum_y)
    g_sum_y2 = allreduce_sum_scalar(sum_y2)
    g_ss_res = allreduce_sum_scalar(ss_res)
    g_rmse   = allreduce_sum_scalar(local_rmse) / max(g_n, 1.0)
    g_mae    = allreduce_sum_scalar(local_mae ) / max(g_n, 1.0)

    g_mean   = g_sum_y / max(g_n, 1.0)
    ss_tot   = max(g_sum_y2 - g_n * (g_mean ** 2), 1e-12)
    g_r2     = 1.0 - g_ss_res / ss_tot

    return {'rmse': g_rmse, 'mae': g_mae, 'r2': g_r2}


def get_label_stat(dataset):
    labels = np.array([data['label'] for data in dataset])
    return np.min(labels), np.max(labels), np.mean(labels)


def get_metric(dataset_name):
    if dataset_name in ['esol', 'freesolv', 'lipophilicity']:
        return 'rmse'
    elif dataset_name in ['vikor_demo', 'qm8', 'qm9', 'qm9_gdb']:
        return 'mae'
    else:
        raise ValueError(dataset_name)



def _make_branch_encoder_config(base_config, branch_name):
    """Build a branch-specific GeoGNNModel config from a shared JSON.

    The JSON may contain nested keys:
      - "solute":  overrides for solute GeoGNN, e.g. layer_num/dropout_rate/embed_dim
      - "solvent": overrides for solvent GeoGNN
      - "simg":    overrides for SIMG encoder inside the solute encoder

    Generic top-level keys such as atom_names/bond_names/readout are kept.
    """
    cfg = copy.deepcopy(base_config)
    solute_cfg = cfg.pop('solute', {})
    solvent_cfg = cfg.pop('solvent', {})
    simg_cfg = cfg.pop('simg', {})

    if branch_name == 'solute':
        cfg.update(solute_cfg)
        cfg.update(simg_cfg)
    elif branch_name == 'solvent':
        cfg.update(solvent_cfg)
    else:
        raise ValueError(branch_name)
    return cfg


def _copy_fusion_options_to_model_config(compound_encoder_config, model_config):
    """Allow fusion/gate options to be stored in the encoder JSON."""
    for key in ['fusion_dim', 'simg_film_scale', 'fusion_weight_init', 'use_simg']:
        if key in compound_encoder_config and key not in model_config:
            model_config[key] = compound_encoder_config[key]


def main(args):
    setup_dist_and_device()
    compound_encoder_config = load_json_config(args.compound_encoder_config)

    task_type = 'regr'
    metric = 'mae'
    task_names = get_downstream_task_names(args.dataset_name, args.data_path)
    dataset_stat = get_dataset_stat(args.dataset_name, args.data_path, task_names)
    label_mean = np.reshape(dataset_stat['mean'], [1, -1])
    label_std = np.reshape(dataset_stat['std'], [1, -1])

    model_config = load_json_config(args.model_config)
    if args.encoder_dropout_rate is not None:
        # Backward-compatible global override. Prefer nested solute/solvent/simg
        # dropout settings in the encoder JSON for the new split-branch model.
        compound_encoder_config['dropout_rate'] = args.encoder_dropout_rate
    if args.head_dropout_rate is not None:
        model_config['dropout_rate'] = args.head_dropout_rate
    _copy_fusion_options_to_model_config(compound_encoder_config, model_config)
    model_config['task_type'] = task_type
    model_config['num_tasks'] = len(task_names)

    solute_encoder_config = _make_branch_encoder_config(compound_encoder_config, 'solute')
    solvent_encoder_config = _make_branch_encoder_config(compound_encoder_config, 'solvent')

    if rank() == 0:
        print('model_config:')
        print(model_config)
        print('solute_encoder_config:')
        print(solute_encoder_config)
        print('solvent_encoder_config:')
        print(solvent_encoder_config)

    solute_encoder = GeoGNNModel(solute_encoder_config)
    solvent_encoder = GeoGNNModel(solvent_encoder_config)
    model = DownstreamModel(model_config, solute_encoder, solvent_encoder)
    if is_dist():
        model = paddle.DataParallel(model, find_unused_parameters=True)
    criterion = nn.SmoothL1Loss()

    core = model._layers if is_dist() else model
    encoder_params = list(core.solute_encoder.parameters()) + list(core.solvent_encoder.parameters())
    encoder_param_ids = {id(p) for p in encoder_params}
    fuse_params = []
    head_params = []
    # Only optimize the global fusion ratio with the separate fusion optimizer.
    # FiLM parameters (simg_gamma / simg_beta) stay in head_params and are updated
    # by head_opt, so AdamW on fuse_opt only learns [solute, simg, solvent] weights.
    fusion_keywords = ['fusion_logits']
    for name, p in model.named_parameters():
        if id(p) in encoder_param_ids:
            continue
        if any(key in name for key in fusion_keywords):
            fuse_params.append(p)
        else:
            head_params.append(p)

    if args.task == 'data':
        if rank() == 0:
            print('Preprocessing data...')
        dataset = get_dataset(args.dataset_name, args.data_path, task_names)
        transform_fn = DownstreamTransformFn()
        dataset.transform(transform_fn, num_workers=args.num_workers)
        if rank() == 0:
            dataset.save_data(args.cached_data_path)
        return
    else:
        if args.cached_data_path is None or args.cached_data_path == "":
            if rank() == 0:
                print('Processing data...')
            dataset = get_dataset(args.dataset_name, args.data_path, task_names)
            transform_fn = DownstreamTransformFn()
            dataset.transform(transform_fn, num_workers=args.num_workers)
        else:
            if rank() == 0:
                print('Read preprocessing data...')
            dataset = InMemoryDataset(npz_data_path=args.cached_data_path, lazy=True)

    frac_train, frac_valid, frac_test = 0.8, 0.1, 0.1
    if args.split_type == "smiles_group":
        train_idx, valid_idx, test_idx = load_smiles_group_indices(dataset, seed=42, frac_train=frac_train, frac_valid=frac_valid, frac_test=frac_test)
        train_dataset = Subset(dataset, train_idx)
        valid_dataset = Subset(dataset, valid_idx)
        test_dataset  = Subset(dataset, test_idx)
    elif args.split_type == "scaffold_solvent_balanced":
        splitter = create_splitter(args.split_type)
        train_idx, valid_idx, test_idx = splitter.split_indices(
            dataset, frac_train=frac_train, frac_valid=frac_valid, frac_test=frac_test, seed=42
        )
        train_dataset = Subset(dataset, train_idx)
        valid_dataset = Subset(dataset, valid_idx)
        test_dataset  = Subset(dataset, test_idx)
    else:
        splitter = create_splitter(args.split_type)
        train_dataset, valid_dataset, test_dataset = splitter.split(
            dataset, frac_train=frac_train, frac_valid=frac_valid, frac_test=frac_test)
    if rank() == 0:
        print("Train/Valid/Test num: %s/%s/%s" % (
                len(train_dataset), len(valid_dataset), len(test_dataset)))

    steps_per_epoch = int(math.ceil(len(train_dataset) / float(args.batch_size)))
    if is_dist():
        steps_per_epoch = int(math.ceil(steps_per_epoch / float(world())))
    total_steps     = steps_per_epoch * args.max_epoch
    warmup_steps    = max(1, int(total_steps * args.warmup_ratio))
    if rank() == 0:
        print(f"[LR] steps/epoch={steps_per_epoch}, total_steps={total_steps}, warmup_steps={warmup_steps}")

    eta_min_enc  = args.enc_max_lr * 0.1
    eta_min_head = args.head_max_lr * 0.1
    enc_cos  = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=args.enc_max_lr, T_max=total_steps, eta_min=eta_min_enc)
    head_cos = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=args.head_max_lr, T_max=total_steps, eta_min=eta_min_head)
    enc_lr_sched  = paddle.optimizer.lr.LinearWarmup(
        learning_rate=enc_cos,
        warmup_steps=warmup_steps,
        start_lr=args.enc_max_lr * 0.1,
        end_lr=args.enc_max_lr)
    head_lr_sched = paddle.optimizer.lr.LinearWarmup(
        learning_rate=head_cos,
        warmup_steps=warmup_steps,
        start_lr=args.head_max_lr * 0.1,
        end_lr=args.head_max_lr
    )
    encoder_opt = paddle.optimizer.AdamW(learning_rate=enc_lr_sched,
                                         parameters=encoder_params,
                                         weight_decay=args.encoder_weight_decay)
    head_opt    = paddle.optimizer.AdamW(learning_rate=head_lr_sched,
                                         parameters=head_params,
                                         weight_decay=args.head_weight_decay)
    # Optimizer for fusion parameters only.
    # fusion_keywords above intentionally contains only 'fusion_logits'.
    # Therefore fuse_opt learns only the global softmax fusion weights, while
    # simg_gamma / simg_beta are treated as head parameters and optimized by head_opt.
    fuse_optimizer = str(args.fuse_optimizer).lower()
    if fuse_optimizer == "adamw":
        fuse_opt = paddle.optimizer.AdamW(
            learning_rate=args.fuse_lr,
            parameters=fuse_params,
            weight_decay=args.fuse_weight_decay)
    elif fuse_optimizer == "sgd":
        fuse_opt = paddle.optimizer.SGD(
            learning_rate=args.fuse_lr,
            parameters=fuse_params)
    else:
        raise ValueError(f"Unknown fuse_optimizer: {args.fuse_optimizer}. Use 'adamw' or 'sgd'.")

    if rank() == 0:
        try:
            print(f"[LR] enc={encoder_opt.get_lr():.2e} head={head_opt.get_lr():.2e} fuse={args.fuse_lr:.2e}")
        except:
            pass
        print(f"[Fusion Optimizer] {fuse_optimizer}, fuse_weight_decay={args.fuse_weight_decay}")
        print('Total param num: %s' % (len(model.parameters())))
        print('Encoder param num: %s' % (len(encoder_params)))
        print('Head param num: %s' % (len(head_params)))
        print('Fuse param num: %s' % (len(fuse_params)))
        for i, param in enumerate(model.named_parameters()):
            print(i, param[0], param[1].name)

    if args.resume_model and os.path.exists(args.resume_model):
        state = paddle.load(args.resume_model)
        core = model._layers if is_dist() else model
        core.set_state_dict(state)
        if rank() == 0:
            print(f"[Resume] Loaded full model from: {args.resume_model}")

    if not args.init_model is None and not args.init_model == "":
        # Optional: load the same pretrained GeoGNN weights into both encoders.
        # This only works when dimensions match the checkpoint.
        state = paddle.load(args.init_model)
        core = model._layers if is_dist() else model
        for enc_name in ['solute_encoder', 'solvent_encoder']:
            try:
                getattr(core, enc_name).set_state_dict(state)
                if rank() == 0:
                    print(f'Load state_dict into {enc_name} from {args.init_model}')
            except Exception as e:
                if rank() == 0:
                    print(f'[InitModel] Skip loading {enc_name}: {e}')

    list_val_metric, list_test_metric = [], []
    train_collate = DownstreamCollateFn(
            atom_names=compound_encoder_config['atom_names'], 
            bond_names=compound_encoder_config['bond_names'],
            bond_float_names=compound_encoder_config['bond_float_names'],
            bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
            task_type=task_type,
            is_inference=False,
            # Do not apply atom-bond dropedge augmentation.
            dropedge_ab=0.0,
            dropedge_simg=args.dropedge_simg,
            train_mode=True)
    eval_collate = DownstreamCollateFn(
            atom_names=compound_encoder_config['atom_names'], 
            bond_names=compound_encoder_config['bond_names'],
            bond_float_names=compound_encoder_config['bond_float_names'],
            bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
            task_type=task_type,
            is_inference=False,
            dropedge_ab=0.0,
            dropedge_simg=0.0,
            train_mode=False)

    best_mae = float('inf')
    train_loss_curve = []
    val_mae_curve = []
    best_epoch = -1
    best_ckpt_dir = os.path.join(args.model_dir, 'best')
    periodic_ckpt_dir = os.path.join(args.model_dir, 'periodic')
    if rank() == 0:
        os.makedirs(best_ckpt_dir, exist_ok=True)
        os.makedirs(periodic_ckpt_dir, exist_ok=True)

    for epoch_id in range(args.max_epoch):
        train_loss, train_r2, train_mae = train(
                args, model, label_mean, label_std,
                train_dataset, train_collate,
                criterion, encoder_opt, head_opt, fuse_opt, enc_lr_sched, head_lr_sched, epoch_id=epoch_id)
        val_metrics = evaluate(
                args, model, label_mean, label_std,
                valid_dataset, eval_collate, metric)
        test_metrics = evaluate(
                args, model, label_mean, label_std,
                test_dataset, eval_collate, metric)
        current_mae = float(val_metrics['mae'])

        best_flag = 1.0 if current_mae < best_mae else 0.0
        if is_dist():
            t = paddle.to_tensor([best_flag], dtype='float32')
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            best_flag = float(t.item())
        if best_flag > 0.5:
            best_mae = current_mae
            best_epoch = epoch_id
            if rank() == 0:
                save_ckpt(model, best_ckpt_dir)

        should_periodic_save = (
            epoch_id >= args.save_from_epoch and
            ((epoch_id - args.save_from_epoch) % args.save_every == 0)
        )
        if rank() == 0 and should_periodic_save:
            periodic_dir = os.path.join(
                periodic_ckpt_dir,
                f"epoch_{epoch_id:03d}_valmae_{current_mae:.6f}"
            )
            save_ckpt(model, periodic_dir)

        train_loss_curve.append(float(train_loss))
        val_mae_curve.append(float(val_metrics['mae']))
        list_val_metric.append(val_metrics)
        list_test_metric.append(test_metrics)
        best_epoch_id = int(np.argmin([m['mae'] for m in list_val_metric]))
        test_metric_by_eval = list_test_metric[best_epoch_id]

        if rank() == 0:
            print(f"epoch:{epoch_id} train/loss: {train_loss:.4f}")
            print(f"epoch:{epoch_id} train/r2: {train_r2:.4f}")
            print(f"epoch:{epoch_id} train/mae: {train_mae:.4f}")
            for k in val_metrics:
                print(f"epoch:{epoch_id} val/{k}: {val_metrics[k]:.4f}")
                print(f"epoch:{epoch_id} test/{k}: {test_metrics[k]:.4f}")
                print(f"epoch:{epoch_id} test/{k}_by_eval: {test_metric_by_eval[k]:.4f}")
            print(f"epoch:{epoch_id} best/epoch: {best_epoch}")
            print(f"epoch:{epoch_id} best/val_mae: {best_mae:.6f}")
            if should_periodic_save:
                print(f"epoch:{epoch_id} periodic_save: True")

    if rank() == 0:
        os.makedirs(args.model_dir, exist_ok=True)
        np.savetxt(os.path.join(args.model_dir, "train_loss_curve.txt"),
                np.array(train_loss_curve), fmt="%.8f")
        np.savetxt(os.path.join(args.model_dir, "val_mae_curve.txt"),
                np.array(val_mae_curve), fmt="%.8f")
        outs = {
            'model_config': basename(args.model_config).replace('.json', ''),
            'split_type': args.split_type,
            'batch_size': args.batch_size,
            'dropout_rate': model_config['dropout_rate'],
            'best_epoch': best_epoch,
            'best_val_mae': f"{best_mae:.6f}",
        }
        best_val_metrics = list_val_metric[best_epoch_id]
        best_test_metrics = list_test_metric[best_epoch_id]

        for k in best_test_metrics:
            outs['metric'] = k
            print('\t'.join(['FINAL'] + [f"{kk}:{outs[kk]}" for kk in outs] + [f"{best_test_metrics[k]:.4f}"]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=['train', 'data'], default='train')

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--max_epoch", type=int, default=300)
    parser.add_argument("--dataset_name", 
            choices=['esol', 'freesolv', 'lipophilicity', 
                'vikor_demo', 'qm8', 'qm9', 'qm9_gdb'])
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--cached_data_path", type=str, default=None)
    parser.add_argument("--split_type", 
            choices=['random', 'scaffold', 'random_scaffold', 'index', 'smiles_group', 'scaffold_solvent_balanced'])

    parser.add_argument("--compound_encoder_config", type=str)
    parser.add_argument("--model_config", type=str)
    parser.add_argument("--init_model", type=str)
    parser.add_argument("--resume_model", type=str, default="")
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--fuse_lr", type=float, default=1e-3)
    parser.add_argument("--fuse_optimizer", choices=["sgd", "adamw"], default="adamw")
    parser.add_argument("--fuse_weight_decay", type=float, default=0.0)
    parser.add_argument("--encoder_weight_decay", type=float, default=3e-4)
    parser.add_argument("--head_weight_decay", type=float, default=3e-4)
    parser.add_argument("--encoder_dropout_rate", type=float, default=None)
    parser.add_argument("--head_dropout_rate", type=float, default=None)
    parser.add_argument("--enc_max_lr", type=float, default=3e-4)
    parser.add_argument("--head_max_lr", type=float, default=6e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.10)
    parser.add_argument("--save_from_epoch", type=int, default=350)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--dropedge_simg", type=float, default=0.0)
    args = parser.parse_args()

    main(args)
