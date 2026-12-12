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
downstream featurizer
"""
import pickle as pkl
import os
import numpy as np
import pgl
from rdkit.Chem import AllChem

from pahelix.utils.compound_tools import mol_to_geognn_graph_data_MMFF3d

def drop_edges_np(edges_np, edge_feat_dict, p: float, keep_undirected_pair: bool=True):
    """Drop edges from one graph and return updated edges and edge features."""
    if p <= 0 or edges_np is None or edges_np.shape[0] <= 1:
        return edges_np, edge_feat_dict
    E = edges_np.shape[0]
    if keep_undirected_pair:
        src, dst = edges_np[:, 0], edges_np[:, 1]
        und = np.stack([np.minimum(src, dst), np.maximum(src, dst)], 1)
        _, pair_ids = np.unique(und, axis=0, return_inverse=True)  # [E]
        P = int(pair_ids.max()) + 1
        keepP = max(1, int(P * (1.0 - p)))
        pick = np.random.permutation(P)[:keepP]
        mask = np.isin(pair_ids, pick)
        keep_idx = np.nonzero(mask)[0]
    else:
        keep = max(1, int(E * (1.0 - p)))
        keep_idx = np.random.permutation(E)[:keep]
    edges_new = edges_np[keep_idx]
    edge_feat_new = {k: v[keep_idx] for k, v in edge_feat_dict.items()}
    return edges_new, edge_feat_new, keep_idx.astype(np.int64)

class DownstreamTransformFn(object):
    """Gen features for downstream model"""
    def __init__(self, is_inference=False):
        self.is_inference = is_inference
        self.simg_pkl_path = os.environ.get(
            "SIMG_PKL_PATH",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "demo", "vikor_demo", "simg.pkl")),
        )
        self._simg_index = None

    def __call__(self, raw_data):
        """
        Gen features according to raw data and return a single graph data.
        Args:
            raw_data: It contains smiles and label,we convert smiles 
            to mol by rdkit,then convert mol to graph data.
        Returns:
            data: It contains reshape label and smiles.
        """
        smiles = raw_data['smiles']
        mol = AllChem.MolFromSmiles(smiles)
        if mol is None:
            return None
        data = mol_to_geognn_graph_data_MMFF3d(mol)

        # ===== solvent_smiles -> solvent atom-bond graph fields (flatten for cached npz) =====
        solvent_smiles = raw_data['solvent_smiles']
        solv_mol = AllChem.MolFromSmiles(solvent_smiles)
        if solv_mol is None:
            return None
        solv_graph = mol_to_geognn_graph_data_MMFF3d(solv_mol)
        # Store only numeric arrays (avoid dict/object arrays that break np.savez allow_pickle=False)
        data['solv_edges'] = np.asarray(solv_graph['edges'], dtype=np.int64)
        for k, v in solv_graph.items():
            if k == 'edges' or ('BondAngle' in k):
                continue
            data['solv_' + k] = np.asarray(v)
        data['solvent_smiles'] = solvent_smiles
        if not self.is_inference:
            data['label'] = raw_data['label'].reshape([-1])
        data['smiles'] = smiles
        if self.simg_pkl_path is not None and self._simg_index is None:
            with open(self.simg_pkl_path, "rb") as f:
                self._simg_index = pkl.load(f)
        if self._simg_index is not None:
            simg = self._simg_index.get(smiles)
            if simg is not None:
                x  = np.asarray(simg['x'], dtype=np.float32)
                ei = np.asarray(simg['edge_index'])
                ea = np.asarray(simg['edge_attr'], dtype=np.float32)
                if ei.ndim == 2 and ei.shape[0] == 2:
                    ei = ei.T
                data['simg_x'] = x
                data['simg_edges'] = ei.astype(np.int64)
                data['simg_edge_attr'] = ea
    
        return data


class DownstreamCollateFn(object):
    """CollateFn for downstream model"""
    def __init__(self, 
            atom_names, 
            bond_names, 
            bond_float_names,
            bond_angle_float_names,
            task_type,
            is_inference=False,
            dropedge_ab: float = 0.0,
            dropedge_simg: float = 0.0 ,
            train_mode: bool = True):
        self.atom_names = atom_names
        self.bond_names = bond_names
        self.bond_float_names = bond_float_names
        self.bond_angle_float_names = bond_angle_float_names
        self.task_type = task_type
        self.is_inference = is_inference
        self.dropedge_ab = float(dropedge_ab)
        self.dropedge_simg = float(dropedge_simg)
        self.train_mode = bool(train_mode)

    def _flat_shapes(self, d):
        for name in d:
            d[name] = d[name].reshape([-1])
    
    def __call__(self, data_list):
        """
        Collate features about a sublist of graph data and return join_graph, 
        masked_node_indice and masked_node_labels.
        Args:
            data_list : the graph data in gen_features.for data in data_list,
            create node features and edge features according to pgl graph,and then 
            use graph wrapper to feed join graph, then the label can be arrayed to batch label.
        Returns:
            The batch data contains finetune label and valid,which are 
            collected from batch_label and batch_valid.  
        """
        atom_bond_graph_list = []
        solv_atom_bond_graph_list = []
        bond_angle_graph_list = []
        simg_graph_list = []  
        label_list = []
        for data in data_list:
            edges_ab_orig = data['edges']
            if edges_ab_orig.size == 0:
                edges_ab_orig = np.zeros((0, 2), dtype=np.int64)
            elif edges_ab_orig.ndim == 1:
                edges_ab_orig = edges_ab_orig.reshape(-1, 2)
            edge_feat_ab = {name: data[name].reshape([-1, 1]) for name in (self.bond_names + self.bond_float_names)}
            edges_ab = edges_ab_orig
            keep_idx = np.arange(edges_ab_orig.shape[0], dtype=np.int64)
            if self.train_mode and self.dropedge_ab > 0 and edges_ab_orig.shape[0] > 1:
                edges_ab, edge_feat_ab, keep_idx = drop_edges_np(edges_ab_orig, edge_feat_ab, p=self.dropedge_ab, keep_undirected_pair=True)
            ab_g = pgl.Graph(
                    num_nodes=len(data[self.atom_names[0]]),
                    edges=edges_ab,
                    node_feat={name: data[name].reshape([-1, 1]) for name in self.atom_names},
                    edge_feat=edge_feat_ab)
            
            ba_edges_orig = np.asarray(data['BondAngleGraph_edges'], dtype=np.int64)
            if ba_edges_orig.size == 0:
                ba_edges_orig = np.zeros((0, 2), dtype=np.int64)
            elif ba_edges_orig.ndim == 1:
                ba_edges_orig = ba_edges_orig.reshape(-1, 2)
            E = edges_ab_orig.shape[0]
            old2new = -np.ones(E, dtype=np.int64)
            old2new[keep_idx] = np.arange(keep_idx.shape[0], dtype=np.int64)
            a0 = old2new[ba_edges_orig[:, 0]]
            a1 = old2new[ba_edges_orig[:, 1]]
            valid_mask = (a0 >= 0) & (a1 >= 0)
            if valid_mask.any():
                ba_edges_new = np.stack([a0[valid_mask], a1[valid_mask]], axis=1).astype(np.int64)
            else:
                ba_edges_new = np.zeros((0, 2), dtype=np.int64)
            ba_edge_feat = {name: data[name][valid_mask].reshape([-1, 1]) for name in self.bond_angle_float_names}

            ba_g = pgl.Graph(
                    num_nodes=int(keep_idx.shape[0]),
                    edges=ba_edges_new,
                    node_feat={},
                    edge_feat=ba_edge_feat)
            
            SIMG_X_DIM = 55
            SIMG_E_DIM = 36
            if ('simg_x' in data) and ('simg_edges' in data) and ('simg_edge_attr' in data):
                x = data['simg_x']
                ea = data['simg_edge_attr']
                ei = np.asarray(data['simg_edges'], dtype=np.int64)
                if self.train_mode and self.dropedge_simg > 0 and ei.shape[0] > 1:
                    ei, ea_dict, _ = drop_edges_np(ei,{'ea': ea}, p=self.dropedge_simg, keep_undirected_pair=False)
                    ea = ea_dict['ea']
                if ei.ndim == 1:
                    ei = ei.reshape(-1, 2)
            
            else:
                x  = np.zeros((1, SIMG_X_DIM), dtype=np.float32)
                ea = np.zeros((0, SIMG_E_DIM), dtype=np.float32)
                ei = np.zeros((0, 2), dtype=np.int64)
            sg = pgl.Graph(
                    num_nodes=x.shape[0],
                    edges=ei,
                    node_feat={f'simg_x_{i}': x[:, i].reshape([-1, 1]) for i in range(x.shape[1])},
                    edge_feat={f'simg_e_{i}': ea[:, i].reshape([-1, 1]) for i in range(ea.shape[1])})
            atom_bond_graph_list.append(ab_g)
            bond_angle_graph_list.append(ba_g)
            simg_graph_list.append(sg)

            # ===== solvent atom-bond graph (from flattened 'solv_' fields) =====
            solv_edges = np.asarray(data['solv_edges'], dtype=np.int64)
            if solv_edges.size == 0:
                solv_edges = np.zeros((0, 2), dtype=np.int64)
            elif solv_edges.ndim == 1:
                solv_edges = solv_edges.reshape(-1, 2)

            solv_ab_g = pgl.Graph(
                num_nodes=len(data['solv_' + self.atom_names[0]]),
                edges=solv_edges,
                node_feat={name: data['solv_' + name].reshape([-1, 1]) for name in self.atom_names},
                edge_feat={name: data['solv_' + name].reshape([-1, 1]) for name in (self.bond_names + self.bond_float_names)},
            )
            solv_atom_bond_graph_list.append(solv_ab_g)
            if not self.is_inference:
                label_list.append(data['label'])

        atom_bond_graph = pgl.Graph.batch(atom_bond_graph_list)
        solv_atom_bond_graph = pgl.Graph.batch(solv_atom_bond_graph_list)
        bond_angle_graph = pgl.Graph.batch(bond_angle_graph_list)
        simg_graph = pgl.Graph.batch(simg_graph_list)
        self._flat_shapes(atom_bond_graph.node_feat)
        self._flat_shapes(atom_bond_graph.edge_feat)
        self._flat_shapes(solv_atom_bond_graph.node_feat)
        self._flat_shapes(solv_atom_bond_graph.edge_feat)
        self._flat_shapes(bond_angle_graph.node_feat)
        self._flat_shapes(bond_angle_graph.edge_feat)
        if not self.is_inference:
            if self.task_type == 'class':
                labels = np.array(label_list)
                # label: -1 -> 0, 1 -> 1
                labels = ((labels + 1.0) / 2)
                valids = (labels != 0.5)
                return [atom_bond_graph, bond_angle_graph, simg_graph, valids, labels]
            else:
                labels = np.array(label_list, 'float32')
                return atom_bond_graph, bond_angle_graph, simg_graph, solv_atom_bond_graph, labels
        else:
            return atom_bond_graph, bond_angle_graph, simg_graph, solv_atom_bond_graph

