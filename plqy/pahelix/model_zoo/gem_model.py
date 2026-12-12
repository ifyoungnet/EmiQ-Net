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
This is an implementation of GeoGNN:
"""
import numpy as np

import paddle
import paddle.nn as nn
import pgl
from pgl.nn import GraphPool
import paddle.nn.functional as F


from pahelix.networks.gnn_block import GIN
from pahelix.networks.compound_encoder import AtomEmbedding, BondEmbedding, \
        BondFloatRBF, BondAngleFloatRBF
from pahelix.utils.compound_tools import CompoundKit
from pahelix.networks.gnn_block import MeanPool, GraphNorm
from pahelix.networks.basic_block import MLP


class AttnPool(nn.Layer):
    """Graph attention readout with graph-level normalization."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.scorer = nn.Sequential(nn.LayerNorm(hidden_dim),
                                    nn.Linear(hidden_dim, 1))
        self.sum_pool = pgl.nn.GraphPool(pool_type="sum")

    def forward(self, graph, node_feat):
        score = self.scorer(node_feat)                         # [N,1]
        num = self.sum_pool(graph, score * node_feat)          # [B,D]
        den = self.sum_pool(graph, paddle.clip(score, 0.0, 50.0)) + 1e-12  # [B,1]
        return num / den


class SparseEdgeTransformer(nn.Layer):
    def __init__(self, node_width, edge_width, num_heads,
                    edge_update=True, scale_degree=True, act_dropout=0.0):
        super().__init__()
        assert node_width % num_heads == 0
        self.H  = num_heads
        self.d  = node_width // num_heads
        self.sf = self.d ** -0.5
        self.edge_update  = edge_update
        self.scale_degree = scale_degree

        self.ln_h = nn.LayerNorm(node_width)
        self.ln_e = nn.LayerNorm(edge_width)
        self.lin_qkv = nn.Linear(node_width, node_width*3)
        self.lin_eg  = nn.Linear(edge_width, num_heads*2)
        self.proj_h  = nn.Linear(node_width, node_width)
        if edge_update:
            self.proj_e  = nn.Linear(num_heads, edge_width)
        self.drop = nn.Dropout(act_dropout)


    @staticmethod
    def _segment_softmax(logits, dst, num_nodes, clip_val=50.0):
        # logits: [E], dst: [E]
        one = paddle.ones_like(logits)
        # Count edges per destination node.
        cnt_buf = paddle.zeros([num_nodes], dtype=logits.dtype)
        cnt_buf = paddle.scatter(cnt_buf, index=dst, updates=one, overwrite=False)  # scatter-add

        # Sum logits per destination node.
        sum_buf = paddle.zeros([num_nodes], dtype=logits.dtype)
        sum_buf = paddle.scatter(sum_buf, index=dst, updates=logits, overwrite=False)  # scatter-add

        # Compute group means with a nonzero denominator.
        mean_buf = sum_buf / (cnt_buf + 1e-12)

        # Center and clip logits for numerical stability.
        logits_shift = logits - paddle.gather(mean_buf, dst)
        logits_shift = paddle.clip(logits_shift, -clip_val, clip_val)

        # Sum exponentiated logits by destination node.
        expv = paddle.exp(logits_shift)
        z_buf = paddle.zeros([num_nodes], dtype=logits.dtype)
        z_buf = paddle.scatter(z_buf, index=dst, updates=expv, overwrite=False)  # scatter-add

        return expv / (paddle.gather(z_buf, dst) + 1e-12)


    @staticmethod
    def _segment_sum(x, dst, num_nodes):
        out_shape = [num_nodes] + list(x.shape[1:])
        out = paddle.zeros(out_shape, dtype=x.dtype)
        out = paddle.scatter(out, index=dst, updates=x, overwrite=False)
        return out

    def forward(self, h, e, src, dst, num_nodes):
        # h: [N, Dh], e: [E, De], src/dst: [E]
        N, Dh = h.shape
        E, De = e.shape

        h_ln = self.ln_h(h)
        e_ln = self.ln_e(e)

        qkv = self.lin_qkv(h_ln)              # [N, 3*Dh]
        q, k, v = paddle.split(qkv, 3, axis=-1)
        q = q.reshape([N, self.H, self.d])
        k = k.reshape([N, self.H, self.d])
        v = v.reshape([N, self.H, self.d])

        # Gather endpoint features for each edge.
        q_e = paddle.index_select(q, src, axis=0)   # [E,H,d]
        k_e = paddle.index_select(k, dst, axis=0)   # [E,H,d]
        v_u = paddle.index_select(v, src, axis=0)   # [E,H,d]

        # Compute edge bias and gates.
        eg  = self.lin_eg(e_ln)                    # [E,2H]
        E_h, G_h = paddle.split(eg, 2, axis=-1)    # [E,H], [E,H]

        # Compute attention logits and gates per edge and head.
        logits = paddle.sum(q_e * k_e, axis=-1) * self.sf + E_h  # [E,H]
        gates  = F.sigmoid(G_h)                                   # [E,H]

        # Normalize by destination node for each head.
        attn = []
        for h_id in range(self.H):
            alpha = self._segment_softmax(logits[:, h_id], dst, num_nodes)  # [E]
            attn.append((alpha * gates[:, h_id]).unsqueeze(-1))
        attn = paddle.concat(attn, axis=-1)                      # [E,H]

        # Aggregate messages at destination nodes.
        msg = v_u * attn.unsqueeze(-1)                           # [E,H,d]
        h_new = self._segment_sum(msg, dst, num_nodes)           # [N,H,d]

        if self.scale_degree:
            # degree_scalers ≈ log(1 + sum_gates_in(dst))
            deg = self._segment_sum(gates, dst, num_nodes)       # [N,H]
            h_new = h_new * paddle.log1p(deg).unsqueeze(-1)

        h_new = h_new.reshape([N, Dh])
        h_out = self.proj_h(self.drop(h_new))
        h = h + h_out

        if self.edge_update:
            e_out = self.proj_e(logits)                          # [E,H] -> [E,De]
            e = e + 0.2*e_out 

        return h, e

class GeoGNNBlock(nn.Layer):
    """
    GeoGNN Block
    """
    def __init__(self, embed_dim, dropout_rate, last_act):
        super(GeoGNNBlock, self).__init__()

        self.embed_dim = embed_dim
        self.last_act = last_act

        self.gnn = GIN(embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.graph_norm = GraphNorm()
        if last_act:
            self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
    
    def forward(self, graph, node_hidden, edge_hidden):
        """tbd"""
        out = self.gnn(graph, node_hidden, edge_hidden)
        out = self.norm(out)
        out = self.graph_norm(graph, out)
        if self.last_act:
            out = self.act(out)
        out = self.dropout(out)
        out = out + node_hidden
        return out


class EdgeGATLayer(nn.Layer):
    def __init__(self, in_dim, out_dim, edge_dim, heads=4, dropout=0.0):
        super().__init__()
        assert heads >= 1
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.d_head = out_dim // heads
        self.dropout = nn.Dropout(dropout)
        self.scale = (float(self.d_head) ** -0.5)

        self.lin_q = nn.Linear(in_dim, out_dim, bias_attr=False)
        self.lin_k = nn.Linear(in_dim, out_dim, bias_attr=False)
        self.lin_v = nn.Linear(in_dim, out_dim, bias_attr=False)

        self.lin_e = nn.Linear(edge_dim, heads, bias_attr=False)
        self.out_proj = nn.Linear(out_dim, out_dim, bias_attr=False)
    
    def forward(self, x, edge_index, edge_attr, num_nodes):
        """
        x: [N, Din]
        edge_index: [E, 2]  (src, dst)
        edge_attr: [E, De]
        num_nodes: int
        """
        N = x.shape[0]
        E = edge_index.shape[0]

        src = paddle.cast(edge_index[:, 0], 'int64')
        dst = paddle.cast(edge_index[:, 1], 'int64')

        # Project and reshape to [N, H, D].
        q = self.lin_q(x).reshape([N, self.heads, self.d_head])
        k = self.lin_k(x).reshape([N, self.heads, self.d_head])
        v = self.lin_v(x).reshape([N, self.heads, self.d_head])

        # Gather endpoints for each edge.
        q_e = paddle.index_select(q, dst, axis=0)   # [E, H, D]
        k_e = paddle.index_select(k, src, axis=0)   # [E, H, D]
        v_e = paddle.index_select(v, src, axis=0)   # [E, H, D]

        # Edge bias: [E, H].
        e_bias = self.lin_e(edge_attr)              # [E, H]

        # Attention logits: [E, H].
        logits = paddle.sum(q_e * k_e, axis=-1) * self.scale + e_bias

        # Normalize by destination node for each head.
        attn_list = []
        for h_id in range(self.heads):
            alpha = SparseEdgeTransformer._segment_softmax(
                logits[:, h_id], dst, num_nodes
            )  # [E]
            attn_list.append(alpha.unsqueeze(-1))
        attn = paddle.concat(attn_list, axis=-1)      # [E, H]
        attn = self.dropout(attn)

        # Weight source features by attention.
        msg = v_e * attn.unsqueeze(-1)               # [E, H, D]

        # Aggregate by destination to [N, H, D].
        h_new = SparseEdgeTransformer._segment_sum(msg, dst, num_nodes)

        # Concatenate heads to [N, D].
        h_new = h_new.reshape([N, self.out_dim])

        # Project and add a residual when dimensions match.
        out = self.out_proj(h_new)
        if self.in_dim == self.out_dim:
            out = out + x
        return out    

class SIMGResEncoder(nn.Layer):
    def __init__(self,
                 node_in_dim,
                 edge_in_dim,
                 hidden_sizes,
                 gnn_output_dim,
                 fcn_hidden_dim,
                 embedding_dim,
                 heads=4,
                 dropout=0.0,
                 pool_layer=None):
        super().__init__()
        self.node_in_dim = node_in_dim
        self.edge_in_dim = edge_in_dim
        self.hidden_sizes = hidden_sizes
        self.gnn_output_dim = gnn_output_dim
        self.heads = heads
        self.dropout = dropout
        self.pool_layer = pool_layer

        # ---- message passing blocks ----
        self.gat_layers = nn.LayerList()
        self.gat_lns    = nn.LayerList()
        self.gat_gns    = nn.LayerList()

        last_hs = node_in_dim
        all_hss = 0

        for hs in hidden_sizes:
            self.gat_layers.append(EdgeGATLayer(last_hs, hs, edge_in_dim, heads=heads, dropout=dropout))
            self.gat_lns.append(nn.LayerNorm(hs))
            self.gat_gns.append(GraphNorm())
            last_hs = hs
            all_hss += hs

        # last GCN
        self.gcn_layer = SimpleGCNLayer(last_hs, gnn_output_dim)
        self.gcn_ln    = nn.LayerNorm(gnn_output_dim)
        self.gcn_gn    = GraphNorm()
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        # FCN head (add dropout to reduce overfit)
        self.fcn_head = nn.Sequential(
            nn.Linear(node_in_dim + all_hss+ gnn_output_dim, fcn_hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(fcn_hidden_dim),
            nn.Dropout(p=dropout),
            nn.Linear(fcn_hidden_dim, embedding_dim),
            nn.ReLU()
        )

    def get_node_embedding(self, graph, x, edge_index, edge_attr, num_nodes):
        each_step = [x]
        out = x

        for i, gat in enumerate(self.gat_layers):
            out = gat(out, edge_index, edge_attr, num_nodes)   # message passing
            out = self.gat_lns[i](out)                          # LN
            out = self.gat_gns[i](graph, out)                   # GraphNorm
            out = self.act(out)
            out = self.drop(out)
            each_step.append(out)

        out = self.gcn_layer(out, edge_index, num_nodes)
        out = self.gcn_ln(out)
        out = self.gcn_gn(graph, out)
        out = self.act(out)
        out = self.drop(out)
        each_step.append(out)

        h_cat = paddle.concat(each_step, axis=-1)
        node_emb = self.fcn_head(h_cat)
        return node_emb

    def forward(self, graph, x, edge_attr):
        edge_index = paddle.cast(graph.edges, 'int64')
        num_nodes = graph.num_nodes
        node_emb = self.get_node_embedding(graph, x, edge_index, edge_attr, num_nodes)
        graph_repr = MeanPool()(graph, node_emb) if self.pool_layer is None else self.pool_layer(graph, node_emb)
        return node_emb, graph_repr


class SimpleGCNLayer(nn.Layer):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lin = nn.Linear(in_dim, out_dim, bias_attr=False)

    def forward(self, x, edge_index, num_nodes):
        """
        x: [N, Din]
        edge_index: [E, 2]
        """
        N = num_nodes
        src = paddle.cast(edge_index[:, 0], 'int64')
        dst = paddle.cast(edge_index[:, 1], 'int64')

        h = self.lin(x)  # [N, Dout]

        # Aggregate source features at destination nodes.
        msg = paddle.index_select(h, src, axis=0)    # [E, Dout]
        out = SparseEdgeTransformer._segment_sum(msg, dst, N)  # [N, Dout]

        # Normalize by node degree.
        one = paddle.ones([edge_index.shape[0]], dtype=out.dtype)
        deg = SparseEdgeTransformer._segment_sum(one, dst, N)  # [N]
        out = out / (deg.unsqueeze(-1) + 1e-12)

        # Residual connection.
        if self.in_dim == self.out_dim:
            out = out + x
        return out


class GeoGNNModel(nn.Layer):
    """
    The GeoGNN Model used in GEM.

    Args:
        model_config(dict): a dict of model configurations.
    """
    def __init__(self, model_config={}):
        super(GeoGNNModel, self).__init__()

        self.embed_dim = model_config.get('embed_dim', 32)
        self.dropout_rate = model_config.get('dropout_rate', 0.2)
        # SIMG can use a different dropout from the GeoGNN atom-bond/bond-angle blocks.
        self.simg_dropout_rate = model_config.get('simg_dropout_rate', self.dropout_rate)
        self.layer_num = model_config.get('layer_num', 8)
        self.readout = model_config.get('readout', 'mean')

        self.atom_names = model_config['atom_names']
        self.bond_names = model_config['bond_names']
        self.bond_float_names = model_config['bond_float_names']
        self.bond_angle_float_names = model_config['bond_angle_float_names']

        self.init_atom_embedding = AtomEmbedding(self.atom_names, self.embed_dim)
        self.init_bond_embedding = BondEmbedding(self.bond_names, self.embed_dim)
        self.init_bond_float_rbf = BondFloatRBF(self.bond_float_names, self.embed_dim)
        
        self.simg_node_dim  = model_config.get('simg_node_dim', 55)
        self.simg_edge_dim  = model_config.get('simg_edge_dim', 36) 
        self.simg_layer_num = model_config.get('simg_layer_num', 2)
        
        self._simg_node_keys = None
        self._simg_edge_keys = None
        self.simg_prenorm_x = nn.LayerNorm(self.simg_node_dim)
        self.simg_prenorm_e = nn.LayerNorm(self.simg_edge_dim)
        self.simg_proj_x = nn.Sequential(
            nn.Linear(self.simg_node_dim, self.embed_dim), nn.GELU(),
            nn.Dropout(self.simg_dropout_rate), nn.Linear(self.embed_dim, self.embed_dim))
        self.simg_proj_e = nn.Sequential(
            nn.Linear(self.simg_edge_dim, self.embed_dim), nn.GELU(),
            nn.Dropout(self.simg_dropout_rate), nn.Linear(self.embed_dim, self.embed_dim))
        self.simg_pool = MeanPool()

        # Current SIMGResEncoder depth is controlled by simg_hidden_sizes
        # plus the final SimpleGCNLayer. Example: [96, 96, 96] = 3 EdgeGAT
        # blocks + 1 GCN block. This is intentionally separated from layer_num.
        if 'simg_hidden_sizes' in model_config:
            self.simg_hidden_sizes = model_config['simg_hidden_sizes']
        else:
            # Interpret simg_layer_num as the total SIMG message-passing depth.
            # SIMGResEncoder has len(simg_hidden_sizes) EdgeGAT blocks + 1 final GCN block.
            # Therefore simg_layer_num=3 -> [embed_dim, embed_dim] + final GCN.
            simg_total_layers = int(model_config.get('simg_layer_num', 3))
            self.simg_hidden_sizes = [self.embed_dim] * max(simg_total_layers - 1, 1)
        self.simg_gnn_output_dim = model_config.get(
            'simg_gnn_output_dim', self.embed_dim
        )
        self.simg_fcn_hidden_dim = model_config.get(
            'simg_fcn_hidden_dim', self.embed_dim * 2
        )
        self.simg_embedding_dim = model_config.get(
            'simg_embedding_dim', self.embed_dim
        )
        self.simg_heads = model_config.get('simg_heads', 4)

        self.simg_encoder = SIMGResEncoder(
            node_in_dim=self.embed_dim,
            edge_in_dim=self.embed_dim,
            hidden_sizes=self.simg_hidden_sizes,
            gnn_output_dim=self.simg_gnn_output_dim,
            fcn_hidden_dim=self.simg_fcn_hidden_dim,
            embedding_dim=self.simg_embedding_dim,
            heads=self.simg_heads,
            dropout=self.simg_dropout_rate,
            pool_layer=self.simg_pool
        )
        
        self.bond_embedding_list = nn.LayerList()
        self.bond_float_rbf_list = nn.LayerList()
        self.bond_angle_float_rbf_list = nn.LayerList()
        self.atom_bond_block_list = nn.LayerList()
        self.bond_angle_block_list = nn.LayerList()
        for layer_id in range(self.layer_num):
            self.bond_embedding_list.append(
                    BondEmbedding(self.bond_names, self.embed_dim))
            self.bond_float_rbf_list.append(
                    BondFloatRBF(self.bond_float_names, self.embed_dim))
            self.bond_angle_float_rbf_list.append(
                    BondAngleFloatRBF(self.bond_angle_float_names, self.embed_dim))
            self.atom_bond_block_list.append(
                    GeoGNNBlock(self.embed_dim, self.dropout_rate, last_act=(layer_id != self.layer_num - 1)))
            self.bond_angle_block_list.append(
                    GeoGNNBlock(self.embed_dim, self.dropout_rate, last_act=(layer_id != self.layer_num - 1)))
        
        if self.readout == 'mean':
            self.graph_pool = MeanPool()
        else:
            self.graph_pool = AttnPool(self.embed_dim)

        print('[GeoGNNModel] embed_dim:%s' % self.embed_dim)
        print('[GeoGNNModel] dropout_rate:%s' % self.dropout_rate)
        print('[GeoGNNModel] simg_dropout_rate:%s' % self.simg_dropout_rate)
        print('[GeoGNNModel] layer_num:%s' % self.layer_num)
        print('[GeoGNNModel] simg_hidden_sizes:%s' % str(self.simg_hidden_sizes))
        print('[GeoGNNModel] simg_embedding_dim:%s' % self.simg_embedding_dim)
        print('[GeoGNNModel] readout:%s' % self.readout)
        print('[GeoGNNModel] atom_names:%s' % str(self.atom_names))
        print('[GeoGNNModel] bond_names:%s' % str(self.bond_names))
        print('[GeoGNNModel] bond_float_names:%s' % str(self.bond_float_names))
        print('[GeoGNNModel] bond_angle_float_names:%s' % str(self.bond_angle_float_names))

    @property
    def node_dim(self):
        """the out dim of graph_repr"""
        return self.embed_dim

    @property
    def graph_dim(self):
        """the out dim of GeoGNN graph_repr"""
        return self.embed_dim

    @property
    def simg_graph_dim(self):
        """the out dim of SIMG graph_repr"""
        return self.simg_embedding_dim

    
    def forward(self, atom_bond_graph, bond_angle_graph=None, simg_graph=None):
        """
        Build the network.
        """
        
        node_hidden = self.init_atom_embedding(atom_bond_graph.node_feat)
        bond_embed = self.init_bond_embedding(atom_bond_graph.edge_feat)
        edge_hidden = bond_embed + self.init_bond_float_rbf(atom_bond_graph.edge_feat)
        
        node_hidden_list = [node_hidden]
        edge_hidden_list = [edge_hidden]

        for layer_id in range(self.layer_num):
            node_hidden = self.atom_bond_block_list[layer_id](
                    atom_bond_graph,
                    node_hidden_list[layer_id],
                    edge_hidden_list[layer_id])

            # edge embedding for next layer
            cur_edge_hidden = self.bond_embedding_list[layer_id](atom_bond_graph.edge_feat)
            cur_edge_hidden = cur_edge_hidden + self.bond_float_rbf_list[layer_id](atom_bond_graph.edge_feat)

            if bond_angle_graph is not None:
                cur_angle_hidden = self.bond_angle_float_rbf_list[layer_id](bond_angle_graph.edge_feat)
                edge_hidden = self.bond_angle_block_list[layer_id](
                        bond_angle_graph,
                        cur_edge_hidden,
                        cur_angle_hidden)
            else:
                # solvent graph path: no bond-angle graph
                edge_hidden = cur_edge_hidden

            node_hidden_list.append(node_hidden)
            edge_hidden_list.append(edge_hidden)
        
        node_repr = node_hidden_list[-1]
        edge_repr = edge_hidden_list[-1]
        graph_repr = self.graph_pool(atom_bond_graph, node_repr)

        # default: allow simg_graph=None (e.g., solvent graph).
        # If SIMG embedding dim differs from GeoGNN dim, create a matching zero tensor.
        if self.simg_embedding_dim == self.embed_dim:
            simg_graph_repr = paddle.zeros_like(graph_repr)
        else:
            simg_graph_repr = paddle.zeros(
                [graph_repr.shape[0], self.simg_embedding_dim],
                dtype=graph_repr.dtype
            )


        if simg_graph is not None:
            if self._simg_node_keys is None or self._simg_edge_keys is None:
                self._simg_node_keys = sorted(
                    [k for k in simg_graph.node_feat if k.startswith('simg_x_')],
                    key=lambda k: int(k.rsplit('_', 1)[-1]))
                self._simg_edge_keys = sorted(
                    [k for k in simg_graph.edge_feat if k.startswith('simg_e_')],
                    key=lambda k: int(k.rsplit('_', 1)[-1]))
            x = paddle.concat([simg_graph.node_feat[k] for k in self._simg_node_keys], axis=1)  
            e = paddle.concat([simg_graph.edge_feat[k] for k in self._simg_edge_keys], axis=1)
            h = self.simg_prenorm_x(x)
            f = self.simg_prenorm_e(e)
            h0 = self.simg_proj_x(h)
            f0  = self.simg_proj_e(f)
            _, simg_graph_repr = self.simg_encoder(
                simg_graph, h0, f0)

            

        return node_repr, edge_repr, graph_repr, simg_graph_repr


class GeoPredModel(nn.Layer):
    """tbd"""
    def __init__(self, model_config, compound_encoder):
        super(GeoPredModel, self).__init__()
        self.compound_encoder = compound_encoder
        
        self.hidden_size = model_config['hidden_size']
        self.dropout_rate = model_config['dropout_rate']
        self.act = model_config['act']
        self.pretrain_tasks = model_config['pretrain_tasks']
        
        # context mask
        if 'Cm' in self.pretrain_tasks:
            self.Cm_vocab = model_config['Cm_vocab']
            self.Cm_linear = nn.Linear(compound_encoder.embed_dim, self.Cm_vocab + 3)
            self.Cm_loss = nn.CrossEntropyLoss()
        # functinal group
        self.Fg_linear = nn.Linear(compound_encoder.embed_dim, model_config['Fg_size']) # 494
        self.Fg_loss = nn.BCEWithLogitsLoss()
        # bond angle with regression
        if 'Bar' in self.pretrain_tasks:
            self.Bar_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    act=self.act,
                    in_size=compound_encoder.embed_dim * 3,
                    out_size=1,
                    dropout_rate=self.dropout_rate)
            self.Bar_loss = nn.SmoothL1Loss()
        # bond length with regression
        if 'Blr' in self.pretrain_tasks:
            self.Blr_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    act=self.act,
                    in_size=compound_encoder.embed_dim * 2,
                    out_size=1,
                    dropout_rate=self.dropout_rate)
            self.Blr_loss = nn.SmoothL1Loss()
        # atom distance with classification
        if 'Adc' in self.pretrain_tasks:
            self.Adc_vocab = model_config['Adc_vocab']
            self.Adc_mlp = MLP(2,
                    hidden_size=self.hidden_size,
                    in_size=self.compound_encoder.embed_dim * 2,
                    act=self.act,
                    out_size=self.Adc_vocab + 3,
                    dropout_rate=self.dropout_rate)
            self.Adc_loss = nn.CrossEntropyLoss()

        print('[GeoPredModel] pretrain_tasks:%s' % str(self.pretrain_tasks))

    def _get_Cm_loss(self, feed_dict, node_repr):
        masked_node_repr = paddle.gather(node_repr, feed_dict['Cm_node_i'])
        logits = self.Cm_linear(masked_node_repr)
        loss = self.Cm_loss(logits, feed_dict['Cm_context_id'])
        return loss

    def _get_Fg_loss(self, feed_dict, graph_repr):
        fg_label = paddle.concat(
                [feed_dict['Fg_morgan'], 
                feed_dict['Fg_daylight'], 
                feed_dict['Fg_maccs']], 1)
        logits = self.Fg_linear(graph_repr)
        loss = self.Fg_loss(logits, fg_label)
        return loss

    def _get_Bar_loss(self, feed_dict, node_repr):
        node_i_repr = paddle.gather(node_repr, feed_dict['Ba_node_i'])
        node_j_repr = paddle.gather(node_repr, feed_dict['Ba_node_j'])
        node_k_repr = paddle.gather(node_repr, feed_dict['Ba_node_k'])
        node_ijk_repr = paddle.concat([node_i_repr, node_j_repr, node_k_repr], 1)
        pred = self.Bar_mlp(node_ijk_repr)
        loss = self.Bar_loss(pred, feed_dict['Ba_bond_angle'] / np.pi)
        return loss

    def _get_Blr_loss(self, feed_dict, node_repr):
        node_i_repr = paddle.gather(node_repr, feed_dict['Bl_node_i'])
        node_j_repr = paddle.gather(node_repr, feed_dict['Bl_node_j'])
        node_ij_repr = paddle.concat([node_i_repr, node_j_repr], 1)
        pred = self.Blr_mlp(node_ij_repr)
        loss = self.Blr_loss(pred, feed_dict['Bl_bond_length'])
        return loss

    def _get_Adc_loss(self, feed_dict, node_repr):
        node_i_repr = paddle.gather(node_repr, feed_dict['Ad_node_i'])
        node_j_repr = paddle.gather(node_repr, feed_dict['Ad_node_j'])
        node_ij_repr = paddle.concat([node_i_repr, node_j_repr], 1)
        logits = self.Adc_mlp.forward(node_ij_repr)
        atom_dist = paddle.clip(feed_dict['Ad_atom_dist'], 0.0, 20.0)
        atom_dist_id = paddle.cast(atom_dist / 20.0 * self.Adc_vocab, 'int64')
        loss = self.Adc_loss(logits, atom_dist_id)
        return loss

    def forward(self, graph_dict, feed_dict, return_subloss=False):
        """
        Build the network.
        """
        node_repr, edge_repr, graph_repr = self.compound_encoder.forward(
                graph_dict['atom_bond_graph'], graph_dict['bond_angle_graph'])
        masked_node_repr, masked_edge_repr, masked_graph_repr = self.compound_encoder.forward(
                graph_dict['masked_atom_bond_graph'], graph_dict['masked_bond_angle_graph'])

        sub_losses = {}
        if 'Cm' in self.pretrain_tasks:
            sub_losses['Cm_loss'] = self._get_Cm_loss(feed_dict, node_repr)
            sub_losses['Cm_loss'] += self._get_Cm_loss(feed_dict, masked_node_repr)
        if 'Fg' in self.pretrain_tasks:
            sub_losses['Fg_loss'] = self._get_Fg_loss(feed_dict, graph_repr)
            sub_losses['Fg_loss'] += self._get_Fg_loss(feed_dict, masked_graph_repr)
        if 'Bar' in self.pretrain_tasks:
            sub_losses['Bar_loss'] = self._get_Bar_loss(feed_dict, node_repr)
            sub_losses['Bar_loss'] += self._get_Bar_loss(feed_dict, masked_node_repr)
        if 'Blr' in self.pretrain_tasks:
            sub_losses['Blr_loss'] = self._get_Blr_loss(feed_dict, node_repr)
            sub_losses['Blr_loss'] += self._get_Blr_loss(feed_dict, masked_node_repr)
        if 'Adc' in self.pretrain_tasks:
            sub_losses['Adc_loss'] = self._get_Adc_loss(feed_dict, node_repr)
            sub_losses['Adc_loss'] += self._get_Adc_loss(feed_dict, masked_node_repr)

        loss = 0
        for name in sub_losses:
            loss += sub_losses[name]
        if return_subloss:
            return loss, sub_losses
        else:
            return loss
