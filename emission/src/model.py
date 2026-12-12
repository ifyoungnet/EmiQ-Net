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
Downstream model with three separated branches:
- Solute: its own GeoGNN encoder, using atom-bond graph + bond-angle graph + SIMG graph.
- Solvent: its own GeoGNN encoder, using atom-bond graph only.
- SIMG: encoded inside the solute encoder, then FiLM-conditioned by solvent.
Fusion: global learnable softmax weights over [solute_ab, simg_conditioned_by_solvent, solvent_ab].
"""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from pahelix.networks.basic_block import MLP


class Identity(nn.Layer):
    def forward(self, x):
        return x


class DownstreamModel(nn.Layer):
    """Emission-wavelength regression model: linear output, no Sigmoid constraint."""

    def __init__(self, model_config, solute_encoder, solvent_encoder=None):
        super().__init__()

        self.num_tasks = model_config['num_tasks']
        self.solute_encoder = solute_encoder
        self.solvent_encoder = solvent_encoder if solvent_encoder is not None else solute_encoder

        # Keep this alias for older training / saving code compatibility.
        self.compound_encoder = self.solute_encoder

        self.solute_graph_dim = self.solute_encoder.graph_dim
        self.solvent_graph_dim = self.solvent_encoder.graph_dim
        self.simg_graph_dim = getattr(self.solute_encoder, 'simg_graph_dim', self.solute_graph_dim)

        # Common fusion dimension. If not given, use the largest branch dim.
        self.fusion_dim = int(model_config.get(
            'fusion_dim',
            max(self.solute_graph_dim, self.solvent_graph_dim, self.simg_graph_dim)
        ))

        self.proj_ab = nn.Linear(self.solute_graph_dim, self.fusion_dim) \
            if self.solute_graph_dim != self.fusion_dim else Identity()
        self.proj_simg = nn.Linear(self.simg_graph_dim, self.fusion_dim) \
            if self.simg_graph_dim != self.fusion_dim else Identity()
        self.proj_solv = nn.Linear(self.solvent_graph_dim, self.fusion_dim) \
            if self.solvent_graph_dim != self.fusion_dim else Identity()

        self.norm_ab = nn.LayerNorm(self.fusion_dim)
        self.norm_simg = nn.LayerNorm(self.fusion_dim)
        self.norm_solv = nn.LayerNorm(self.fusion_dim)
        self.norm_simg_cond = nn.LayerNorm(self.fusion_dim)

        # FiLM-style conditioning: simg <- conditioned by solvent graph repr.
        self.simg_film_scale = float(model_config.get('simg_film_scale', 0.3))
        self.simg_gamma = nn.Linear(self.fusion_dim, self.fusion_dim)
        self.simg_beta = nn.Linear(self.fusion_dim, self.fusion_dim)
        with paddle.no_grad():
            # Zero init keeps initial behavior close to unconditioned SIMG,
            # but the scale allows stronger conditioning after learning.
            self.simg_gamma.weight.set_value(paddle.zeros_like(self.simg_gamma.weight))
            self.simg_gamma.bias.set_value(paddle.zeros_like(self.simg_gamma.bias))
            self.simg_beta.weight.set_value(paddle.zeros_like(self.simg_beta.weight))
            self.simg_beta.bias.set_value(paddle.zeros_like(self.simg_beta.bias))

        # Global learnable fusion logits shared by all samples.
        # Order: [solute_ab, simg_cond, solvent_ab]. Softmax is applied in forward().
        self.use_simg = bool(model_config.get('use_simg', True))
        fusion_weight_init = model_config.get('fusion_weight_init', [0.0, 0.3, 0.1])
        if len(fusion_weight_init) != 3:
            raise ValueError("fusion_weight_init must have exactly 3 values: [solute_ab, simg_cond, solvent_ab]")
        self.fusion_logits = self.create_parameter(
            shape=[3],
            dtype='float32',
            default_initializer=nn.initializer.Constant(0.0),
        )
        with paddle.no_grad():
            self.fusion_logits.set_value(
                paddle.to_tensor(fusion_weight_init, dtype='float32')
            )

        self.mlp = MLP(
            model_config['layer_num'],
            in_size=self.fusion_dim,
            hidden_size=model_config['hidden_size'],
            out_size=self.num_tasks,
            act=model_config['act'],
            dropout_rate=model_config['dropout_rate'],
        )

        # For emission wavelength regression, keep the output linear.
        # Do NOT use Sigmoid here; wavelength labels are usually in nm, not [0, 1].
        self.last_fusion_weights = None
        # Kept for older training logs/checkpoints that inspect this attribute.
        self.last_gate_weights = None

    def forward(self, atom_bond_graphs, bond_angle_graphs, simg_graphs, solv_atom_bond_graphs):
        # Solute branch: atom-bond graph + bond-angle graph + SIMG graph.
        # This keeps the original "molecular graph + geometric graph + SIMG" design.
        _, _, solute_graph_repr, simg_graph_repr = self.solute_encoder(
            atom_bond_graphs, bond_angle_graphs, simg_graphs
        )

        # Solvent branch: independent encoder, atom-bond graph only.
        _, _, solv_graph_repr, _ = self.solvent_encoder(
            solv_atom_bond_graphs, None, None
        )

        ab = self.norm_ab(self.proj_ab(solute_graph_repr))
        simg = self.norm_simg(self.proj_simg(simg_graph_repr))
        solv = self.norm_solv(self.proj_solv(solv_graph_repr))
        if not self.use_simg:
            simg = paddle.zeros_like(simg)

        gamma = self.simg_film_scale * paddle.tanh(self.simg_gamma(solv))
        beta = self.simg_film_scale * self.simg_beta(solv)
        simg_cond = self.norm_simg_cond(simg * (1.0 + gamma) + beta)

        # Global learnable fusion weights shared by the whole batch/model.
        w = F.softmax(self.fusion_logits, axis=0)  # [3], order: [solute, simg, solvent]
        self.last_fusion_weights = w
        self.last_gate_weights = w

        fused = (
            w[0] * ab +
            w[1] * simg_cond +
            w[2] * solv
        )

        # Linear regression output for emission wavelength.
        # The prediction is not constrained to [0, 1].
        pred = self.mlp(fused)
        return pred
