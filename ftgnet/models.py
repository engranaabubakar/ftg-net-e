"""FTG-Net (Flow GNN + Traffic GNN) and the FTG-Net-E base learner."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch_geometric.nn import BatchNorm, GCNConv, SAGEConv, global_mean_pool
from torch_geometric.utils import dropout_edge


@dataclass
class ModelConfig:
    conv: str = "gcn"             # traffic GNN layer: gcn | sage
    flow_hidden: int = 64         # Flow GNN GCN channels
    emb_dim: int = 8              # Flow GNN output = Traffic node feature size
    hidden: int = 64              # Traffic GNN channels (FTG-Net: 64; FTG-Net-E sweep: 128/256/512)
    layers: int = 3               # GCN layers per level
    dropout: float = 0.5
    flow_dropout: float = 0.0     # FTG-Net: 0; FTG-Net-E: 0.5 after each Flow GCN
    batchnorm: bool = False       # FTG-Net-E Traffic GNN uses batch norm
    stat_idx: list[int] = field(default_factory=list)  # pair stats concatenated to node features
    edge_keep: float = 1.0        # traffic-edge subsampling during training (ensemble subgraphs)


class FlowGNN(nn.Module):
    """3x (GCN + ReLU) on packet graphs -> global mean pool per flow graph -> FC."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dims = [1] + [cfg.flow_hidden] * cfg.layers
        self.convs = nn.ModuleList(GCNConv(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.fc = nn.Linear(cfg.flow_hidden, cfg.emb_dim)
        self.dropout = cfg.flow_dropout

    def forward(self, x, edge_index, pkt2flow, n_flows):
        for conv in self.convs:
            x = torch.relu(conv(x, edge_index))
            x = nn.functional.dropout(x, self.dropout, self.training)
        return self.fc(global_mean_pool(x, pkt2flow, size=n_flows))


class TrafficGNN(nn.Module):
    """3x (conv [+ BN] + ReLU + dropout) on the traffic graph -> per-node FC logit."""

    def __init__(self, in_dim: int, cfg: ModelConfig):
        super().__init__()
        conv = {"gcn": GCNConv, "sage": SAGEConv}[cfg.conv]
        dims = [in_dim] + [cfg.hidden] * cfg.layers
        self.convs = nn.ModuleList(conv(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(BatchNorm(cfg.hidden) if cfg.batchnorm else nn.Identity()
                                   for _ in range(cfg.layers))
        self.fc = nn.Linear(cfg.hidden, 1)
        self.dropout = cfg.dropout

    def forward(self, x, edge_index):
        for conv, norm in zip(self.convs, self.norms):
            x = torch.relu(norm(conv(x, edge_index)))
            x = nn.functional.dropout(x, self.dropout, self.training)
        return self.fc(x).squeeze(-1)  # logits; sigmoid gives the [0, 1] score


class FTGNet(nn.Module):
    """Hierarchical Flow-to-Traffic GNN. Flow and Traffic GNNs are trained end to end."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("stat_idx", torch.tensor(cfg.stat_idx, dtype=torch.long))
        self.flow = FlowGNN(cfg)
        self.traffic = TrafficGNN(cfg.emb_dim + len(cfg.stat_idx), cfg)

    def forward(self, batch) -> torch.Tensor:
        n = batch.y.size(0)
        h = self.flow(batch.x_pkt, batch.edge_index_pkt, batch.pkt2flow, n)
        if self.stat_idx.numel():
            h = torch.cat([h, batch.stats[:, self.stat_idx]], 1)
        ei = batch.edge_index
        if self.training and self.cfg.edge_keep < 1.0:
            ei, _ = dropout_edge(ei, p=1.0 - self.cfg.edge_keep, force_undirected=True)
        return self.traffic(h, ei)
