from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class FedGMConfig:
    reduction_rate: float = 0.84
    syn_node_ratio: float = 0.8
    op_epoche: int = 1000
    opti_pge_epoche: int = 5
    opti_x_epoche: int = 15
    lr_feat: float = 1e-2
    lr_adj: float = 1e-2
    alpha: float = 0.0
    dis_metric: str = "mse"
    local_loss_ratio: float = 0.5
    reg_weight: float = 1e-3
    batch_size: int = 256
    num_layers: int = 3
    feat_type: str = "text"
    data_root: str = "./data/Movies"

    @classmethod
    def from_dict(cls, cfg_dict: Dict) -> "FedGMConfig":
        return cls(
            reduction_rate=cfg_dict.get("reduction_rate", 0.84),
            syn_node_ratio=cfg_dict.get("syn_node_ratio", 0.8),
            op_epoche=cfg_dict.get("op_epoche", 1000),
            opti_pge_epoche=cfg_dict.get("opti_pge_epoche", 5),
            opti_x_epoche=cfg_dict.get("opti_x_epoche", 15),
            lr_feat=cfg_dict.get("lr_feat", 1e-2),
            lr_adj=cfg_dict.get("lr_adj", 1e-2),
            alpha=cfg_dict.get("alpha", 0.0),
            dis_metric=cfg_dict.get("dis_metric", "mse"),
            local_loss_ratio=cfg_dict.get("local_loss_ratio", 0.5),
            reg_weight=cfg_dict.get("reg_weight", 1e-3),
            batch_size=cfg_dict.get("batch_size", 256),
            num_layers=cfg_dict.get("num_layers", 3),
            feat_type=cfg_dict.get("feat_type", "text"),
            data_root=cfg_dict.get("data_root", "./data/Movies")
        )

fedgm_cfg = FedGMConfig()

def update_fedgm_config(cfg_dict: Dict):
    global fedgm_cfg
    fedgm_cfg = FedGMConfig.from_dict(cfg_dict)