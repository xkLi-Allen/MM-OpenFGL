config = {
    "num_experts": 4,
    "expert_hidden_dim": 256,
    "router_temperature": 0.1,
    "router_momentum": 0.1,
    "pretrain_lr": 1e-3,
    "pretrain_weight_decay": 5e-4,
    "local_pretrain_epochs": 10,
    "edge_samples": 512,
    "neg_samples": 512,
    "edge_loss_weight": 1.0,
    "feat_align_weight": 0.5,
}
