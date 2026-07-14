supported_embedding_pool = ["train", "val", "test", "all"]

config = {
    "embedding_pool": "train",
    "sheaf_hidden_dim": 64,
    "sheaf_out_dim": 64,
    "sheaf_layers": 2,
    "sheaf_dropout": 0.2,
    "hn_hidden_dim": 128,
    "hn_dropout": 0.3,
    "hn_lr": 1e-3,
    "server_lr": 1e-3,
    "loss_weight": 1.0,
    "use_global_fedavg": True,
    "edge_self_loop": True,
    "warmup_rounds": 2,
    "use_delta": True,
    "blend_alpha": 0.3,
    "normalize_embedding": True,
}

assert config["embedding_pool"] in supported_embedding_pool, (
    "Invalid value of argument 'embedding_pool' for FedSheafHN algorithm."
)
