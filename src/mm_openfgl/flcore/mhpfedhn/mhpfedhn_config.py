supported_heads = ["tau"]


config = {
    "embed_dim": 64,
    "embed_init_std": 0.02,
    "hn_hidden_dim": 128,
    "hn_layers": 3,
    "hn_dropout": 0.1,
    "hn_out_dim": 3072,
    "hn_lr": 2e-4,
    "embed_lr": 2e-4,
    "loss_weight": 1.0,
    "use_sample_weight": True,
    "delta_apply_scale": 0.1,
    "delta_clip_norm": 5.0,
    "head_share_mode": "tau",
    "warmup_rounds": 0,
    "use_global": False,
    "global_model_name": None,
    "global_hid_dim": 32,
    "global_num_layers": 2,
    "global_lr": 2e-4,
    "global_epochs": 1,
    "local_epochs": 30,
    "local_lr": 1e-3,
    "local_weight_decay": 5e-4,
    "global_loss_weight": 1.0,
    "distill_weight": 0.1,
    "distill_temperature": 10.0,
}

assert config["head_share_mode"] in supported_heads, "Invalid head_share_mode for MH-pFedHN."
