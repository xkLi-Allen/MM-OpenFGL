supported_similarity = ["cosine"]

config = {
    "ema_alpha": 0.5,
    "temperature": 0.5,
    "noise_scale": 1e-4,
    "grad_subsample_ratio": 0.4,
    "grad_interval": 1,
    "grad_batch_size": 256,
    "grad_projection_dim": 256,
    "grad_projection_seed": 2025,
    "similarity": "cosine",
    "enable_adapter": True,
    "adapter_rank": 16,
    "adapter_beta_init": 0.0,
    "adapter_seed": 2025,
}

assert config["similarity"] in supported_similarity, "Invalid similarity metric for FedMosaic."
