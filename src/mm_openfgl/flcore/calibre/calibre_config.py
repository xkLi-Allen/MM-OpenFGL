"""
Default hyperparameters for Calibre.

These defaults live inside the Calibre module to avoid modifying global configs.
"""

config = {
    # Contrastive loss
    "calibre_temperature": 0.5,
    "calibre_ssl_weight": 1.0,
    # Prototype regularizers
    "calibre_proto_clusters": 10,
    "calibre_proto_weight_lp": 1.0,
    "calibre_proto_weight_ln": 1.0,
    # Projector
    "calibre_proj_hidden_dim": 128,
    "calibre_proj_out_dim": 128,
    "calibre_proj_lr": None,
    # Sampling for efficiency
    "calibre_max_samples": 1024,
    "calibre_view_dropout": 0.2,
    # Divergence weighting mode: "divergence" or "samples_divergence"
    "calibre_weight_mode": "samples_divergence",
    "calibre_divergence_eps": 1e-6,
}


def get_param(args, name):
    val = getattr(args, name, None)
    if val is None:
        return config[name]
    return val