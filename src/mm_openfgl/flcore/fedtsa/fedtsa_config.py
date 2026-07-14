"""
Default hyperparameters for FedTSA.

Kept inside the FedTSA module to avoid modifying global configs.
"""

config = {
    # Clustering
    "fedtsa_num_clusters": 3,
    "fedtsa_recluster_interval": 5,
    "fedtsa_prune_rates": [1.0, 0.8, 0.6],
    "fedtsa_cluster_strategy": "quantile",  # "quantile" or "ratio"
    # Proxy runtime estimation
    "fedtsa_use_runtime_proxy": True,
    "fedtsa_proxy_smoothing": 0.6,  # EMA for per-client runtime
    # Stage-2 DML
    "fedtsa_temperature": 5.0,
    "fedtsa_dml_epochs": 1,
    "fedtsa_dml_lr": None,
    "fedtsa_kl_weight": 1.0,
    "fedtsa_use_ce": False,
    "fedtsa_ce_weight": 0.2,
    # Synthetic data (local adaptation)
    "fedtsa_synthetic_size": 256,
    "fedtsa_synthetic_source": "server_data",  # "server_data" or "client_data"
}


def get_param(args, name):
    val = getattr(args, name, None)
    if val is None:
        return config[name]
    return val