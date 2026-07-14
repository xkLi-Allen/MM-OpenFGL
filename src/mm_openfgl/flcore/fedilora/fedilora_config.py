"""
Default hyperparameters for FediLoRA.

These defaults live inside the method module to avoid modifying global configs.
"""

config = {
    "fedilora_param_scope": "lora",
    "fedilora_rank_mode": "uniform",
    "fedilora_client_ranks": None,
    "fedilora_min_rank": 4,
    "fedilora_max_rank": 32,
    "fedilora_rank_seed": 2025,
    "fedilora_edit_enabled": True,
    "fedilora_edit_topk": 1,
    "fedilora_similarity_eps": 1e-8,
    "fedilora_similarity_clamp": True,
}


def get_param(args, name):
    val = getattr(args, name, None)
    if val is None:
        return config[name]
    return val
