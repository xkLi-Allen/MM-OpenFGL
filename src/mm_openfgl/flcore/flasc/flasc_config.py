"""
Default hyperparameters for FLASC (sparse communication).

These defaults live inside the FLASC module to avoid modifying global configs.
"""

config = {
    "flasc_dl_density": 1.0,
    "flasc_dl_density_decay": 1.0,
    "flasc_ul_density": 1.0,
    "flasc_ul_density_decay": 1.0,
    "flasc_decay_freq": 1,
    "flasc_l2_clip_norm": 0.0,
    "flasc_noise_multiplier": 0.0,
    "flasc_param_scope": "all",
    "flasc_client_freeze": False,
}


def get_param(args, name):
    val = getattr(args, name, None)
    if val is None:
        return config[name]
    return val
