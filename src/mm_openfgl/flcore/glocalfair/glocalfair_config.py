supported_constraint_masks = ["train", "val"]

config = {
    "tau_fnr": 0.1,
    "tau_fpr": 0.08,
    "gamma": 0.6,
    "num_clusters": 3,
    "kmeans_iters": 10,
    "fairness_weight": 1.0,
    "lambda_lr": 0.1,
    "lambda_init": 0.0,
    "lambda_max": 10.0,
    "constraint_mask": "val",
    "sensitive_attr_key": "sensitive_attr",
    "sensitive_attr_index": 0,
    "sensitive_attr_threshold": 0.5,
    "sensitive_attr_num_groups": 2,
}

assert config["constraint_mask"] in supported_constraint_masks, "Invalid constraint_mask for GLocalFair config."
