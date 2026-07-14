supported_sim_metric = ["cos", "dot"]


config = {
    "topk": 20,
    "smooth": 0.1,
    "sparse": 0.1,
    "graph_skip": 0.0,
    "sim_metric": "cos",
    "proj_dim": 64,
    "dropout": 0.1,
    "max_nodes_for_dense": 5000,
}

assert config["sim_metric"] in supported_sim_metric, "Invalid value of argument 'sim_metric' for FedHERO algorithm."
