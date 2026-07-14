supported_graph_generator = ["mlp"]

config = {
    # graphless client setting
    "graphless_ratio": 0.5,
    "graphless_clients": None,  # list of client ids, overrides graphless_ratio if provided

    # feature encoder (MLP) settings
    "encoder_hidden_dim": 64,
    "encoder_num_layers": 2,
    "encoder_dropout": 0.5,
    "lr_encoder": 0.01,

    # graph learner settings
    "graph_generator": "mlp",
    "graph_hidden_dim": 64,
    "graph_out_dim": 64,
    "graph_num_layers": 2,
    "graph_dropout": 0.5,
    "knn_k": 8,
    "symmetric": True,
    "self_loop": False,
    "lr_graph": 0.001,

    # losses
    "cl_temperature": 0.2,
    "kd_temperature": 1.0,
    "lambda_kd": 1.0,
}

assert config["graph_generator"] in supported_graph_generator, "Invalid graph_generator for FedGLS algorithm."
