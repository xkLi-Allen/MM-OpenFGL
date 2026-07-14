import argparse
import os
import re
import yaml
from types import SimpleNamespace

def load_yaml_to_namespace(file_path):
    with open(file_path, 'r') as file:
        config_dict = yaml.safe_load(file)
    
    # 将字典转换为嵌套的命名空间
    def dict_to_namespace(d):
        if isinstance(d, dict):
            return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
        elif isinstance(d, list):
            return [dict_to_namespace(x) for x in d]
        else:
            return d
    
    return dict_to_namespace(config_dict)


supported_scenario = ["topo_ava", "topo_un"]

supported_datasets = ["Movies","toys","grocery"]



supported_graph_fl_simulations = ["graph_fl_cross_domain", "graph_fl_label_skew", "graph_fl_topology_skew", "graph_fl_feature_skew"]
supported_subgraph_fl_simulations = [
    "subgraph_fl_label_skew",
    "subgraph_fl_louvain_plus",
    "subgraph_fl_metis_plus",
    "subgraph_fl_louvain",
    "subgraph_fl_metis",
    "rdpg"  # 添加 RDPG 策略
]

supported_graph_fl_task = ["graph_cls", "graph_reg"]
supported_subgraph_fl_task = ["node_cls", "link_pred", "node_clust", "modal_match", "modal_retrieval", "modal_align"]
supported_generation_task = ["g2text", "g2image"]


supported_fl_algorithm = ["isolate", "fedavg", "fedprox", "scaffold", "moon", "feddc", "fedproto", "fedtgp", "fedpub", "fedstar", "fedgta", "fedtad", "gcfl_plus", "fedsage_plus", "adafgl", "feddep", "fggp", "fgssl", "fedgl", "fiarse", "anygraph", "fedgc", "fedgm", "fediih", "ragraph", "fedmvp", "fedssp", "fml", "s2fgl", "fedlap", "fedspa", "mh-pflid", "gft", "graphclip", "unigraph2", "ofa"]


supported_metrics = ["accuracy", "precision", "f1", "recall", "auc", "ap", "clustering_accuracy", "nmi", "ari"]


supported_evaluation_modes = ["global_model_on_local_data", "global_model_on_global_data", "local_model_on_local_data", "local_model_on_global_data"]

supported_data_processing = ["raw", "random_feature_sparsity", "random_feature_noise", "random_topology_sparsity", "random_topology_noise", "random_label_sparsity", "random_label_noise"]




parser = argparse.ArgumentParser()

# environment settings
parser.add_argument("--use_cuda", type=bool, default=True)
parser.add_argument("--gpuid", type=int, default=1)
parser.add_argument("--seed", type=int, default=2024)

# global dataset settings 
parser.add_argument("--root", type=str, default="change_to_your_root_path")
parser.add_argument("--scenario", type=str, default="topo_ava", choices=supported_scenario)
parser.add_argument("--dataset_name", type=str, default="Movies")
parser.add_argument("--processing", type=str, default="raw", choices=supported_data_processing)
parser.add_argument("--processing_percentage", type=float, default=0.1)
parser.add_argument("--num_runs", type=int, default=3)
parser.add_argument("--pretrain_model_path", type=str, default="./model_weights")
parser.add_argument("--force_pretrain", type=bool, default=False)
parser.add_argument("--pretrain_datasets", type=str, default=None, help="Comma-separated dataset names for multi-dataset pretraining, e.g. 'Movies,Grocery,Toys'")
parser.add_argument("--modal", type=str, default="all", choices=["all", "vision", "text"])

# post_process: 
# random feature mask ratio
parser.add_argument("--feature_mask_prob", type=float, default=0.1)
# dp parameter: epsilon, support 1) random response for link
parser.add_argument("--dp_epsilon", type=float, default=0.)
# homo/hete random injection
parser.add_argument("--homo_injection_ratio", type=float, default=0.)
parser.add_argument("--hete_injection_ratio", type=float, default=0.)

# fl settings
parser.add_argument("--num_clients", type=int, default=5)
parser.add_argument("--num_rounds", type=int, default=10)
parser.add_argument("--fl_algorithm", type=str, default="fedavg", choices=supported_fl_algorithm)
parser.add_argument("--client_frac", type=float, default=1.0)


# simulation settings
parser.add_argument("--modal_iid", type=bool, default=True)
parser.add_argument("--modal_missing_ratio", type=float, default=0.0)
parser.add_argument("--missing_severity", type=float, default=1.0, help="Scale factor for missing ratio intensity.")
parser.add_argument("--missing_modal", type=str, default="random", choices=["random", "vision", "text"], help="Which modality to drop when modal missing is enabled.")
parser.add_argument("--missing_apply_level", type=str, default="client", choices=["client", "node"], help="Apply missing modality at client-level or node-level.")
parser.add_argument("--simulation_mode", type=str, default="subgraph_fl_louvain", choices=supported_graph_fl_simulations + supported_subgraph_fl_simulations)
parser.add_argument("--dirichlet_alpha", type=float, default=10)
parser.add_argument("--dirichlet_try_cnt", type=int, default=100)
parser.add_argument("--least_samples", type=int, default=5)
parser.add_argument("--louvain_resolution", type=float, default=1)
parser.add_argument("--louvain_delta", type=float, default=20, help="Maximum allowable difference in node counts between any two clients in the graph_fl_louvain simulation.")
parser.add_argument("--metis_num_coms", type=int, default=100)


# task settings
parser.add_argument("--task", type=str, default="node_cls", choices=supported_graph_fl_task + supported_subgraph_fl_task + supported_generation_task)
parser.add_argument("--num_clusters", type=int, default=7)
parser.add_argument("--task_config_path", type=str, default=None, help="Path to task-specific YAML config (e.g. g2text.yaml, g2image.yaml)")

# training settings
parser.add_argument("--train_val_test", type=str, default="default_split") # e.g., 0.2-0.4-0.4
parser.add_argument("--k_shot", type=int, default=-1, help="Per-class labeled seeds for few-shot local training; -1 keeps the default split.")
parser.add_argument("--k_hop", type=int, default=2, help="Neighborhood radius used to build the training subgraph around k-shot seeds.")
parser.add_argument("--num_epochs", type=int, default=10)
parser.add_argument("--dropout", type=float, default=0.5)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--optim", type=str, default="adam")
parser.add_argument("--weight_decay", type=float, default=5e-4)
parser.add_argument("--tau_weight", type=float, default=1.0, help="Consensus regularization strength for FedSSP.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--train_mode", type=str, default="original", choices=["original", "graphclip", "gft", "unigraph2", "ofa", "swapgt", "ragraph", "gqt", "gfse", "anygraph", "global"])

# pretrain settings
parser.add_argument("--num_pretrain_epochs", type=int, default=10)

# model settings
parser.add_argument("--model", type=str, default=[], action='append')
parser.add_argument("--num_layers", type=int, default=3)
parser.add_argument("--hid_dim", type=int, default=64)

# evaluation settings
parser.add_argument("--metrics", type=str, default=[], action='append')
parser.add_argument("--evaluation_mode", type=str, default="local_model_on_local_data", choices=supported_evaluation_modes)

# privacy
parser.add_argument("--dp_mech", type=str, default='no_dp')
parser.add_argument("--noise_scale", type=float, default=1.0)
parser.add_argument("--grad_clip", type=float, default=1.0)
parser.add_argument("--dp_q", type=float, default=0.1)
# for node-level and link-level prediction tasks
parser.add_argument("--max_degree", type=int, default=5)
parser.add_argument("--max_epsilon", type=float, default=20)

# debug
parser.add_argument("--debug", type=bool, default=False)
parser.add_argument("--log_root", type=str, default=None)
parser.add_argument("--log_name", type=str, default=None)
parser.add_argument("--comm_cost", type=bool, default=False)
parser.add_argument("--model_param", type=bool, default=False)

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

def _load_task_config(args):
    if args.task_config_path is not None:
        args.task_config = load_yaml_to_namespace(args.task_config_path)
    elif args.task in supported_generation_task:
        default_path = os.path.join(_CONFIG_DIR, "task", f"{args.task}.yaml")
        if os.path.exists(default_path):
            args.task_config = load_yaml_to_namespace(default_path)
        else:
            args.task_config = None
    else:
        args.task_config = None

args, _unknown = parser.parse_known_args()

dataset_config = load_yaml_to_namespace(os.path.join(_CONFIG_DIR, "dataset", f"{args.dataset_name}.yaml"))
args.dataset = dataset_config
_load_task_config(args)


def get_encoder_tag(dataset_cfg):
    """Extract encoder tag from the v_emb_path filename in a dataset config.

    Example:
        'Movies_image_Qwen2_VL_7B_Instruct_768d.npy' -> 'Qwen2_VL_7B_Instruct_768d'
        'Grocery_image_clip_vit_large_patch14_768d.npy' -> 'clip_vit_large_patch14_768d'
    """
    v_path = getattr(dataset_cfg, 'v_emb_path', '')
    fname = os.path.basename(v_path)
    m = re.match(r'^.+?_(?:image|text)_(.+)\.npy$', fname)
    if m:
        return m.group(1)
    return "unknown_encoder"


def get_args():
    args, _unknown = parser.parse_known_args()
    dataset_config = load_yaml_to_namespace(os.path.join(_CONFIG_DIR, "dataset", f"{args.dataset_name}.yaml"))
    args.dataset = dataset_config
    _load_task_config(args)
    return args