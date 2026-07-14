import os
import time
import random
import numpy as np
import torch
import mm_openfgl.configs.config as config
from mm_openfgl.trainers import load_trainer
def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


args = config.args
seed_everything(args.seed)
args.root = "your_data_root_path"


args.simulation_mode = "subgraph_fl_louvain"
args.task = "node_cls"
args.fl_algorithm = "fedavg"
args.model = ["gcn"]

args.metrics = ["accuracy"]


print(args)
for run_id in range(args.num_runs):
    trainer = load_trainer(args)
    trainer.train()
