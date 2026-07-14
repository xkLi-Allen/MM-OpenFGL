import torch
import argparse
from mmopenfgl import Config
from mmopenfgl.runner import Runner
from mmopenfgl.datasets import ClientGraphDataset
from mmopenfgl.utils import setup_seed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/fedgc.yaml')
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    setup_seed(cfg.seed)

    dataset = ClientGraphDataset(
        root=cfg.data.data_dir,
        name=cfg.data.dataset_name,
        split_config=cfg.split,
        client_num=cfg.num_clients
    )
    dataset.preprocess()

    clients = [
        cfg.client.type(
            args=cfg,
            client_id=i,
            data=dataset.get_client_data(i),
            data_dir=cfg.data.data_dir,
            message_pool=cfg.message_pool,
            device=cfg.device
        ) for i in range(cfg.num_clients)
    ]

    server = cfg.server.type(
        args=cfg,
        global_data=dataset.get_global_data(),
        data_dir=cfg.data.data_dir,
        message_pool=cfg.message_pool,
        device=cfg.device
    )

    runner = Runner(server, cfg)
    runner.run()

if __name__ == '__main__':
    main()