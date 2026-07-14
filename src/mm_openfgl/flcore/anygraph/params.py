import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="AnyGraph Parameters")
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--batch', default=4096, type=int)
    parser.add_argument('--epoch', default=100, type=int)
    parser.add_argument('--save_path', default='anygraph_model')
    parser.add_argument('--load_model', default=None)
    parser.add_argument('--data', default='anygraph_dataset', type=str)
    parser.add_argument('--data_dir', default='./data', type=str)
    parser.add_argument('--expert_num', default=8, type=int)
    parser.add_argument('--latdim', default=128, type=int)
    return parser.parse_args()

args = parse_args()