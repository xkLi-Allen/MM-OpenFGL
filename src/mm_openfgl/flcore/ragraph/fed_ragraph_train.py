import torch
import argparse
from mm_openfgl.flcore.fed_ragraph.fed_ragraph_client import FedRAGraphClient
from mm_openfgl.flcore.fed_ragraph.fed_ragraph_server import FedRAGraphServer

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--n_rounds', type=int, default=50)
    parser.add_argument('--n_clients', type=int, default=10)
    parser.add_argument('--local_epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--n_feat', type=int, default=10)
    parser.add_argument('--n_class', type=int, default=3)
    parser.add_argument('--emb_size', type=int, default=256)
    parser.add_argument('--graph_hop', type=int, default=3)
    parser.add_argument('--finetune', action='store_true', default=True)
    parser.add_argument('--noise_finetune', action='store_true', default=False)
    parser.add_argument('--data_name', type=str, default='ENZYMES')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--pretrain_path', type=str, default='./modelset/model_ENZYMES.pkl')
    return parser.parse_args()

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    message_pool = {}
    global_data = {'data_name': args.data_name}

    clients = [
        FedRAGraphClient(args, cid, args.data_name, args.data_dir, message_pool, device)
        for cid in range(args.n_clients)
    ]
    server = FedRAGraphServer(args, global_data, args.data_dir, message_pool, device)

    for round_num in range(args.n_rounds):
        print(f"\n===== Round {round_num+1}/{args.n_rounds} =====")
        for client in clients:
            client.execute()
        server.execute()
        server.send_message()

if __name__ == '__main__':
    args = parse_args()
    train(args)