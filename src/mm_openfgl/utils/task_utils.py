from pyexpat import model
from torch_geometric.nn.pool import *



def load_node_edge_level_default_model(args, input_dim, output_dim, v_feat_dim, t_feat_dim, device ,num_nodes=0, client_id=None):
    """
    Load the default model for node and edge level tasks.

    Args:
        args (Namespace): Arguments containing model configurations.
        input_dim (int): Dimension of the input features.
        output_dim (int): Dimension of the output features.
        client_id (int, optional): ID of the client in federated learning. Defaults to None.

    Returns:
        torch.nn.Module: The initialized model.
    """
    if client_id is None: # server
        model_name = args.model[0]
    else: # client
        if len(args.model) > 1:
            model_id = int(len(args.model) * client_id / args.num_clients)
            model_name = args.model[model_id]
        else:
            model_name = args.model[0]
    if model_name == "gcn":
        from mm_openfgl.model.gcn import GCN
        return GCN(input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "mlp":
        from mm_openfgl.model.mlp import MLP
        return MLP(input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "gat":
        from mm_openfgl.model.gat import GAT
        return GAT(input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "MMGCN":
        from mm_openfgl.model.MMGCN import MMGCN
        return MMGCN(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, num_nodes=num_nodes, aggr_mode="mean", concate=True, num_layers=args.num_layers, has_id=True, dim_x=args.hid_dim, output_dim=output_dim,device=device)
    elif model_name == "MGAT":
        from mm_openfgl.model.MGAT import MGAT
        return MGAT(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, num_nodes=num_nodes, num_layers=args.num_layers, dim_x=args.hid_dim, output_dim=output_dim,device=device)
    elif model_name == "UniGraph2":
        from mm_openfgl.model.UniGraph2 import UniGraph2
        return UniGraph2(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, hidden_dim=args.hid_dim, output_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "GSMN":
        from mm_openfgl.model.GSMN import GSMN
        return GSMN(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, num_nodes=num_nodes, hidden_dim=args.hid_dim, out_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "MHGAT":
        from mm_openfgl.model.MHGAT import MHGAT
        return MHGAT(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, hidden_dim=args.hid_dim, out_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout, num_nodes=num_nodes, device=device)
    elif model_name == "MGNet":
        from mm_openfgl.model.MGNet import MGNet
        return MGNet(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, num_nodes=num_nodes, hidden_dim=args.hid_dim, out_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "RevGAT":
        from mm_openfgl.model.REVGAT import RevGAT
        return RevGAT(v_feat_dim=v_feat_dim, t_feat_dim=t_feat_dim, num_nodes=num_nodes, hidden_dim=args.hid_dim, out_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout)
    elif model_name == "graph_transformer":
        from mm_openfgl.model.graph_transformer import GraphTransformer
        heads = getattr(args, "gt_heads", 4)
        return GraphTransformer(input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim, num_layers=args.num_layers, dropout=args.dropout, heads=heads)
    elif model_name == "swapgt":
        from mm_openfgl.model.swapgt import SwapGT
        return SwapGT(
            input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim,
            num_layers=args.num_layers, dropout=args.dropout,
            heads=getattr(args, "swapgt_heads", 4),
            token_k=getattr(args, "swapgt_token_k", 8),
            num_aug=getattr(args, "swapgt_num_aug", 2),
            swap_steps=getattr(args, "swapgt_swap_steps", 2),
            swap_prob=getattr(args, "swapgt_swap_prob", 0.5),
            topo_steps=getattr(args, "swapgt_topo_steps", 4),
            topo_alpha=getattr(args, "swapgt_topo_alpha", 0.5),
            fuse_alpha=getattr(args, "swapgt_fuse_alpha", 0.5),
            center_loss_weight=getattr(args, "swapgt_center_loss_weight", 0.1),
            use_center_loss=getattr(args, "swapgt_use_center_loss", True),
            knn_chunk_size=getattr(args, "swapgt_knn_chunk_size", 1024),
            max_token_nodes=getattr(args, "swapgt_max_token_nodes", 20000),
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

