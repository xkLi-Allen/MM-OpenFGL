




def load_client(args, client_id, data, data_dir, message_pool, device):
    if args.fl_algorithm == "graphclip":
        from mm_openfgl.flcore.graphclip.client import GraphCLIPClient
        return GraphCLIPClient(args, client_id, data, data_dir, message_pool, device)