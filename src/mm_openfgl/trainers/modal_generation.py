
from mm_openfgl.data.MAGB import load_MAGB,MAGB
from mm_openfgl.data.distributed_dataset_loader import ModalGenFGLDataset
from mm_openfgl.utils.modalgen_utils import load_client
from tqdm import tqdm

class ModalGenerationTrainer():
    
    def __init__(self,args):
        self.args = args
        self.message_pool = {}
        # df, train_idx, val_idx, test_idx = load_MAGB(args.dataset.name, args.dataset.data_root, split_seed=42)

        fgl_dataset = ModalGenFGLDataset(args)
        self.clients = [load_client(args, client_id, fgl_dataset.magb_data[client_id], fgl_dataset.data_dir, self.message_pool, args.device) for client_id in range(args.num_clients)]


    


    