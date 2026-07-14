import torch
import random
import numpy as np
import sys
from collections.abc import Iterable
import torch.distributed as dist
from enum import Enum


def seed_everything(seed):
    """
    Sets the seed for multiple random number generators to ensure reproducibility across runs. 
    It also configures the behavior of the CUDA backend for deterministic output.

    Args:
        seed (int): The seed number to use for seeding the random number generators.

    Details:
        - Sets the seed for Python's built-in `random` module, NumPy's random module, and PyTorch.
        - Configures PyTorch's CUDA-related seeds for all GPUs.
        - Sets CUDA's cuDNN backend to operate deterministically, which can impact performance
          due to the disabling of certain optimizations like `benchmark` and general `enabled` status.

    Note:
        Enabling determinism can lead to a performance trade-off but is necessary for reproducibility
        when exact outcomes are critical to maintain across different runs, especially during debugging
        or testing phases.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    

    
    
def load_client(args, client_id, data, data_dir, message_pool, device):
    """
    Loads and returns an instance of a client based on the federated learning algorithm specified in the arguments.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        client_id (int): ID of the client.
        data (object): Data specific to the client's task.
        data_dir (str): Directory containing the data.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.

    Returns:
        An instance of a client class based on the federated learning algorithm specified.
    """
    if args.fl_algorithm == "fedavg":
        from mm_openfgl.flcore.fedavg.client import FedAvgClient
        return FedAvgClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedproto":
        from mm_openfgl.flcore.fedproto.client import FedProtoClient
        return FedProtoClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedtgp":
        from mm_openfgl.flcore.fedtgp.client import FedTGPClient
        return FedTGPClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedkd":
        from mm_openfgl.flcore.fedkd.client import FedKDClient
        return FedKDClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fml":
        from mm_openfgl.flcore.fml.client import FMLClient
        return FMLClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedkd":
        from mm_openfgl.flcore.fedkd.client import FedKDClient
        return FedKDClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgc":
        from mm_openfgl.flcore.fedgc.client_fedgc import FedGCClient
        return FedGCClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "graphclip":
        from mm_openfgl.flcore.graphclip.client import GraphClipClient
        return GraphClipClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fiarse":
        from mm_openfgl.flcore.fiarse.client import FIARSEClient
        return FIARSEClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedspa":
        from mm_openfgl.flcore.fedspa.client import FedSPAClient
        return FedSPAClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgm":
        from mm_openfgl.flcore.fedgm.client import FedGMClient
        return FedGMClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fcgl":
        from mm_openfgl.flcore.fcgl.client import FCGLClient
        return FCGLClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "mh-pflid":
        from mm_openfgl.flcore.mh_pflid.client import MH_pFlidClient
        return MH_pFlidClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "anygraph":
        from mm_openfgl.flcore.anygraph.client import AnyGraphClient        
        return AnyGraphClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "ragraph":
        from mm_openfgl.flcore.anygraph.client import RAGraphClient
        return RAGraphClient(args, client_id, data, data_dir, message_pool,device)
    elif args.fl_algorithm == "fediih":
        from mm_openfgl.flcore.fediih.fed_iih_client import FedIIHClient
        return FedIIHClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "reefl":
        from mm_openfgl.flcore.reefl.client import ReeflClient
        return ReeflClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmvp":
        from mm_openfgl.flcore.fedmvp.client import FedMvpClient
        return FedMvpClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "pepsy":
        from mm_openfgl.flcore.pepsy.client import PepsyClient
        return PepsyClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmm":
        from mm_openfgl.flcore.fedmm.client import FedMMClient
        return FedMMClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmac":
        from mm_openfgl.flcore.fedmac.client import FedMacClient
        return FedMacClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "s2fgl":
        from mm_openfgl.flcore.s2fgl.client import S2fglClient
        return S2fglClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgta":
        from mm_openfgl.flcore.fedgta.client import FedGTAClient
        return FedGTAClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "moon":
        from mm_openfgl.flcore.moon.client import MoonClient
        return MoonClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedlap":
        from mm_openfgl.flcore.fedlap.client import FedLapClient
        return FedLapClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedprox":
        from mm_openfgl.flcore.fedprox.client import FedProxClient
        return FedProxClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedssp":
        from mm_openfgl.flcore.fedssp.client import FedSSPClient
        return FedSSPClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgc":
        from mm_openfgl.flcore.fedgc.client_fedgc import FedGCClient
        return FedGCClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "gft":
        from mm_openfgl.flcore.gft.client import GFTClient
        return GFTClient(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "unigraph2":
        from mm_openfgl.flcore.unigraph2.client import UniGraph2Client
        return UniGraph2Client(args, client_id, data, data_dir, message_pool, device)
    elif args.fl_algorithm == "ofa":
        from mm_openfgl.flcore.fedavg.client import FedAvgClient
        return FedAvgClient(args, client_id, data, data_dir, message_pool, device)

def load_server(args, global_data, data_dir, message_pool, device):
    """
    Loads and returns an instance of a server based on the federated learning algorithm specified in the arguments.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_data (object): Global data.
        data_dir (str): Directory containing the data.
        message_pool (object): Pool for managing messages between client and server.
        device (torch.device): Device to run the computations on.

    Returns:
        An instance of a server class based on the federated learning algorithm specified.
    """
    if args.fl_algorithm == "fedavg":
        from mm_openfgl.flcore.fedavg.server import FedAvgServer
        return FedAvgServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedproto":
        from mm_openfgl.flcore.fedproto.server import FedProtoServer
        return FedProtoServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedtgp":
        from mm_openfgl.flcore.fedtgp.server import FedTGPServer
        return FedTGPServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "lg":
        from mm_openfgl.flcore.lg.server import LGServer
        return LGServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fml":
        from mm_openfgl.flcore.fml.server import FMLServer
        return FMLServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedkd":
        from mm_openfgl.flcore.fedkd.server import FedKDServer
        return FedKDServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fiarse":
        from mm_openfgl.flcore.fiarse.server import FIARSEServer
        return FIARSEServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedspa":
        from mm_openfgl.flcore.fedspa.server import FedSPAServer
        return FedSPAServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgm":
        from mm_openfgl.flcore.fedgm.server import FedGMServer
        return FedGMServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fcgl":
        from mm_openfgl.flcore.fcgl.server import FCGLServer
        return FCGLServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fediih":
        from mm_openfgl.flcore.fediih.fed_iih_server import FedIIHServer
        return FedIIHServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "reefl":
        from mm_openfgl.flcore.reefl.server import ReeflServer
        return ReeflServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmvp":
        from mm_openfgl.flcore.fedmvp.server import FedMvpServer
        return FedMvpServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "pepsy":
        from mm_openfgl.flcore.pepsy.server import PepsyServer
        return PepsyServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmm":
        from mm_openfgl.flcore.fedmm.server import FedMMServer
        return FedMMServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedmac":
        from mm_openfgl.flcore.fedmac.server import FedMacServer
        return FedMacServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "s2fgl":
        from mm_openfgl.flcore.s2fgl.server import S2fglServer
        return S2fglServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgta":
        from mm_openfgl.flcore.fedgta.server import FedGTAServer
        return FedGTAServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "moon":
        from mm_openfgl.flcore.moon.server import MoonServer
        return MoonServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedlap":
        from mm_openfgl.flcore.fedlap.server import FedLapServer
        return FedLapServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedprox":
        from mm_openfgl.flcore.fedprox.server import FedProxServer
        return FedProxServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedssp":
        from mm_openfgl.flcore.fedssp.server import FedSSPServer
        return FedSSPServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "mh-pflid":
        from mm_openfgl.flcore.mh_pflid.server_min import MhPFLIDServer
        return MhPFLIDServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "fedgc":
        from mm_openfgl.flcore.fedgc.server_fedgc import FedGCServer
        return FedGCServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "graphclip":
        from mm_openfgl.flcore.graphclip.server import GraphClipServer
        return GraphClipServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "gft":
        from mm_openfgl.flcore.gft.server import GFTServer
        return GFTServer(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "unigraph2":
        from mm_openfgl.flcore.unigraph2.server import UniGraph2Server
        return UniGraph2Server(args, global_data, data_dir, message_pool, device)
    elif args.fl_algorithm == "ofa":
        from mm_openfgl.flcore.fedavg.server import FedAvgServer
        return FedAvgServer(args, global_data, data_dir, message_pool, device)

def load_optim(args):
    """
    Loads and returns an optimizer class based on the specification in the arguments.

    Args:
        args (Namespace): Configuration arguments which include the optimizer type.

    Returns:
        An optimizer class from the `torch.optim` module.
    """
    if args.optim == "adam":
        from torch.optim import Adam
        return Adam
    
    
def load_task(args, client_id, data, data_dir, device):
    """
    Loads and returns a task instance based on the task type specified in the arguments.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        client_id (int): ID of the client.
        data (object): Data specific to the client's task.
        data_dir (str): Directory containing the data.
        device (torch.device): Device to run the computations on.

    Returns:
        An instance of a task class based on the task specified.
    """
    if args.task == "node_cls":
        from mm_openfgl.task.node_cls import NodeClsTask
        return NodeClsTask(args, client_id, data, data_dir, device)
    elif args.task == "link_pred":
        from mm_openfgl.task.link_pred import LinkPredTask
        return LinkPredTask(args, client_id, data, data_dir, device)
    elif args.task == "modal_match":
        from mm_openfgl.task.modal_match import ModalMatchTask
        return ModalMatchTask(args, client_id, data, data_dir, device)
    elif args.task == "modal_retrieval":
        from mm_openfgl.task.modal_retrieval import ModalRetrievalTask
        return ModalRetrievalTask(args, client_id, data, data_dir, device)
    elif args.task == "modal_align":
        from mm_openfgl.task.modal_align import ModalAlignTask
        return ModalAlignTask(args, client_id, data, data_dir, device)
    elif args.task == "g2text":
        from mm_openfgl.task.g2t import G2TextTask
        return G2TextTask(args, client_id, data, data_dir, device)
    elif args.task == "g2image":
        from mm_openfgl.task.g2image_task import G2ImageTask
        return G2ImageTask(args, client_id, data, data_dir, device)

def extract_floats(s):
    """
    Extracts and converts three floats separated by hyphens from a string and ensures their sum is 1.

    Args:
        s (str): A string containing three float numbers separated by hyphens (e.g., "0.6-0.3-0.1").

    Returns:
        tuple: A tuple of three floats (train, val, test) extracted from the string.

    Raises:
        AssertionError: If the sum of the three numbers does not equal 1.
    """
    from decimal import Decimal
    parts = s.split('-')
    train = float(parts[0])
    val = float(parts[1])
    test = float(parts[2])
    assert Decimal(parts[0]) + Decimal(parts[1]) + Decimal(parts[2]) == Decimal(1)
    return train, val, test

def idx_to_mask_tensor(idx_list, length):
    """
    Converts a list of indices to a tensor mask of a specified length.

    Args:
        idx_list (list[int]): List of indices that should be marked as 1 in the mask.
        length (int): Total length of the mask tensor.

    Returns:
        torch.Tensor: A binary mask tensor where positions corresponding to indices in idx_list are set to 1.
    """
    mask = torch.zeros(length)
    mask[idx_list] = 1
    return mask



def mask_tensor_to_idx(tensor):
    """
    Converts a tensor mask to a list of indices where the tensor is non-zero.

    Args:
        tensor (torch.Tensor): A tensor containing binary values.

    Returns:
        list[int]: A list of indices corresponding to non-zero entries in the tensor.
    """
    result = tensor.nonzero().squeeze().tolist()
    if type(result) is not list:
        result = [result]
    return result
    

import sys
import torch

def total_size(o):
    """Calculate the total memory size of a given object, avoiding infinite recursion.

    Args:
        o: The object to calculate the size of.
        seen: A set of already seen objects to avoid infinite recursion.

    Returns:
        int: The total memory size of the object in bytes.
    """
    size = 0
    if isinstance(o, torch.Tensor):
        size += o.element_size() * o.numel()
    elif isinstance(o, dict):
        size += sum(total_size(v) for v in o.values())
    elif isinstance(o, Iterable):
        size += sum(total_size(i) for i in o)
    return size

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)
def compute_graph_diagnostics(edge_index, y):
    """
    返回：baseline_acc, homophily, class_degree_stats(dict of mean/median/size)
    """
    y = to_numpy(y)
    if isinstance(edge_index, torch.Tensor):
        ei = edge_index.detach().cpu().numpy()
    else:
        ei = np.asarray(edge_index)
    if ei.size == 0:
        return None

    u, v = ei[0], ei[1]
    # if undirected edges duplicated, we can still compute
    same = (y[u] == y[v])
    homophily = float(same.sum()) / len(same)

    # degrees
    N = y.shape[0]
    deg = np.zeros(N, dtype=int)
    for a,b in zip(u,v):
        deg[a] += 1
    # 若边为无向且重复 (i,j) 和 (j,i) 都存在，上面统计双计；均可接受
    class_stats = {}
    unique_labels, counts = np.unique(y, return_counts=True)
    baseline = counts.max() / counts.sum()
    for lab in unique_labels:
        idx = np.where(y==lab)[0]
        ds = deg[idx]
        class_stats[int(lab)] = {
            'size': int(idx.size),
            'mean_deg': float(ds.mean()) if ds.size>0 else 0.0,
            'median_deg': float(np.median(ds)) if ds.size>0 else 0.0
        }
    return {'baseline_acc': baseline, 'homophily': homophily, 'class_stats': class_stats}

def model_complexity(model:torch.nn.Module):
    """
    Calculates the complexity of a PyTorch model by counting the number of parameters and computing FLOPs.

    Args:
        model (torch.nn.Module): The model for which complexity is calculated.

    Returns:
        dict: A dictionary with the total number of parameters and FLOPs.
    """
    return sum(p.numel() for p in model.parameters())

def index_to_mask(index_tensor, num_samples):
    """
    将索引张量转换为掩码张量。

    参数:
    - index_tensor: 形状为 (N,) 的张量，包含样本的索引。
    - num_samples: 总样本数量（掩码张量的长度）。

    返回:
    - mask_tensor: 形状为 (num_samples,) 的布尔张量，索引对应的位置为 True，其余为 False。
    """
    # 创建一个全为 False 的掩码张量
    mask_tensor = torch.zeros(num_samples, dtype=torch.bool)
    
    # 将索引对应的位置设置为 True
    mask_tensor[index_tensor] = True
    
    return mask_tensor
    
def get_sub_module(model, param_name):
    """
    根据参数名（如 'layer1.sub.weight'）获取父模块（'layer1.sub'）和属性名（'weight'）
    """
    parts = param_name.split('.')
    module = model
    # 遍历直到倒数第二个元素，找到参数所属的 Module
    for part in parts[:-1]:
        module = getattr(module, part)
    attr_name = parts[-1]
    return module, attr_name


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3
class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)

        return fmtstr.format(**self.__dict__)
