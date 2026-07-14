import torch
import torch.nn as nn
import copy
from collections import defaultdict
import torch.nn.functional as F
from torch_geometric.data import Data
from mm_openfgl.utils.basic_utils import load_task



class BaseClient:
    """Base class for federated learning clients.

    This class provides the fundamental infrastructure for client-side operations
    in federated graph learning. All federated learning algorithms should inherit
    from this class and implement the :meth:`execute` and :meth:`send_message` methods.

    The client maintains local data and a local model, trains on its private data,
    and communicates model updates (or other information) to the server through
    a shared message pool.

    Args:
        args (Namespace): Configuration arguments containing:

            - num_epochs (int): Number of local training epochs per round
            - lr (float): Learning rate for local optimizer
            - batch_size (int): Training batch size
            - model (list): Model architecture names (e.g., ["gcn"])
            - task (str): Task type (e.g., "node_cls", "link_pred")
            - num_layers (int): Number of GNN layers
            - hid_dim (int): Hidden dimension size
            - dropout (float): Dropout rate
            - optim (str): Optimizer type (e.g., "adam")

        client_id (int): Unique identifier for this client (0-indexed)
        data (torch_geometric.data.Data or dict): Local graph data containing:

            - For subgraph FL: PyG Data object with x, edge_index, y, train_mask, etc.
            - For graph FL: Dictionary with multiple graph objects

        data_dir (str): Directory path for storing/loading client-specific data
        message_pool (dict): Shared communication channel between clients and server.

            Standard structure::

                {
                    "server": {
                        "weight": list[tuple[str, torch.Tensor]],  # Global model parameters
                        ...  # Algorithm-specific server info
                    },
                    "client_0": {
                        "weight": list[tuple[str, torch.Tensor]],  # Client 0 parameters
                        "num_samples": int,  # Dataset size
                        ...  # Algorithm-specific client info
                    },
                    "sampled_clients": list[int],  # IDs of participating clients this round
                }

        device (torch.device): Computing device (cpu or cuda:0)
        personalized (bool, optional): Whether client maintains a personalized model
            separate from the global model. Default: False

    Attributes:
        args (Namespace): Configuration arguments
        client_id (int): Client identifier
        message_pool (dict): Communication channel
        device (torch.device): Computing device
        task (BaseTask): Task handler containing:

            - model (torch.nn.Module): Local GNN model
            - data: Processed local graph data
            - optim (torch.optim.Optimizer): Local optimizer
            - num_samples (int): Size of local training set
            - train(), evaluate(): Training and evaluation methods

        personalized (bool): Personalization flag

    Examples:
        >>> class MyClient(BaseClient):
        ...     def execute(self):
        ...         # Download global model
        ...         for local_p, global_p in zip(self.task.model.parameters(),
        ...                                       self.message_pool["server"]["weight"]):
        ...             local_p.data.copy_(global_p[1])  # global_p is (name, tensor)
        ...         # Train locally
        ...         self.task.train()
        ...
        ...     def send_message(self):
        ...         # Upload local model
        ...         self.message_pool[f"client_{self.client_id}"] = {
        ...             "num_samples": self.task.num_samples,
        ...             "weight": list(self.task.model.named_parameters())
        ...         }
        >>>
        >>> client = MyClient(args, client_id=0, data, data_dir, message_pool, device)
        >>> client.execute()  # Train locally
        >>> client.send_message()  # Upload to server

    Note:
        The message pool is a shared dictionary managed by the trainer. Clients
        read from ``message_pool["server"]`` and write to
        ``message_pool[f"client_{client_id}"]``.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device, personalized=False):
        """Initialize the client with configuration and local data.

        Args:
            args (Namespace): Configuration arguments
            client_id (int): Client identifier
            data (Data or dict): Local graph data
            data_dir (str): Data directory path
            message_pool (dict): Communication channel
            device (torch.device): Computing device
            personalized (bool, optional): Personalization flag. Default: False
        """
        self.args = args
        self.client_id = client_id
        self.message_pool = message_pool
        self.device = device
        self.task = load_task(args, client_id, data, data_dir, device)
        self.personalized = personalized


    def execute(self):
        """Execute client-side computation for one communication round.

        This method is called after :meth:`BaseServer.send_message` broadcasts
        information to clients. Typical workflow:

        1. Download global model (or other info) from ``message_pool["server"]``
        2. Perform local training via ``self.task.train()``
        3. (Optional) Compute additional local statistics or representations

        The specific implementation depends on the federated learning algorithm.
        For example:

        - **FedAvg**: Download global weights, train locally
        - **FedProx**: Download global weights, train with proximal term
        - **SCAFFOLD**: Download global weights + control variates, train with correction
        - **FedKD**: Download global predictions, train with knowledge distillation

        Raises:
            NotImplementedError: Must be implemented by subclasses

        Note:
            This method should NOT modify ``message_pool["server"]``. Use
            :meth:`send_message` to upload information after execution.
        """
        raise NotImplementedError

    def send_message(self):
        """Upload local information to the message pool for server aggregation.

        This method is called after :meth:`execute` completes local computation.
        The uploaded information is stored at ``message_pool[f"client_{self.client_id}"]``
        for the server to aggregate in :meth:`BaseServer.execute`.

        Common information to upload:

        - **Model parameters**: ``list(self.task.model.named_parameters())``
        - **Sample count**: ``self.task.num_samples`` (for weighted aggregation)
        - **Gradients**: For gradient-matching algorithms
        - **Prototypes**: For prototype-based algorithms
        - **Embeddings**: For representation-based algorithms

        The uploaded message structure should match what :meth:`BaseServer.execute`
        expects to aggregate.

        Raises:
            NotImplementedError: Must be implemented by subclasses

        Examples:
            >>> def send_message(self):
            ...     # Standard FedAvg upload
            ...     self.message_pool[f"client_{self.client_id}"] = {
            ...         "num_samples": self.task.num_samples,
            ...         "weight": list(self.task.model.named_parameters())
            ...     }

            >>> def send_message(self):
            ...     # Upload with additional statistics
            ...     self.message_pool[f"client_{self.client_id}"] = {
            ...         "num_samples": self.task.num_samples,
            ...         "weight": list(self.task.model.named_parameters()),
            ...         "mean_embedding": self.compute_mean_embedding(),
            ...         "loss": self.task.last_loss
            ...     }
        """
        raise NotImplementedError


class BaseServer:
    """Base class for federated learning servers.

    This class provides the fundamental infrastructure for server-side operations
    in federated graph learning. All federated learning algorithms should inherit
    from this class and implement the :meth:`execute` and :meth:`send_message` methods.

    The server maintains a global model, orchestrates communication with clients,
    aggregates client updates, and performs global evaluation.

    Args:
        args (Namespace): Configuration arguments containing:

            - num_clients (int): Total number of federated clients
            - num_rounds (int): Number of communication rounds
            - client_frac (float): Fraction of clients sampled per round (default: 1.0)
            - model (list): Model architecture names
            - task (str): Task type
            - evaluation_mode (str): Evaluation strategy (e.g., "global_model_on_global_data")
            - metrics (list): Evaluation metrics (e.g., ["accuracy", "f1"])

        global_data (Data or dict): Global evaluation data containing:

            - For subgraph FL: Union of all client subgraphs or separate test graph
            - For graph FL: Collection of test graphs

        data_dir (str): Directory path for storing/loading global data
        message_pool (dict): Shared communication channel with clients. Structure::

            {
                "server": {
                    "weight": list[tuple[str, torch.Tensor]],  # Global parameters
                    ...  # Algorithm-specific server broadcasts
                },
                "client_i": {
                    "weight": ...,
                    "num_samples": int,
                    ...  # Client i's uploaded information
                },
                "sampled_clients": list[int],  # Set by trainer before each round
            }

        device (torch.device): Computing device (cpu or cuda:0)
        personalized (bool, optional): Whether to support personalized client models.
            Default: False

    Attributes:
        args (Namespace): Configuration arguments
        message_pool (dict): Communication channel
        device (torch.device): Computing device
        task (BaseTask): Global task handler containing:

            - model (torch.nn.Module): Global GNN model
            - data: Global evaluation data
            - evaluate(): Global evaluation method

        personalized (bool): Personalization flag

    Examples:
        >>> class MyServer(BaseServer):
        ...     def send_message(self):
        ...         # Broadcast global model to clients
        ...         self.message_pool["server"] = {
        ...             "weight": list(self.task.model.named_parameters())
        ...         }
        ...
        ...     def execute(self):
        ...         # Aggregate client models (FedAvg-style)
        ...         with torch.no_grad():
        ...             total_samples = sum(
        ...                 self.message_pool[f"client_{cid}"]["num_samples"]
        ...                 for cid in self.message_pool["sampled_clients"]
        ...             )
        ...             for it, cid in enumerate(self.message_pool["sampled_clients"]):
        ...                 weight = (self.message_pool[f"client_{cid}"]["num_samples"]
        ...                          / total_samples)
        ...                 for client_p, global_p in zip(
        ...                     self.message_pool[f"client_{cid}"]["weight"],
        ...                     self.task.model.parameters()
        ...                 ):
        ...                     if it == 0:
        ...                         global_p.data.copy_(weight * client_p[1])
        ...                     else:
        ...                         global_p.data += weight * client_p[1]
        >>>
        >>> server = MyServer(args, global_data, data_dir, message_pool, device)
        >>> server.send_message()  # Broadcast to clients
        >>> # ... clients execute ...
        >>> server.execute()  # Aggregate client updates

    Note:
        The server operates in a synchronous communication pattern:

        1. :meth:`send_message` - broadcast global info at round start
        2. Clients execute and upload (handled by trainer)
        3. :meth:`execute` - aggregate client updates at round end
        4. Evaluation (handled by trainer)
    """

    def __init__(self, args, global_data, data_dir, message_pool, device, personalized=False):
        """Initialize the server with configuration and global data.

        Args:
            args (Namespace): Configuration arguments
            global_data (Data or dict): Global evaluation data
            data_dir (str): Data directory path
            message_pool (dict): Communication channel
            device (torch.device): Computing device
            personalized (bool, optional): Personalization flag. Default: False
        """
        self.args = args
        self.message_pool = message_pool
        self.device = device

        self.task = load_task(args, None, global_data, data_dir, device)
        self.personalized = personalized

    def execute(self):
        """Execute server-side aggregation for one communication round.

        This method is called after all sampled clients have executed and uploaded
        their information via :meth:`BaseClient.send_message`. The list of
        participating clients is available at ``message_pool["sampled_clients"]``.

        Typical workflow:

        1. Retrieve client updates from ``message_pool[f"client_{client_id}"]``
           for each ``client_id`` in ``message_pool["sampled_clients"]``
        2. Aggregate client information (e.g., weighted averaging of parameters)
        3. Update ``self.task.model`` with aggregated result
        4. (Optional) Update auxiliary global statistics

        The specific aggregation strategy depends on the federated learning algorithm:

        - **FedAvg**: Weighted average of client parameters by sample count
        - **FedProx**: Same as FedAvg (proximal term is client-side only)
        - **SCAFFOLD**: Aggregate parameters and control variates
        - **FedGC**: Aggregate gradients and perform gradient matching on synthetic data
        - **FedProto**: Aggregate class prototypes instead of full model

        Raises:
            NotImplementedError: Must be implemented by subclasses

        Note:
            This method should update the global model (``self.task.model``) but
            NOT directly write to ``message_pool["server"]`` - that is done in
            :meth:`send_message` at the start of the next round.

        Examples:
            >>> def execute(self):
            ...     # FedAvg-style weighted aggregation
            ...     with torch.no_grad():
            ...         total_samples = sum(
            ...             self.message_pool[f"client_{cid}"]["num_samples"]
            ...             for cid in self.message_pool["sampled_clients"]
            ...         )
            ...         for it, cid in enumerate(self.message_pool["sampled_clients"]):
            ...             weight = (self.message_pool[f"client_{cid}"]["num_samples"]
            ...                      / total_samples)
            ...             client_params = self.message_pool[f"client_{cid}"]["weight"]
            ...             for (name, client_p), (_, global_p) in zip(
            ...                 client_params, self.task.model.named_parameters()
            ...             ):
            ...                 if it == 0:
            ...                     global_p.data.copy_(weight * client_p)
            ...                 else:
            ...                     global_p.data += weight * client_p
        """
        raise NotImplementedError

    def send_message(self):
        """Broadcast global information to clients via message pool.

        This method is called at the start of each communication round, before
        clients execute. The broadcasted information is stored at
        ``message_pool["server"]`` for all clients to access.

        Common information to broadcast:

        - **Global model parameters**: ``list(self.task.model.named_parameters())``
        - **Control variates**: For SCAFFOLD-like algorithms
        - **Global prototypes**: For prototype-based algorithms
        - **Synthetic data**: For data-free federated learning
        - **Consensus vectors**: For contrastive or consistency-based methods

        Raises:
            NotImplementedError: Must be implemented by subclasses

        Examples:
            >>> def send_message(self):
            ...     # Standard parameter broadcast
            ...     self.message_pool["server"] = {
            ...         "weight": list(self.task.model.named_parameters())
            ...     }

            >>> def send_message(self):
            ...     # Broadcast with additional global statistics
            ...     self.message_pool["server"] = {
            ...         "weight": list(self.task.model.named_parameters()),
            ...         "global_prototype": self.compute_global_prototype(),
            ...         "round": self.current_round
            ...     }

        Note:
            The message pool is cleared between rounds by the trainer, so you
            only need to write current round information.
        """
        raise NotImplementedError