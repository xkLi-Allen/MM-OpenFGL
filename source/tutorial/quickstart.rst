Quick Start Guide
=================

This tutorial will guide you through running your first federated graph learning experiment with MM-OpenFGL.

Basic Usage
-----------

Running a Simple Example
~~~~~~~~~~~~~~~~~~~~~~~~

The simplest way to get started is to edit and run the main script ``src/main.py``:

.. code-block:: python

   import mm_openfgl.configs.config as config
   from mm_openfgl.trainers import load_trainer

   args = config.args
   args.root = "your_data_root_path"

   args.simulation_mode = "subgraph_fl_louvain"
   args.task = "node_cls"
   args.fl_algorithm = "fedavg"
   args.model = ["gcn"]
   args.metrics = ["accuracy"]

   for run_id in range(args.num_runs):
       trainer = load_trainer(args)
       trainer.train()

This will:

1. Load the default configuration from ``mm_openfgl/configs/config.py``
2. Initialize federated clients and server via ``FGLTrainer``
3. Run the training process with the specified FL algorithm
4. Output evaluation metrics per round

Specifying via Command Line
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can also pass arguments via the command line:

.. code-block:: bash

   cd src
   python main.py --fl_algorithm fedavg --task node_cls --num_clients 5 --num_rounds 10

Key Arguments
~~~~~~~~~~~~~

**Environment Settings:**

- ``--use_cuda``: Enable GPU acceleration (default: ``True``)
- ``--gpuid``: GPU device ID (default: ``0``)
- ``--seed``: Random seed (default: ``2024``)

**Dataset Settings:**

- ``--root``: Root path for data storage
- ``--dataset_name``: Dataset name (e.g., ``Movies``, ``Toys``, ``Grocery``)
- ``--scenario``: Scenario type (``topo_ava`` or ``topo_un``)
- ``--modal``: Modality to use (``all``, ``vision``, or ``text``)
- ``--num_runs``: Number of experiment runs (default: ``3``)

**Federated Learning Settings:**

- ``--fl_algorithm``: Federated learning algorithm (e.g., ``fedavg``, ``fedprox``, ``fcgl``, ``scaffold``, ``moon``)
- ``--num_clients``: Number of federated clients (default: ``5``)
- ``--num_rounds``: Number of communication rounds (default: ``10``)
- ``--client_frac``: Fraction of clients sampled per round (default: ``1.0``)

**Task Settings:**

- ``--task``: Task type (``node_cls``, ``link_pred``, ``node_clust``, ``graph_cls``, ``graph_reg``)

**Training Settings:**

- ``--num_epochs``: Number of local training epochs per round (default: ``10``)
- ``--lr``: Learning rate (default: ``1e-3``)
- ``--weight_decay``: Weight decay (default: ``5e-4``)
- ``--optim``: Optimizer type (default: ``adam``)
- ``--dropout``: Dropout rate (default: ``0.5``)
- ``--batch_size``: Training batch size (default: ``64``)

**Model Settings:**

- ``--model``: Model architecture (append mode, e.g., ``--model gcn``)
- ``--num_layers``: Number of GNN layers (default: ``3``)
- ``--hid_dim``: Hidden dimension size (default: ``64``)

**Evaluation Settings:**

- ``--metrics``: Evaluation metrics (append mode). Supported: ``accuracy``, ``precision``, ``f1``, ``recall``, ``auc``, ``ap``, ``clustering_accuracy``, ``nmi``, ``ari``
- ``--evaluation_mode``: Evaluation strategy (default: ``local_model_on_local_data``)

Example Workflows
-----------------

Node Classification with FedAvg
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.root = "/path/to/data"
   args.dataset_name = "Movies"
   args.simulation_mode = "subgraph_fl_louvain"
   args.task = "node_cls"
   args.fl_algorithm = "fedavg"
   args.model = ["gcn"]
   args.metrics = ["accuracy"]
   args.num_clients = 5
   args.num_rounds = 20
   args.lr = 0.01

   trainer = load_trainer(args)
   trainer.train()

Or via command line:

.. code-block:: bash

   python main.py \
     --dataset_name Movies \
     --fl_algorithm fedavg \
     --model gcn \
     --task node_cls \
     --num_clients 5 \
     --num_rounds 20 \
     --lr 0.01

Multimodal Learning with FCGL
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.root = "/path/to/data"
   args.dataset_name = "Movies"
   args.simulation_mode = "subgraph_fl_louvain"
   args.task = "node_cls"
   args.fl_algorithm = "fcgl"
   args.model = ["gcn"]
   args.metrics = ["accuracy"]
   args.num_clients = 10
   args.num_rounds = 30

   trainer = load_trainer(args)
   trainer.train()

Link Prediction with FedProx
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.root = "/path/to/data"
   args.dataset_name = "Movies"
   args.task = "link_pred"
   args.fl_algorithm = "fedprox"
   args.model = ["gat"]
   args.metrics = ["auc", "ap"]
   args.num_clients = 5
   args.num_rounds = 15

   trainer = load_trainer(args)
   trainer.train()

Understanding the Output
------------------------

During training, you'll see output like:

.. code-block:: text

   round # 0    sampled_clients: [0, 1, 2, 3, 4]
   curr_round: 0  curr_val_accuracy: 0.4230  curr_test_accuracy: 0.4150
   best_round: 0  best_val_accuracy: 0.4230  best_test_accuracy: 0.4150
   --------------------------------------------------
   round # 1    sampled_clients: [0, 1, 2, 3, 4]
   curr_round: 1  curr_val_accuracy: 0.5620  curr_test_accuracy: 0.5480
   best_round: 1  best_val_accuracy: 0.5620  best_test_accuracy: 0.5480
   --------------------------------------------------

After training completes, logs are saved as pickle files in the log directory with the naming pattern ``{fl_algorithm}_{timestamp}.pkl``.

Supported Federated Learning Algorithms
-----------------------------------------

The following algorithms are currently supported via ``--fl_algorithm``:

- ``fedavg``, ``fedprox``, ``scaffold``, ``moon``
- ``fcgl``, ``fedproto``, ``fedtgp``, ``fedkd``, ``fml``
- ``fedgc``, ``fedgm``, ``fedgta``, ``fediih``
- ``fedmac``, ``fedmm``, ``fedmvp``
- ``fedspa``, ``fedssp``, ``fedsage_plus``, ``fedstar``, ``fedlap``
- ``fiarse``, ``fgc``, ``reefl``, ``pepsy``, ``s2fgl``
- ``anygraph``, ``ragraph``, ``mh-pflid``
- ``graphclip`` (use ``train_mode="graphclip"``)
- ``gft`` (use ``train_mode="gft"``)
- ``unigraph2`` (use ``train_mode="unigraph2"``)

Next Steps
----------

- Learn about :doc:`configuration` options
- Explore :doc:`custom_algorithms` to implement your own methods
- Check the :doc:`../api/federated_algorithms` for detailed API documentation
