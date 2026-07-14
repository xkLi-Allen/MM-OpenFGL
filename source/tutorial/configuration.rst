Configuration Guide
===================

MM-OpenFGL uses ``argparse`` for base configuration (in ``config.py``) combined with YAML files for dataset-specific settings. This guide explains how to customize your experiments.

Configuration Structure
-----------------------

Configuration files are organized in the ``src/mm_openfgl/configs/`` directory:

.. code-block:: text

   configs/
   ├── config.py           # Main argparse configuration (all CLI arguments)
   ├── dataset/            # Dataset-specific YAML configs
   │   ├── Movies.yaml
   │   ├── Toys.yaml
   │   ├── Grocery.yaml
   │   └── ...
   ├── model/              # Model configurations
   └── task/               # Task-specific configs

The main configuration is defined via ``argparse`` in ``config.py``. Dataset-specific configurations are loaded from YAML files and merged into the args namespace as ``args.dataset``.

Core Configuration Parameters
-------------------------------

All parameters are defined as ``argparse`` arguments in ``config.py``. They can be set either via command line or by directly modifying ``args`` in ``main.py``.

Environment Settings
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # In main.py
   args.use_cuda = True       # --use_cuda: Enable GPU
   args.gpuid = 0             # --gpuid: GPU device ID
   args.seed = 2024           # --seed: Random seed

Dataset Settings
~~~~~~~~~~~~~~~~

.. code-block:: python

   args.root = "/path/to/data"           # --root: Data root path
   args.dataset_name = "Movies"          # --dataset_name: Dataset name
   args.scenario = "topo_ava"            # --scenario: "topo_ava" or "topo_un"
   args.modal = "all"                    # --modal: "all", "vision", or "text"
   args.num_runs = 3                     # --num_runs: Number of runs

Federated Learning Settings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.fl_algorithm = "fedavg"          # --fl_algorithm: FL algorithm name
   args.num_clients = 5                  # --num_clients: Number of clients
   args.num_rounds = 10                  # --num_rounds: Communication rounds
   args.client_frac = 1.0               # --client_frac: Client sampling fraction

Simulation Settings
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.simulation_mode = "subgraph_fl_louvain"  # --simulation_mode
   args.dirichlet_alpha = 10                      # --dirichlet_alpha: Non-IID degree
   args.louvain_resolution = 1                    # --louvain_resolution
   args.louvain_delta = 20                        # --louvain_delta: Max node count diff

Supported simulation modes:

- **Subgraph FL**: ``subgraph_fl_louvain``, ``subgraph_fl_metis``, ``subgraph_fl_louvain_plus``, ``subgraph_fl_metis_plus``, ``subgraph_fl_label_skew``, ``rdpg``
- **Graph FL**: ``graph_fl_cross_domain``, ``graph_fl_label_skew``, ``graph_fl_topology_skew``, ``graph_fl_feature_skew``

Task Settings
~~~~~~~~~~~~~

.. code-block:: python

   args.task = "node_cls"                # --task: Task type

Supported tasks:

- **Subgraph FL tasks**: ``node_cls``, ``link_pred``, ``node_clust``
- **Graph FL tasks**: ``graph_cls``, ``graph_reg``
- **Multimodal tasks** (set via code): ``modal_match``, ``modal_retrieval``, ``g2text``

Training Settings
~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.num_epochs = 10                  # --num_epochs: Local epochs per round
   args.lr = 1e-3                        # --lr: Learning rate
   args.weight_decay = 5e-4              # --weight_decay
   args.optim = "adam"                   # --optim: Optimizer
   args.dropout = 0.5                    # --dropout
   args.batch_size = 64                  # --batch_size
   args.train_val_test = "default_split" # --train_val_test: e.g., "0.6-0.2-0.2"
   args.train_mode = "original"          # --train_mode: "original" or "graphclip"

Model Settings
~~~~~~~~~~~~~~

.. code-block:: python

   args.model = ["gcn"]                  # --model: Model architecture (list, append mode)
   args.num_layers = 3                   # --num_layers: Number of GNN layers
   args.hid_dim = 64                     # --hid_dim: Hidden dimension

Evaluation Settings
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.metrics = ["accuracy"]           # --metrics: Metrics (list, append mode)
   args.evaluation_mode = "local_model_on_local_data"  # --evaluation_mode

Supported evaluation modes:

- ``local_model_on_local_data`` (default)
- ``global_model_on_global_data``
- ``global_model_on_local_data``
- ``local_model_on_global_data``

Supported metrics: ``accuracy``, ``precision``, ``f1``, ``recall``, ``auc``, ``ap``, ``clustering_accuracy``, ``nmi``, ``ari``

Privacy Settings
~~~~~~~~~~~~~~~~

.. code-block:: python

   args.dp_mech = "no_dp"               # --dp_mech: DP mechanism
   args.noise_scale = 1.0               # --noise_scale
   args.grad_clip = 1.0                 # --grad_clip

Dataset YAML Configuration
----------------------------

Dataset-specific settings are defined in YAML files under ``configs/dataset/``. These are loaded via ``load_yaml_to_namespace()`` and attached to ``args.dataset``.

Example YAML structure:

.. code-block:: yaml

   # configs/dataset/Movies.yaml
   dataset_name: Movies
   num_classes: 10
   # ... dataset-specific parameters

Using Custom Configurations
----------------------------

Method 1: Modify ``main.py`` Directly (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The primary way to configure experiments in MM-OpenFGL:

.. code-block:: python

   import mm_openfgl.configs.config as config
   from mm_openfgl.trainers import load_trainer
   
   args = config.args
   args.root = "/path/to/data"
   args.dataset_name = "Movies"
   args.fl_algorithm = "fedprox"
   args.model = ["gcn"]
   args.task = "node_cls"
   args.metrics = ["accuracy"]
   args.num_clients = 10
   args.num_rounds = 30
   args.lr = 0.005
   args.hid_dim = 128
   
   trainer = load_trainer(args)
   trainer.train()

Method 2: Command Line Override
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Override individual settings from the command line:

.. code-block:: bash

   python main.py --fl_algorithm fedprox --lr 0.001 --hid_dim 128 --num_clients 10

Method 3: Special Train Modes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For GraphCLIP, GFT, or UniGraph2, set ``train_mode`` to use a specialized trainer:

.. code-block:: python

   args.train_mode = "graphclip"    # Uses GraphClipTrainer
   args.fl_algorithm = "graphclip"

   # or
   args.train_mode = "gft"          # Uses GFTTrainer
   args.fl_algorithm = "gft"

   # or
   args.train_mode = "unigraph2"    # Uses UniGraph2Trainer
   args.fl_algorithm = "unigraph2"

Configuration Best Practices
-----------------------------

1. **Start with defaults**: Use the provided ``main.py`` as a template
2. **Experiment systematically**: Change one parameter at a time
3. **Use appropriate scales**: 

   - Learning rate: typically 0.001 - 0.01
   - Hidden dimensions (``hid_dim``): 64, 128, 256
   - Number of layers: 2-4 for most tasks

4. **Match model capacity to dataset**: Larger datasets can benefit from larger models
5. **Monitor evaluation output**: Check both val and test metrics per round

Common Configuration Patterns
------------------------------

High Privacy Setting
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.num_clients = 20
   args.client_frac = 0.3                # Partial participation
   args.dirichlet_alpha = 0.1            # High heterogeneity
   args.num_epochs = 10                  # More local training
   args.dp_mech = "laplace"              # Enable DP

Low Communication Cost
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.num_rounds = 10                  # Fewer rounds
   args.num_epochs = 20                  # More local work
   args.client_frac = 0.5               # Sample subset

Multimodal Learning
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   args.modal = "all"                    # Use all modalities
   args.model = ["mmgcn"]               # Multimodal model
   args.task = "modal_match"             # Or "modal_retrieval"

Next Steps
----------

- Check :doc:`quickstart` for running experiments
- Explore :doc:`custom_algorithms` for implementing new methods
- See :doc:`../api/federated_algorithms` for detailed API reference
