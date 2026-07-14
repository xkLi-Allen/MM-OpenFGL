.. MM OpenFGL documentation master file, created by
   sphinx-quickstart on Fri Feb  6 11:30:39 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

MM-OpenFGL
================================================================================


Introduction
============

MM-OpenFGL is a comprehensive open-source benchmark platform designed for federated graph learning with multimodal data. It integrates state-of-the-art algorithms for learning from graphs that incorporate multiple modalities (text, image, audio) in a federated learning setting. The framework is built to facilitate research and development in:

- **Federated Graph Neural Networks (FGNNs)**: Distributed training of graph neural networks across multiple parties while preserving data privacy
- **Multimodal Graph Learning**: Learning from heterogeneous graph data where nodes contain attributes from multiple modalities (images, text, audio, etc.)
- **Various Task Paradigms**: Supporting node classification, link prediction, modal matching, modal retrieval, and graph-to-text generation, etc.

The platform provides:

- A unified interface for implementing and evaluating federated graph learning algorithms
- Pre-integrated algorithms and models spanning basic GNNs (GCN, GAT, GraphSAGE, GIN) to advanced multimodal models (MMGCN, MGAT, MGNet)
- Support for multiple federated learning scenarios and communication architectures
- Comprehensive dataset loaders and feature processing pipelines
- Extensible configuration system for easy experimentation

Key Features
============

**1. Rich Algorithm Collections**

MM-OpenFGL integrates over 50+ federated graph learning algorithms, including:

- **Local Graph Learning Models**: GCN, GAT, GraphSAGE, GIN, ChebNet, and more
- **Multimodal Graph Models**: MMGCN, MGAT, MGNet for handling heterogeneous data
- **Federated Learning Algorithms**: FedAvg, FedProx, FedGC, FedKD, FedMM, and specialized variants
- **Graph Foundation Models**: GraphClip for vision-language tasks, UniGraph2, and emerging research methods

**2. Multimodal Data Support**

- Integrated feature extractors for multiple modalities:
  
  - **Image**: Visual feature extraction (768-dim)
  - **Text**: Language representations (768-dim)


**3. Comprehensive Task Support**

- Node Classification (``node_cls``)
- Link Prediction (``link_pred``)
- Node Clustering (``node_clust``)
- Graph Classification (``graph_cls``) and Regression (``graph_reg``)
- Modal Matching (``modal_match``)
- Modal Retrieval (``modal_retrieval``)
- Graph-to-Text Generation (``g2text``)
- And more emerging task paradigms

**4. Flexible Federated Learning Scenarios**

- Horizontal Federated Learning (data partitioning across clients)
- Vertical Federated Learning (feature partitioning)
- Multiple communication protocols and aggregation strategies
- Support for heterogeneous client configurations

**5. Easy Configuration & Extensibility**

- ``argparse``-based configuration with YAML dataset configs for effortless experimentation
- Modular architecture for adding new algorithms, models, and tasks
- Distributed dataset loaders (``FGLDataset``) for efficient data handling at scale
- Rich logging and monitoring utilities via ``Logger``

**6. Production-Ready Infrastructure**

- Comprehensive evaluation metrics and benchmarking tools
- Support for distributed training and evaluation
- Data preprocessing and simulation utilities
- Well-documented API and extensive examples

Installation
============

**Prerequisites**

- Python 3.10 or higher
- CUDA 12.8 (recommended for GPU acceleration, though CPU support is available)
- pip or conda package manager

**Step 1: Clone the Repository**

.. code-block:: bash

   git clone https://github.com/striker2333/MM-OpenFGL.git
   cd MM-OpenFGL

**Step 2: Create a Virtual Environment (Recommended)**

Using conda:

.. code-block:: bash

   conda create -n mm-openfgl python=3.10
   conda activate mm-openfgl

Or using venv:

.. code-block:: bash

   python -m venv mm-openfgl-env
   source mm-openfgl-env/bin/activate  # On Windows: mm-openfgl-env\Scripts\activate

**Step 3: Install Dependencies**

.. code-block:: bash

   pip install -r source/requirements.txt

The ``requirements.txt`` includes:

- PyTorch & PyTorch Geometric (core graph neural network libraries)
- TorchText & TorchVision (for text and image processing)
- NumPy, SciPy, Scikit-learn (scientific computing)
- Additional utilities for distributed computing, feature extraction, and evaluation

**Step 4: Verify Installation**

.. code-block:: bash

   python src/main.py --help

If the installation is successful, you should see the help message with available command-line arguments.

**Step 5: Download Datasets (Optional)**

Depending on your task, download required benchmark datasets:

.. code-block:: bash

   # Datasets will be automatically downloaded when first used
   # Pre-configured datasets for various tasks are supported:
   # - Recommendation systems: MovieLens, Amazon, etc.
   # - Social networks: Cora, Citeseer, PubMed, etc.
   # - Multimodal: Custom datasets with Image-Text-Audio combinations

**GPU Setup (Optional but Recommended)**

For CUDA support:

.. code-block:: bash

   # Check CUDA availability
   python -c "import torch; print(torch.cuda.is_available())"
   
   # If CUDA not detected, reinstall PyTorch with CUDA support:
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

**Quick Start**

After installation, configure and run a federated node classification task by editing ``src/main.py``:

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

Then run:

.. code-block:: bash

   cd src
   python main.py

For more detailed examples and tutorials, refer to the :doc:`tutorial/quickstart` documentation.

**Troubleshooting**

- **CUDA not found**: Verify CUDA installation or use CPU mode by setting ``args.use_cuda = False``
- **Memory issues**: Reduce batch size via ``args.batch_size`` or reduce graph size
- **Import errors**: Ensure all dependencies are installed with ``pip install -r requirements.txt``

.. toctree::
   :maxdepth: 2
   :caption: Tutorials:

   tutorial/quickstart
   tutorial/configuration
   tutorial/custom_algorithms

.. toctree::
   :maxdepth: 2
   :caption: API Documentation:

   api/base
   api/federated_algorithms
   api/foundation_models
   api/model
   api/task
   api/trainer

