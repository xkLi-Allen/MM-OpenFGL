GFMs
====

This module contains implementations of graph foundation models that can be used
in federated learning scenarios. These models represent the latest advances in
pre-training and fine-tuning graph neural networks for various downstream tasks.

GraphCLIP
---------

A multimodal graph foundation model that aligns graph structures with natural language
descriptions using contrastive learning, inspired by CLIP.

**Key Features:**

- Vision-language alignment for graphs
- Zero-shot graph classification
- Pre-training on graph-text pairs
- Transfer learning to downstream tasks

.. automodule:: mm_openfgl.flcore.graphclip.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.graphclip.server
    :members:
    :undoc-members:
    :show-inheritance:

GFT
---

Graph Foundation Model with Transfer Learning capabilities. Supports pre-training
on large-scale graph data and fine-tuning for specific federated learning tasks.

**Key Features:**

- Self-supervised pre-training
- Task-agnostic graph representations
- Fine-tuning with minimal labeled data
- Cross-domain transfer

.. automodule:: mm_openfgl.flcore.gft.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.gft.server
    :members:
    :undoc-members:
    :show-inheritance:

UniGraph2
---------

Universal Graph Foundation Model v2. A unified framework for learning from
diverse graph structures and node/edge attributes across different domains.

**Key Features:**

- Unified architecture for heterogeneous graphs
- Multi-task learning capability
- Domain adaptation
- Scalable to billion-scale graphs

.. automodule:: mm_openfgl.flcore.unigraph2.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.unigraph2.server
    :members:
    :undoc-members:
    :show-inheritance:

AnyGraph
--------

AnyGraph - A universal graph federated learning method that handles arbitrary
graph structures and tasks without task-specific modifications.

**Key Features:**

- Task-agnostic architecture
- Automatic feature extraction
- Works with any graph topology
- Minimal hyperparameter tuning

.. py:class:: AnyGraphClient(args, client_id, data, data_dir, message_pool, device)

   AnyGraph client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Trains a universal AnyGraph model locally with standard cross-entropy loss
   and uploads the full model state dict to the server.

   .. py:method:: execute()

      Synchronize the local model with the global weights broadcast by the
      server, then perform local training on the client's private graph data.

   .. py:method:: send_message()

      Push the full local model state dict to the shared message pool for
      server-side aggregation.

.. py:class:: AnyGraphServer(args, global_data, data_dir, message_pool, device)

   AnyGraph server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates client models via parameter-wise averaging (FedAvg style) and
   validates the aggregated model on grouped test sets.

   .. py:method:: execute()

      Aggregate the state dicts collected from sampled clients and run global
      validation on the aggregated model.

   .. py:method:: send_message()

      Broadcast the aggregated global weights to all clients via the message pool.

RAGraph
-------

Retrieval-Augmented Graph Learning. Combines graph neural networks with
retrieval mechanisms to leverage external knowledge for improved predictions.

**Key Features:**

- Retrieval-based augmentation
- Pre-prompt encoder integration
- Dynamic knowledge injection
- Improved generalization on few-shot tasks

.. py:class:: FedRAGraphClient(args, client_id, data, data_dir, message_pool, device)

   RAGraph client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Uses a pre-trained PrePrompt encoder together with a RAGraph model. Builds
   retrieval resources from the local training data, then performs
   retrieval-augmented local training for node classification.

   .. py:method:: execute()

      Synchronize with the server, build retrieval resources from local data,
      perform local training, and prepare updates for upload.

   .. py:method:: send_message()

      Push the full local model state dict and sample count to the message pool.

.. py:class:: FedRAGraphServer(args, global_data, data_dir, message_pool, device)

   RAGraph server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates client state dicts via sample-size-weighted averaging and performs
   global evaluation.

   .. py:method:: execute()

      Aggregate client parameters by weighted averaging and run global evaluation.

   .. py:method:: send_message()

      Broadcast the aggregated global weights to all clients via the message pool.

OFA
---

One-For-All - a prompt-based graph foundation model that unifies heterogeneous
graph tasks under a single backbone using a Mixture-of-Experts (MoE) feature
aligner and Node-of-Interest (NOI) prompt injection.

**Key Features:**

- MoE-based feature alignment across heterogeneous clients
- Masked feature reconstruction for self-supervised pretraining
- Node-of-Interest (NOI) prompt injection per task type
- Shared backbone reused by the standard FedAvg client/server loop

OFA is implemented as a specialized trainer (:class:`~mm_openfgl.trainers.ofa.OFATrainer`)
that first pretrains the backbone and MoE, then runs downstream federated learning with
the standard FedAvg client/server. See :doc:`trainer` for the trainer API.

GFSE
----

Graph Foundation model with Structure Encoding. Performs structural pretraining
to learn transferable structural representations, then fine-tunes a frozen
encoder for downstream federated tasks.

**Key Features:**

- Structure-aware self-supervised pretraining
- Frozen encoder transfer to downstream tasks
- Compatible with the standard FedAvg client/server loop

.. automodule:: mm_openfgl.flcore.gfse.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.gfse.server
    :members:
    :undoc-members:
    :show-inheritance:

GQT
---

Graph Query Transformer - a vector-quantized graph foundation model with
pretrain and finetune phases for multi-task graph learning.

**Key Features:**

- Vector quantization for discrete graph tokens
- Two-phase pretrain / finetune schedule
- Multi-task graph representation learning

.. automodule:: mm_openfgl.flcore.gqt.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.gqt.server
    :members:
    :undoc-members:
    :show-inheritance:

SwapGT
------

SwapGT - a graph foundation model with pretrain and finetune stages that learns
transferable representations through token-swapping self-supervision.

**Key Features:**

- Token-swapping self-supervised pretraining
- Pretrain / finetune two-stage schedule
- FedAvg-style client/server aggregation

.. automodule:: mm_openfgl.flcore.swapgt.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.swapgt.server
    :members:
    :undoc-members:
    :show-inheritance:

Usage Example
-------------

To use a graph foundation model in federated learning:

.. code-block:: python

   import mm_openfgl.configs.config as config
   from mm_openfgl.trainers import load_trainer

   args = config.args
   args.root = "your_data_root_path"

   # For GraphCLIP
   args.train_mode = "graphclip"
   args.fl_algorithm = "graphclip"
   args.task = "node_cls"
   args.model = ["graphclip"]

   # Or for GFT
   args.train_mode = "gft"
   args.fl_algorithm = "gft"

   # Or for UniGraph2
   args.train_mode = "unigraph2"
   args.fl_algorithm = "unigraph2"

   trainer = load_trainer(args)
   trainer.train()

Notes
-----

- Foundation models typically require special trainer modes (set via ``args.train_mode``)
- Pre-training and fine-tuning phases may have different configurations
- GPU memory requirements are generally higher than traditional GNNs
- Check individual model documentation for specific hyperparameter recommendations
