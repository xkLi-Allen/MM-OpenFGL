FLCORE
==========

Federated Learning Core Modules
--------------------------------

This module contains implementations of various federated learning algorithms for graph data.

Base Classes
------------

.. automodule:: mm_openfgl.flcore.base
    :members:
    :undoc-members:
    :show-inheritance:

Federated Learning Algorithms
------------------------------

FCGL
~~~~

.. automodule:: mm_openfgl.flcore.fcgl.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fcgl.server
    :members:
    :undoc-members:
    :show-inheritance:

FedAvg
~~~~~~

.. automodule:: mm_openfgl.flcore.fedavg.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedavg.server
    :members:
    :undoc-members:
    :show-inheritance:

FedProx
~~~~~~~

.. automodule:: mm_openfgl.flcore.fedprox.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedprox.server
    :members:
    :undoc-members:
    :show-inheritance:

SCAFFOLD
~~~~~~~~

.. automodule:: mm_openfgl.flcore.scaffold.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.scaffold.server
    :members:
    :undoc-members:
    :show-inheritance:

FedSage+
~~~~~~~~

.. automodule:: mm_openfgl.flcore.fedsage_plus.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedsage_plus.server
    :members:
    :undoc-members:
    :show-inheritance:

GraphCLIP
~~~~~~~~~

.. automodule:: mm_openfgl.flcore.graphclip.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.graphclip.server
    :members:
    :undoc-members:
    :show-inheritance:

GFT
~~~

.. automodule:: mm_openfgl.flcore.gft.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.gft.server
    :members:
    :undoc-members:
    :show-inheritance:

FedStar
~~~~~~~

.. automodule:: mm_openfgl.flcore.fedstar.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedstar.server
    :members:
    :undoc-members:
    :show-inheritance:

FedGM
~~~~~

.. automodule:: mm_openfgl.flcore.fedgm.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedgm.server
    :members:
    :undoc-members:
    :show-inheritance:

FedGTA
~~~~~~

.. automodule:: mm_openfgl.flcore.fedgta.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedgta.server
    :members:
    :undoc-members:
    :show-inheritance:

FedIIH
~~~~~~

.. automodule:: mm_openfgl.flcore.fediih.fed_iih_client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fediih.fed_iih_server
    :members:
    :undoc-members:
    :show-inheritance:

FedKD
~~~~~

.. automodule:: mm_openfgl.flcore.fedkd.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedkd.server
    :members:
    :undoc-members:
    :show-inheritance:

FedLAP
~~~~~~

.. automodule:: mm_openfgl.flcore.fedlap.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedlap.server
    :members:
    :undoc-members:
    :show-inheritance:

FedMAC
~~~~~~

.. automodule:: mm_openfgl.flcore.fedmac.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedmac.server
    :members:
    :undoc-members:
    :show-inheritance:

FedMM
~~~~~

.. automodule:: mm_openfgl.flcore.fedmm.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedmm.server
    :members:
    :undoc-members:
    :show-inheritance:

FedMVP
~~~~~~

.. automodule:: mm_openfgl.flcore.fedmvp.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedmvp.server
    :members:
    :undoc-members:
    :show-inheritance:

FedProto
~~~~~~~~

.. automodule:: mm_openfgl.flcore.fedproto.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedproto.server
    :members:
    :undoc-members:
    :show-inheritance:

FedSPA
~~~~~~

.. automodule:: mm_openfgl.flcore.fedspa.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedspa.server
    :members:
    :undoc-members:
    :show-inheritance:

FedSSP
~~~~~~

Federated Self-Supervised Pre-training with consensus regularization. On top of standard
FedAvg, clients inject a consensus penalty that aligns batch-level embedding means to a
global consensus vector. The server aggregates model weights and embedding means.

.. py:module:: mm_openfgl.flcore.fedssp

.. py:class:: FedSSPClient(args, client_id, data, data_dir, message_pool, device)

   FedSSP client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Follows the framework contract:

   - Pull global weights from ``message_pool['server']['weight']`` before local training.
   - Train locally using ``task.train`` while injecting a consensus regularizer on the batch-level embedding mean.
   - Push local weights and the tracked embedding mean back to the server via ``message_pool``.

   .. py:method:: execute()

      Synchronize weights from server, plug in consensus-aware loss, and train locally.

   .. py:method:: send_message()

      Sends local weights, sample count, and the latest embedding mean to the message pool.

.. py:class:: FedSSPServer(args, global_data, data_dir, message_pool, device)

   FedSSP server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates client weights with sample-size weighting (FedAvg style) and aggregates
   client embedding means into a global consensus vector.

   .. py:method:: execute()

      Aggregate model parameters and embedding means from sampled clients.

   .. py:method:: send_message()

      Broadcasts updated weights and consensus vector to clients via ``message_pool``.

FedTGP
~~~~~~

.. automodule:: mm_openfgl.flcore.fedtgp.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedtgp.server
    :members:
    :undoc-members:
    :show-inheritance:

FIARSE
~~~~~~

.. automodule:: mm_openfgl.flcore.fiarse.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fiarse.server
    :members:
    :undoc-members:
    :show-inheritance:

FML
~~~

.. automodule:: mm_openfgl.flcore.fml.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fml.server
    :members:
    :undoc-members:
    :show-inheritance:

LG-FedAvg
~~~~~~~~~

.. automodule:: mm_openfgl.flcore.lg.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.lg.server
    :members:
    :undoc-members:
    :show-inheritance:

MH-pFLID
~~~~~~~~

.. automodule:: mm_openfgl.flcore.mh_pflid.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.mh_pflid.server_min
    :members:
    :undoc-members:
    :show-inheritance:

MOON
~~~~

.. automodule:: mm_openfgl.flcore.moon.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.moon.server
    :members:
    :undoc-members:
    :show-inheritance:

PEPsy
~~~~~

.. automodule:: mm_openfgl.flcore.pepsy.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.pepsy.server
    :members:
    :undoc-members:
    :show-inheritance:

REEFL
~~~~~

.. automodule:: mm_openfgl.flcore.reefl.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.reefl.server
    :members:
    :undoc-members:
    :show-inheritance:

S2FGL
~~~~~

.. automodule:: mm_openfgl.flcore.s2fgl.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.s2fgl.server
    :members:
    :undoc-members:
    :show-inheritance:

UniGraph2
~~~~~~~~~

.. automodule:: mm_openfgl.flcore.unigraph2.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.unigraph2.server
    :members:
    :undoc-members:
    :show-inheritance:

FedGC
~~~~~

.. py:module:: mm_openfgl.flcore.fedgc

Federated Graph Condensation (FedGC) learns compact synthetic graphs via gradient matching.
Clients perform self-training with GIB (Graph Information Bottleneck) optimization and compute
per-class gradients. The server learns a synthetic graph (features + PGE adjacency) through
gradient matching and trains the global model on it.

.. py:class:: FedGCClient(args, client_id, data, data_dir, device)

   FedGC client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Performs local self-training with pseudo-label expansion and GIB-based feature optimization,
   then computes per-class gradients to send to the server for gradient matching.

   .. py:method:: execute()

      Main client execution: local training with self-training and GIB, computing and sending per-class gradients.

   .. py:method:: send_message()

      Sends per-class gradient information to the server.

.. py:class:: FedGCServer(args, global_data, data_dir, device)

   FedGC server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates client gradients, performs gradient matching to learn compact synthetic graphs
   using PGE (Parameterized Graph Encoder) for adjacency generation, then trains the global
   model on the synthetic data.

   .. py:method:: execute()

      Server execution: aggregate gradients, gradient matching on synthetic graph, global model training.

FGC
~~~

.. py:module:: mm_openfgl.flcore.fgc

Federated Graph Contrastive Learning (FGC) — a standalone graph condensation implementation.
Uses PGE-based adjacency generation and gradient matching with optional self-training and GIB
optimization. Operates outside the standard BaseClient/BaseServer framework using Ray for
distributed execution.

.. py:class:: Client_general(nfeat, nclass, args, data)

   FGC client. Extends ``torch.nn.Module``.

   Computes per-class gradients with optional self-training and GIB model parameter optimization.

   .. py:method:: train_(round)

      Local training and gradient computation.

   .. py:method:: self_train(round)

      Self-training with pseudo-label expansion.

   .. py:method:: test(model_state_dict)

      Evaluate with a given model state dict.

.. py:class:: Server(nfeat, nclass, args, all_data)

   FGC server. Extends ``torch.nn.Module``.

   Learns synthetic graphs through gradient matching and PGE adjacency generation,
   trains the global model on condensed data, and distributes weights to clients.

   .. py:method:: train_(round)

      Aggregate client gradients, perform gradient matching, and train global model.

   .. py:method:: aggregate()

      Aggregate client gradients weighted by sample count.

RAGraph
~~~~~~~

.. py:module:: mm_openfgl.flcore.ragraph

Retrieval-Augmented Graph (RAGraph) learning. Clients use a pre-trained PrePrompt encoder
together with a RAGraph model, build retrieval resources from training data, then perform
local training. The server aggregates state dicts weighted by sample count and evaluates globally.

.. py:class:: FedRAGraphClient(args, client_id, data, data_dir, device)

   RAGraph client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Uses PrePrompt for encoding and RAGraph model for retrieval-augmented node classification.

   .. py:method:: execute()

      Synchronize with server, build retrieval resources, local training, and send results.

   .. py:method:: send_message()

      Sends full state dict and sample count to the server.

.. py:class:: FedRAGraphServer(args, global_data, data_dir, device)

   RAGraph server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates client state dicts via weighted averaging and performs global evaluation.

   .. py:method:: execute()

      Aggregate client parameters and perform global evaluation.

AnyGraph
~~~~~~~~

.. py:module:: mm_openfgl.flcore.anygraph

AnyGraph — a universal graph federated learning method. Clients locally train an AnyGraph model
with cross-entropy loss and send full state dicts. The server performs parameter-wise FedAvg
averaging and validates on grouped test sets.

.. py:class:: AnyGraphClient(args, client_id, data, data_dir, device)

   AnyGraph client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Trains the AnyGraph model locally with standard CE loss.

   .. py:method:: execute()

      Local training and weight upload.

   .. py:method:: send_message()

      Sends full model state dict to the server.

.. py:class:: AnyGraphServer(args, global_data, data_dir, device)

   AnyGraph server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Aggregates all client state dicts by parameter-wise averaging and validates on grouped test sets.

   .. py:method:: execute()

      Aggregate parameters and run global validation.

   .. py:method:: aggregate()

      Parameter-wise mean of all client state dicts.

   .. py:method:: validate()

      Evaluate the aggregated model on grouped test sets.