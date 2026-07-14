Federated Learning Algorithms
==============================

This module contains implementations of federated learning algorithms for graph data.
Each algorithm consists of a client class and a server class that coordinate to train
models in a distributed manner while preserving data privacy.

Basic Federated Learning
-------------------------

FedAvg
~~~~~~

Federated Averaging - the foundational federated learning algorithm. Clients train
locally and the server performs weighted averaging of model parameters.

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

Federated Proximal - adds a proximal term to handle system heterogeneity.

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

Stochastic Controlled Averaging for Federated Learning - uses control variates
to correct for client drift.

.. automodule:: mm_openfgl.flcore.scaffold.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.scaffold.server
    :members:
    :undoc-members:
    :show-inheritance:

MOON
~~~~

Model-Contrastive Federated Learning - uses contrastive learning to align
local and global model representations.

.. automodule:: mm_openfgl.flcore.moon.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.moon.server
    :members:
    :undoc-members:
    :show-inheritance:

Graph-Specific Federated Learning
----------------------------------

FCGL
~~~~

Federated Collaborative Graph Learning - designed specifically for federated
graph learning with graph-aware aggregation.

.. automodule:: mm_openfgl.flcore.fcgl.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fcgl.server
    :members:
    :undoc-members:
    :show-inheritance:

FedSage+
~~~~~~~~

.. py:module:: mm_openfgl.flcore.fedsage_plus

Subgraph Federated Learning with Missing Neighbor Generation. Each client only holds
a subgraph of the global graph, so cross-client edges are missing. FedSage+ trains a
neighbor generator (NeighGen) that predicts the number and features of missing neighbors,
reconstructs a filled subgraph, and then federatively trains a GraphSAGE classifier on it.

.. py:class:: FedSagePlusClient(args, client_id, data, data_dir, message_pool, device)

   FedSage+ client. Extends :class:`~mm_openfgl.flcore.base.BaseClient`.

   Builds an impaired subgraph (with held-out neighbors) to supervise the neighbor
   generator, runs a two-phase schedule (neighbor generation, then classifier training),
   and reconstructs a filled subgraph for the classification phase.

   .. py:method:: execute()

      Switch between the neighbor-generation phase and the classifier-training phase
      according to the current round, then perform local training for that phase.

   .. py:method:: send_message()

      Upload local model parameters and sample count. During the neighbor-generation
      phase, also upload node features and original neighbors so other clients can
      compute the cross-client neighbor-generation loss.

.. py:class:: FedSagePlusServer(args, global_data, data_dir, message_pool, device)

   FedSage+ server. Extends :class:`~mm_openfgl.flcore.base.BaseServer`.

   Coordinates the two training phases across clients. In the neighbor-generation phase
   it aggregates nothing; in the classifier phase it averages the classifier parameters
   of the sampled clients.

   .. py:method:: execute()

      In phase 0 (neighbor generation) do nothing; in phase 1 aggregate the ``classifier``
      parameters from all sampled clients via uniform averaging.

   .. py:method:: send_message()

      Broadcast the updated global model parameters to all clients.

FedGC
~~~~~

Federated Graph Condensation - learns compact synthetic graphs via gradient matching.

.. automodule:: mm_openfgl.flcore.fedgc.client_fedgc
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedgc.server_fedgc
    :members:
    :undoc-members:
    :show-inheritance:

FGC
~~~

Federated Graph Contrastive Learning - standalone graph condensation with PGE-based
adjacency generation.

.. automodule:: mm_openfgl.flcore.fgc
    :members:
    :undoc-members:
    :show-inheritance:

FedStar
~~~~~~~

Federated learning with structure-aware aggregation.

.. automodule:: mm_openfgl.flcore.fedstar.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedstar.server
    :members:
    :undoc-members:
    :show-inheritance:

Knowledge Distillation Based
-----------------------------

FedKD
~~~~~

Federated Knowledge Distillation - transfers knowledge between heterogeneous models.

.. automodule:: mm_openfgl.flcore.fedkd.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedkd.server
    :members:
    :undoc-members:
    :show-inheritance:

FedProto
~~~~~~~~

Federated Prototypical Learning - learns class prototypes for knowledge transfer.

.. automodule:: mm_openfgl.flcore.fedproto.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedproto.server
    :members:
    :undoc-members:
    :show-inheritance:

FedTGP
~~~~~~

Federated learning with topology-guided prototypes.

.. automodule:: mm_openfgl.flcore.fedtgp.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedtgp.server
    :members:
    :undoc-members:
    :show-inheritance:

Personalized Federated Learning
--------------------------------

FedMAC
~~~~~~

Federated learning with model-agnostic meta-learning and clustering.

.. automodule:: mm_openfgl.flcore.fedmac.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedmac.server
    :members:
    :undoc-members:
    :show-inheritance:

MH-pFLID
~~~~~~~~

Multi-head personalized federated learning with invariance and diversity.

.. automodule:: mm_openfgl.flcore.mh_pflid.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.mh_pflid.server_min
    :members:
    :undoc-members:
    :show-inheritance:

FedSPA
~~~~~~

Federated learning with personalized sparse attention.

.. automodule:: mm_openfgl.flcore.fedspa.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedspa.server
    :members:
    :undoc-members:
    :show-inheritance:

LG-FedAvg
~~~~~~~~~

Local-Global Federated Averaging for personalized graph learning.

.. automodule:: mm_openfgl.flcore.lg.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.lg.server
    :members:
    :undoc-members:
    :show-inheritance:

Graph Topology Aware
--------------------

FedGM
~~~~~

Federated Graph Matching - aligns graph structures across clients.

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

Federated Graph Topology Aggregation.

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

Federated learning with inter-intra heterogeneity modeling.

.. automodule:: mm_openfgl.flcore.fediih.fed_iih_client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fediih.fed_iih_server
    :members:
    :undoc-members:
    :show-inheritance:

FedLAP
~~~~~~

Federated learning with local attention pooling.

.. automodule:: mm_openfgl.flcore.fedlap.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedlap.server
    :members:
    :undoc-members:
    :show-inheritance:

Multimodal Federated Learning
------------------------------

FedMM
~~~~~

Federated Multimodal Learning - handles heterogeneous modalities across clients.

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

Federated Multimodal with View-specific Prototypes.

.. automodule:: mm_openfgl.flcore.fedmvp.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedmvp.server
    :members:
    :undoc-members:
    :show-inheritance:

Self-Supervised Federated Learning
-----------------------------------

FedSSP
~~~~~~

Federated Self-Supervised Pre-training with consensus regularization.

.. automodule:: mm_openfgl.flcore.fedssp.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fedssp.server
    :members:
    :undoc-members:
    :show-inheritance:

Advanced Methods
----------------

FIARSE
~~~~~~

Federated learning with instance-aware representation sharing.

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

Federated Meta-Learning for graph tasks.

.. automodule:: mm_openfgl.flcore.fml.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.fml.server
    :members:
    :undoc-members:
    :show-inheritance:

PEPsy
~~~~~

Privacy-enhanced personalized federated learning.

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

Robust and efficient federated learning for graphs.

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

Structure and Semantics for Federated Graph Learning.

.. automodule:: mm_openfgl.flcore.s2fgl.client
    :members:
    :undoc-members:
    :show-inheritance:

.. automodule:: mm_openfgl.flcore.s2fgl.server
    :members:
    :undoc-members:
    :show-inheritance:
