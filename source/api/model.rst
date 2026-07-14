Model
=====

This module contains implementations of various model architectures used in MM-OpenFGL, including Graph Neural Networks, multi-modal models, and utility models.

GCN
---

.. automodule:: mm_openfgl.model.gcn
    :members:
    :undoc-members:
    :show-inheritance:

GAT
---

.. automodule:: mm_openfgl.model.gat
    :members:
    :undoc-members:
    :show-inheritance:

GraphSAGE
---------

.. automodule:: mm_openfgl.model.graphsage
    :members:
    :undoc-members:
    :show-inheritance:

GIN
---

.. automodule:: mm_openfgl.model.gin
    :members:
    :undoc-members:
    :show-inheritance:

ChebNet
-------

.. automodule:: mm_openfgl.model.ChebNet
    :members:
    :undoc-members:
    :show-inheritance:

MGAT
----

.. automodule:: mm_openfgl.model.MGAT
    :members:
    :undoc-members:
    :show-inheritance:

MMGCN
-----

.. automodule:: mm_openfgl.model.MMGCN
    :members:
    :undoc-members:
    :show-inheritance:

MMA
---

.. automodule:: mm_openfgl.model.MMA
    :members:
    :undoc-members:
    :show-inheritance:

GSMN
----

.. automodule:: mm_openfgl.model.GSMN
    :members:
    :undoc-members:
    :show-inheritance:

MGNet
-----

.. automodule:: mm_openfgl.model.MGNet
    :members:
    :undoc-members:
    :show-inheritance:

GFT
---

.. automodule:: mm_openfgl.model.gft
    :members:
    :undoc-members:
    :show-inheritance:

UniGraph2
---------

.. py:module:: mm_openfgl.model.UniGraph2

.. py:class:: UniGraph2(v_feat_dim, t_feat_dim, output_dim, hidden_dim=768, num_experts=8, num_selected_experts=2, num_layers=3, feat_drop_rate=0.1, edge_mask_rate=0.1, gamma=2.0, lambda_spd=0.5, dropout=0.2)

   UniGraph2 wrapper for OpenMAG. Combines a ``UniGraph2Core`` encoder with modality-specific
   heads (vision, text) and a classifier.

   :param v_feat_dim: Visual feature dimension.
   :param t_feat_dim: Text feature dimension.
   :param output_dim: Number of output classes.
   :param hidden_dim: Internal hidden dimension (default 768).
   :param num_experts: Number of expert networks in MoE (default 8).
   :param num_selected_experts: Experts activated per sample (default 2).
   :param num_layers: Number of GNN layers (default 3).
   :param feat_drop_rate: Feature mask rate for self-supervised learning (default 0.1).
   :param edge_mask_rate: Edge mask rate (default 0.1).
   :param gamma: Focal Loss parameter for reconstruction loss (default 2.0).
   :param lambda_spd: Weight for SPD (Shortest Path Distance) loss (default 0.5).
   :param dropout: Dropout rate for vision/text heads (default 0.2).

   .. py:method:: forward(data, k=10)

      Forward pass: splits input features into visual and text components, builds a DGL graph,
      runs ``UniGraph2Core``, and produces logits with modality-specific representations.

      :param data: PyG-style data object with ``x`` and ``edge_index``.
      :param k: Max hops for SPD matrix computation (default 10).
      :returns:
         - **Training mode**: ``(logits, h, x_vision, x_text, total_loss)``
         - **Eval mode**: ``(logits, h, x_vision, x_text)``

.. py:class:: UniGraph2Core(input_dims, hidden_dim=768, num_experts=8, num_selected_experts=2, num_layers=3, feat_drop_rate=0.1, edge_mask_rate=0.1, gamma=2.0, lambda_spd=0.5)

   Core encoder of UniGraph2. Projects multi-domain features, applies MoE alignment,
   GAT-based GNN layers, and computes reconstruction + SPD losses.

   .. py:method:: forward(graph, features, spd_matrix=None, return_embeddings=False)

      :param graph: DGL graph.
      :param features: Dict mapping domain names to feature tensors.
      :param spd_matrix: Optional shortest-path distance matrix for SPD loss.
      :param return_embeddings: If True, return embeddings without computing losses.
      :returns: ``(total_loss, h)`` or ``h`` if ``return_embeddings=True``.

.. py:class:: SPDDecoder(input_dim)

   Shortest Path Distance decoder. Predicts pairwise distances from node embeddings.

   .. py:method:: forward(x_i, x_j=None)

      :param x_i: Node embeddings (or concatenated pair if ``x_j`` is None).
      :param x_j: Optional second node embeddings for pair concatenation.

.. py:class:: DomainDecoder(input_dim, output_dim)

   Decoder for specific graph domains. Reconstructs domain-specific features from embeddings.

   .. py:method:: forward(x)

      :param x: Encoded node embeddings.

REVGAT
------

.. automodule:: mm_openfgl.model.REVGAT
    :members:
    :undoc-members:
    :show-inheritance:

MLP
---

.. automodule:: mm_openfgl.model.mlp
    :members:
    :undoc-members:
    :show-inheritance:

MoE
---

.. automodule:: mm_openfgl.model.moe
    :members:
    :undoc-members:
    :show-inheritance:

VQ
--

.. automodule:: mm_openfgl.model.vq
    :members:
    :undoc-members:
    :show-inheritance:

Self-Attention Model
--------------------

.. automodule:: mm_openfgl.model.self_attention_model
    :members:
    :undoc-members:
    :show-inheritance:

Pretrained Vision-Language Model
--------------------------------

.. automodule:: mm_openfgl.model.pretrained_VL_model
    :members:
    :undoc-members:
    :show-inheritance:
