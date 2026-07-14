Task
====

This module defines various task types and objectives for federated graph learning.

Base Task
---------

.. automodule:: mm_openfgl.task.base
    :members:
    :undoc-members:
    :show-inheritance:

Node Classification
-------------------

.. automodule:: mm_openfgl.task.node_cls
    :members:
    :undoc-members:
    :show-inheritance:

Link Prediction
---------------

.. automodule:: mm_openfgl.task.link_pred
    :members:
    :undoc-members:
    :show-inheritance:

Modal Matching
--------------

.. automodule:: mm_openfgl.task.modal_match
    :members:
    :undoc-members:
    :show-inheritance:

Modal Retrieval
---------------

.. automodule:: mm_openfgl.task.modal_retrieval
    :members:
    :undoc-members:
    :show-inheritance:

Modal Alignment
---------------

.. automodule:: mm_openfgl.task.modal_align
    :members:
    :undoc-members:
    :show-inheritance:

Graph-to-Text
-------------

.. py:module:: mm_openfgl.task.g2t

.. py:class:: G2TextTask(args, client_id, data, data_dir, device)

   Graph-to-Text generation task. Extends :class:`~mm_openfgl.task.base.BaseTask`.

   This task generates natural language text descriptions from graph-structured data using
   sequence-to-sequence models (e.g., T5) with self-attention-based graph encoders.

   :param args: Configuration arguments containing task settings, model paths, and training hyperparameters.
   :param client_id: The ID of the federated learning client.
   :param data: The graph data object.
   :param data_dir: Directory path for the dataset.
   :param device: The device (CPU/GPU) to run the model on.

   .. py:method:: train()

      Main training loop for graph-to-text generation. Loads a pretrained tokenizer and
      ``SelfAttentionModel``, trains using the Adafactor optimizer, and saves the best model
      checkpoint based on validation BLEU\@4 score.

   .. py:method:: train_loop(loader, model, optimizer, scheduler, device)

      Executes one epoch of training over the given data loader.

      :param loader: Training data loader.
      :param model: The model to train.
      :param optimizer: The optimizer.
      :param scheduler: Learning rate scheduler (can be ``None``).
      :param device: The device to use.

   .. py:method:: evaluate_loop(loader, model, tokenizer, epoch, device, prefix="val")

      Evaluates the model on validation or test data, computing BLEU (1-4), ROUGE (1, 2, L, Lsum),
      and CIDEr metrics.

      :param loader: Evaluation data loader.
      :param model: The model to evaluate.
      :param tokenizer: The tokenizer for decoding generated sequences.
      :param epoch: Current epoch number.
      :param device: The device to use.
      :param prefix: ``"val"`` or ``"test"`` — controls whether step count is limited.
      :return: BLEU\@4 score.

Graph-to-Image
--------------

.. py:module:: mm_openfgl.task.g2image_task

.. py:class:: G2ImageTask(args, client_id, data, data_dir, device)

   Graph-to-Image generation task. Extends :class:`~mm_openfgl.task.base.BaseTask`.

   This task generates images from graph-structured data by conditioning a diffusion
   model (U-Net) on graph neighborhood representations produced by a GNN encoder. The
   GNN-conditioned diffusion adapter injects node/neighbor embeddings into the denoising
   backbone so that generated images reflect the local graph context.

   :param args: Configuration arguments containing task settings, model paths, and training hyperparameters.
   :param client_id: The ID of the federated learning client.
   :param data: The graph data object.
   :param data_dir: Directory path for the dataset.
   :param device: The device (CPU/GPU) to run the model on.

   .. py:method:: train()

      Main training loop for graph-to-image generation. Builds the diffusion configuration,
      constructs the GNN-conditioned diffusion adapter, and optimizes the denoising objective
      over the local dataset.

   .. py:method:: evaluate()

      Evaluate the trained model, generating images conditioned on graph context and
      computing image-quality metrics.

