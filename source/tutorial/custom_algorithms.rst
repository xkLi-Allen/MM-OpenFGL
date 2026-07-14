Implementing Custom Algorithms
==============================

This tutorial guides you through implementing your own federated graph learning algorithm in MM-OpenFGL.

Architecture Overview
---------------------

MM-OpenFGL follows a client-server architecture. The training loop in ``FGLTrainer.train()`` proceeds as:

.. code-block:: text

   For each round:
       1. Server.send_message()      ← Broadcast global info to clients
       2. For each sampled client:
           a. Client.execute()        ← Local training
           b. Client.send_message()   ← Upload updates to message pool
       3. Server.execute()            ← Aggregate client updates
       4. Evaluate                    ← Compute metrics

.. code-block:: text

   ┌─────────────┐
   │   Server    │  ← send_message() / execute()
   └──────┬──────┘
          │
   ┌──────┴──────────────────┐
   │      │         │         │
   ┌─────▼──┐  ┌──▼────┐  ┌──▼────┐
   │Client 0│  │Client 1│  │Client N│  ← execute() / send_message()
   └────────┘  └────────┘  └────────┘

Key Base Classes
~~~~~~~~~~~~~~~~

- ``BaseClient``: Provides ``self.args``, ``self.client_id``, ``self.message_pool``, ``self.device``, ``self.task``
- ``BaseServer``: Provides ``self.args``, ``self.message_pool``, ``self.device``, ``self.task``
- Both require implementing ``execute()`` and ``send_message()``
- ``self.task`` is loaded by ``load_task()`` and contains the model (``self.task.model``), data, and evaluation logic

Creating a New Algorithm
------------------------

Step 1: Create Algorithm Directory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a new directory under ``src/mm_openfgl/flcore/``:

.. code-block:: text

   src/mm_openfgl/flcore/my_algorithm/
   ├── __init__.py
   ├── client.py
   └── server.py

Step 2: Implement Client Class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a new client class that inherits from ``BaseClient``:

.. code-block:: python

   # src/mm_openfgl/flcore/my_algorithm/client.py
   
   import torch
   import copy
   from mm_openfgl.flcore.base import BaseClient
   
   class MyAlgorithmClient(BaseClient):
       """
       Custom federated learning client.
       
       Args:
           args (Namespace): Configuration arguments.
           client_id (int): Unique client identifier.
           data: Local graph data.
           data_dir (str): Directory for data storage.
           message_pool (dict): Communication channel with server.
           device (torch.device): Computing device (CPU/GPU).
       """
       
       def __init__(self, args, client_id, data, data_dir, message_pool, device):
           super(MyAlgorithmClient, self).__init__(
               args, client_id, data, data_dir, message_pool, device
           )
           # self.task is auto-loaded by BaseClient
           # self.task.model is the local GNN model
           # self.task.data is the local graph data
       
       def execute(self):
           """
           Client local execution for each communication round.
           Called after server.send_message().
           
           Typical flow:
           1. Receive global model from message_pool
           2. Perform local training
           """
           # 1. Download global model from server message
           with torch.no_grad():
               for (local_param, global_param) in zip(
                   self.task.model.parameters(),
                   self.message_pool["server"]["weight"]
               ):
                   local_param.data.copy_(global_param)
           
           # 2. Local training
           self.task.train()
       
       def send_message(self):
           """
           Upload local information to the message pool.
           Called after execute().
           """
           self.message_pool[f"client_{self.client_id}"] = {
               "num_samples": self.task.num_samples,
               "weight": list(self.task.model.parameters())
           }

Step 3: Implement Server Class
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create the corresponding server class:

.. code-block:: python

   # src/mm_openfgl/flcore/my_algorithm/server.py
   
   import torch
   from mm_openfgl.flcore.base import BaseServer
   
   class MyAlgorithmServer(BaseServer):
       """
       Custom federated learning server.
       
       Args:
           args (Namespace): Configuration arguments.
           global_data: Global evaluation data.
           data_dir (str): Directory for data storage.
           message_pool (dict): Communication channel.
           device (torch.device): Computing device.
       """
       
       def __init__(self, args, global_data, data_dir, message_pool, device):
           super(MyAlgorithmServer, self).__init__(
               args, global_data, data_dir, message_pool, device
           )
       
       def send_message(self):
           """
           Broadcast global model to all clients via message_pool.
           Called at the start of each round.
           """
           self.message_pool["server"] = {
               "weight": list(self.task.model.parameters())
           }
       
       def execute(self):
           """
           Aggregate client updates. Called after all clients
           have executed and sent messages.
           """
           with torch.no_grad():
               num_tot_samples = sum([
                   self.message_pool[f"client_{client_id}"]["num_samples"]
                   for client_id in self.message_pool["sampled_clients"]
               ])
               for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                   weight = (
                       self.message_pool[f"client_{client_id}"]["num_samples"]
                       / num_tot_samples
                   )
                   for (local_param, global_param) in zip(
                       self.message_pool[f"client_{client_id}"]["weight"],
                       self.task.model.parameters()
                   ):
                       if it == 0:
                           global_param.data.copy_(weight * local_param)
                       else:
                           global_param.data += weight * local_param

Step 4: Register Your Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add your algorithm to ``load_client()`` and ``load_server()`` in ``src/mm_openfgl/utils/basic_utils.py``:

.. code-block:: python

   # In load_client():
   elif args.fl_algorithm == "my_algorithm":
       from mm_openfgl.flcore.my_algorithm.client import MyAlgorithmClient
       return MyAlgorithmClient(args, client_id, data, data_dir, message_pool, device)
   
   # In load_server():
   elif args.fl_algorithm == "my_algorithm":
       from mm_openfgl.flcore.my_algorithm.server import MyAlgorithmServer
       return MyAlgorithmServer(args, global_data, data_dir, message_pool, device)

Step 5: Test Your Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Configure and run in ``main.py``:

.. code-block:: python

   args.fl_algorithm = "my_algorithm"
   args.task = "node_cls"
   args.model = ["gcn"]
   args.metrics = ["accuracy"]
   args.num_clients = 5
   args.num_rounds = 20
   
   trainer = load_trainer(args)
   trainer.train()

Or via command line:

.. code-block:: bash

   python main.py --fl_algorithm my_algorithm --num_clients 5 --num_rounds 20

Reference: FedAvg Implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a real example, look at the FedAvg implementation:

- ``src/mm_openfgl/flcore/fedavg/client.py``: ``FedAvgClient`` downloads global weights, calls ``self.task.train()``, and sends local weights
- ``src/mm_openfgl/flcore/fedavg/server.py``: ``FedAvgServer`` broadcasts weights and performs weighted averaging

Advanced Topics
---------------

Custom Task Implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~

Implement a custom task by inheriting from ``BaseTask`` and registering it in ``load_task()`` (in ``basic_utils.py``):

.. code-block:: python

   # src/mm_openfgl/task/my_task.py
   
   from mm_openfgl.task.base import BaseTask
   
   class MyCustomTask(BaseTask):
       def __init__(self, args, client_id, data, data_dir, device):
           super().__init__(args, client_id, data, data_dir, device)
           # self.model, self.optim are set up by BaseTask
       
       def train(self, splitted_data=None):
           """Training loop for one local round."""
           self.model.train()
           for epoch in range(self.args.num_epochs):
               # Your training logic
               pass
       
       def evaluate(self, splitted_data=None):
           """Evaluate and return metrics dict."""
           self.model.eval()
           # Return dict like {"accuracy_val": ..., "accuracy_test": ...}
           return results

Then register in ``load_task()``:

.. code-block:: python

   # In basic_utils.py load_task():
   elif args.task == "my_task":
       from mm_openfgl.task.my_task import MyCustomTask
       return MyCustomTask(args, client_id, data, data_dir, device)

Preprocessing Step
~~~~~~~~~~~~~~~~~~~

Some algorithms require a preprocessing step before the main training loop. Override this by implementing logic in ``FGLTrainer.preprocess()`` (in ``trainer.py``):

.. code-block:: python

   # In FGLTrainer.preprocess():
   elif self.args.fl_algorithm == "my_algorithm":
       for client_id in range(self.args.num_clients):
           self.clients[client_id].initialize(self.server.task.model)

Special Trainer Modes
~~~~~~~~~~~~~~~~~~~~~

If your algorithm needs a completely different training loop, create a custom trainer in ``src/mm_openfgl/trainers/`` and register it in ``load_trainer()``:

.. code-block:: python

   # In trainers/__init__.py
   def load_trainer(args):
       if args.train_mode == "my_special_mode":
           from mm_openfgl.trainers.my_trainer import MyTrainer
           return MyTrainer(args)
       # ...

Best Practices
--------------

1. **Inherit from base classes**: Use ``BaseClient`` and ``BaseServer`` for consistency
2. **Follow the message pool protocol**: Use ``self.message_pool["server"]`` for server broadcasts and ``self.message_pool[f"client_{self.client_id}"]`` for client uploads
3. **Always include ``num_samples``**: Client messages should include ``"num_samples"`` for proper weighted aggregation
4. **Use ``self.task.train()``**: Leverage the existing task training logic when possible
5. **Test incrementally**: Start with simple FedAvg-like approach, add complexity gradually
6. **Document thoroughly**: Add docstrings following the existing patterns

Debugging Tips
--------------

.. code-block:: python

   # Print model architecture
   print(self.task.model)
   
   # Check gradient flow
   for name, param in self.task.model.named_parameters():
       if param.grad is not None:
           print(f"{name}: grad norm = {param.grad.norm()}")
   
   # Check message pool contents
   print(f"Server message keys: {self.message_pool.get('server', {}).keys()}")
   print(f"Sampled clients: {self.message_pool.get('sampled_clients', [])}")
   
   # Enable debug mode
   args.debug = True

Next Steps
----------

- Review existing algorithms in :doc:`../api/federated_algorithms`
- Explore model architectures in :doc:`../api/model`
- Check task implementations in :doc:`../api/task`
- See :doc:`configuration` for experiment parameters
