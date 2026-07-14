import torch
from mm_openfgl.flcore.base import BaseClient


class GraphClipClient(BaseClient):
	"""
	GraphCLIP 专用的联邦客户端。

	- 执行：在收到服务端权重后可选择本地训练；此处实现与标准 FedAvg 行为一致，
	  但 `GraphClipTrainer` 已自带训练循环并直接调用 `train_epoch`，因此 `execute`
	  主要用于通用场景或备用。
	- 上报：将本地模型的 named_parameters 以及本地样本数量发送到服务端，
	  供服务端进行加权聚合。
	"""

	def __init__(self, args, client_id, data, data_dir, message_pool, device):
		super(GraphClipClient, self).__init__(args, client_id, data, data_dir, message_pool, device)

	def execute(self):
		"""
		同步服务端权重并进行本地训练（兼容通用流程）。
		注：`GraphClipTrainer` 的预训练流程会显式调用其自定义 `train_epoch`，
		因此该方法在该训练器中不是必需路径，但保持功能完整以便复用。
		"""
		with torch.no_grad():
			server_msg = self.message_pool.get("server", {})
			weights = server_msg.get("weight", [])
			for ((_, local_param), (_, global_param)) in zip(self.task.model.named_parameters(), weights):
				local_param.data.copy_(global_param)

		# 使用任务默认训练流程（备用）
		self.task.train()

	def send_message(self):
		"""
		向服务端上报本地样本数与模型 named_parameters，供服务端聚合。
		与 `GraphClipTrainer` 的预训练循环兼容（其会在本地自定义训练后调用该方法）。
		"""
		self.message_pool[f"client_{self.client_id}"] = {
			"num_samples": self.task.num_samples,
			"weight": list(self.task.model.named_parameters())
		}

