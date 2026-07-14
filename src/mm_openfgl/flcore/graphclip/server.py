import torch
from mm_openfgl.flcore.base import BaseServer


class GraphClipServer(BaseServer):
	"""
	GraphCLIP 专用的联邦服务端。

	- 广播：向客户端下发当前全局模型权重（使用 named_parameters 保持名称与顺序一致）。
	- 聚合：按采样客户端的样本数做加权平均，更新全局模型参数。

	该实现与 FedAvg 的聚合方式一致，满足 `GraphClipTrainer` 中的权重同步与聚合流程：
	- `server.send_message()` 提供 `message_pool["server"]["weight"]` 供客户端或外部训练逻辑拷贝。
	- `server.execute()` 按 `message_pool` 中各客户端的 `num_samples` 与 `weight` 做加权更新。
	"""

	def __init__(self, args, global_data, data_dir, message_pool, device):
		super(GraphClipServer, self).__init__(args, global_data, data_dir, message_pool, device)

	def execute(self):
		"""
		聚合采样客户端的模型参数：按客户端样本数做加权平均，更新全局模型。
		期望 `message_pool` 中已包含：
		- `sampled_clients`: 本轮采样的客户端ID列表
		- `client_{id}["num_samples"]`: 客户端训练样本数
		- `client_{id}["weight"]`: 客户端模型的 named_parameters 列表
		"""
		with torch.no_grad():
			sampled = self.message_pool.get("sampled_clients", [])
			if not sampled:
				return

			num_tot_samples = sum([
				self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled
			])
			if num_tot_samples == 0:
				return

			for it, cid in enumerate(sampled):
				weight = self.message_pool[f"client_{cid}"]["num_samples"] / num_tot_samples
				client_params = self.message_pool[f"client_{cid}"]["weight"]

				for ((_, local_param), (_, global_param)) in zip(client_params, self.task.model.named_parameters()):
					if it == 0:
						global_param.data.copy_(weight * local_param)
					else:
						global_param.data += weight * local_param

	def send_message(self):
		"""
		将当前全局模型的 named_parameters 广播到所有客户端或外部训练流程。
		供 `GraphClipTrainer` 或客户端在本地训练前进行同步。
		"""
		self.message_pool["server"] = {
			"weight": list(self.task.model.named_parameters())
		}

