from __future__ import annotations

import os
from copy import deepcopy
from typing import Dict, List

import torch
from torch import Tensor

from mm_openfgl.flcore.base import BaseServer

from .model import wrap_model_with_fiarse


class FIARSEServer(BaseServer):
	"""Server implementation of FIARSE adapted for mm_openfgl."""

	def __init__(self, args, global_data, data_dir, message_pool, device):
		super().__init__(args, global_data, data_dir, message_pool, device)

		self.lr_global_base = float(getattr(self.args, "lr_global", self.args.lr))
		self.lr_global = self.lr_global_base
		self.lr_global_min = float(getattr(self.args, "lr_global_min", 0.0))
		self.lr_global_warmup_rounds = int(getattr(self.args, "lr_global_warmup_rounds", 0))
		self.lr_global_decay_step = int(getattr(self.args, "lr_global_decay_step", 0))
		self.lr_global_decay_gamma = float(getattr(self.args, "lr_global_decay_gamma", 1.0))
		self.lr_global_mode = getattr(self.args, "lr_global_mode", "auto")
		self.mask_strategy = getattr(self.args, "fiarse_mask", "topk")

		self.task.model = wrap_model_with_fiarse(self.task.model).to(self.device)
		self.model = self.task.model
		self.client_profiles = self._initialise_client_profiles(data_dir, self.args.num_clients)
		self.round = 0

	# ------------------------------------------------------------------
	# Communication
	# ------------------------------------------------------------------
	def send_message(self):
		sampled_clients: List[int] = self.message_pool.get(
			"sampled_clients", list(range(self.args.num_clients))
		)

		payload: Dict[int, Dict[str, Dict[str, Tensor]]] = {}
		with torch.no_grad():
			global_state = list(self.task.model.named_parameters())
			for cid in sampled_clients:
				profile = self.client_profiles[cid]
				sub_model = deepcopy(self.task.model)
				sub_model.generate_mask(
					profile,
					topk=self.mask_strategy == "topk",
					bern=self.mask_strategy == "bern",
				)
				payload[cid] = {
					"state_dict": {
						name: tensor.detach().cpu().clone()
						for name, tensor in sub_model.state_dict().items()
					},
					"mask": {
						name: mask.detach().cpu().clone()
						for name, mask in sub_model.current_mask.items()
					},
					"profile": profile,
				}

		self.message_pool["server"] = {
			"global_state": global_state,
			"client_payload": payload,
		}

	def execute(self):
		sampled_clients: List[int] = self.message_pool.get("sampled_clients", [])
		if not sampled_clients:
			return

		model_state = dict(self.task.model.named_parameters())

		aggregated_grad = {
			name: torch.zeros_like(tensor, device=self.device)
			for name, tensor in model_state.items()
		}
		grad_mask_counts = {
			name: torch.zeros_like(tensor, device=self.device, dtype=torch.float32)
			for name, tensor in model_state.items()
		}
		state_accumulator = {
			name: torch.zeros_like(tensor, device=self.device)
			for name, tensor in model_state.items()
		}
		state_mask_counts = {
			name: torch.zeros_like(tensor, device=self.device, dtype=torch.float32)
			for name, tensor in model_state.items()
		}

		use_state_updates = False

		total_loss = 0.0
		for cid in sampled_clients:
			message = self.message_pool.get(f"client_{cid}", {})
			gradient = message.get("gradient", {})
			mask = message.get("mask", {})
			profile = message.get("profile")
			client_state = message.get("updated_state")
			local_lr = float(message.get("local_lr", 0.0) or 0.0)
			local_steps = max(1, int(message.get("local_steps", 1)))
			client_weight = float(message.get("num_samples", 1.0))

			if profile is not None:
				self.client_profiles[cid].update(profile)

			loss = float(message.get("loss", 0.0))
			total_loss += loss

			if client_state is not None:
				use_state_updates = True
				for name in model_state.keys():
					client_param = client_state.get(name)
					if client_param is None:
						continue
					param_tensor = client_param.to(self.device)
					# Skip parameters whose shapes do not match the server model (heterogeneous model support)
					if param_tensor.shape != model_state[name].shape:
						continue
					mask_tensor = mask.get(name)
					if mask_tensor is not None and mask_tensor.shape == param_tensor.shape:
						mask_tensor = mask_tensor.to(self.device, dtype=param_tensor.dtype)
					else:
						mask_tensor = torch.ones_like(param_tensor, device=self.device)
					weighted_mask = mask_tensor * client_weight
					state_accumulator[name] += param_tensor * weighted_mask
					state_mask_counts[name] += weighted_mask
			else:
				for name in model_state.keys():
					grad_tensor = gradient.get(name)
					if grad_tensor is None:
						continue
					grad_tensor = grad_tensor.to(self.device)
					if grad_tensor.shape != model_state[name].shape:
						continue
					if local_lr > 0.0:
						grad_tensor = grad_tensor / (local_lr * local_steps)
					aggregated_grad[name] += grad_tensor
					if name in mask and mask[name].shape == grad_tensor.shape:
						grad_mask_counts[name] += mask[name].to(self.device)
					else:
						grad_mask_counts[name] += (grad_tensor != 0).float()

		mixing_factor = self._mixing_factor_for_round(self.round, use_state_updates)

		if use_state_updates:
			for name in model_state.keys():
				counts = state_mask_counts[name]
				counts_safe = torch.where(counts == 0, torch.ones_like(counts), counts)
				averaged_param = state_accumulator[name] / counts_safe
				averaged_param = torch.nan_to_num(averaged_param, nan=0.0, posinf=0.0, neginf=0.0)
				update_mask = counts > 0
				current_param = model_state[name]
				if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name:
					model_state[name] = torch.where(update_mask, averaged_param, current_param)
				else:
					mixed_param = (1.0 - mixing_factor) * current_param + mixing_factor * averaged_param
					model_state[name] = torch.where(update_mask, mixed_param, current_param)
		else:
			for name in model_state.keys():
				counts = grad_mask_counts[name]
				counts = torch.where(counts == 0, torch.ones_like(counts), counts)
				avg_grad = aggregated_grad[name] / counts
				avg_grad = torch.nan_to_num(avg_grad, nan=0.0, posinf=0.0, neginf=0.0)

				if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name:
					model_state[name] = model_state[name] - avg_grad
				else:
					model_state[name] = model_state[name] - mixing_factor * avg_grad

		self.task.model.load_state_dict(model_state,strict=False)
		self.round += 1
		self.message_pool["server_stats"] = {
			"lr_global": mixing_factor,
			"round_loss": total_loss / max(1, len(sampled_clients)),
		}

	# ------------------------------------------------------------------
	# Schedules
	# ------------------------------------------------------------------
	def _mixing_factor_for_round(self, round_idx: int, use_state_updates: bool) -> float:
		if self.lr_global_mode == "auto" and use_state_updates:
			base = 1.0
		else:
			base = self.lr_global_base

		factor = base
		if self.lr_global_warmup_rounds > 0 and round_idx < self.lr_global_warmup_rounds:
			factor = base * float(round_idx + 1) / float(self.lr_global_warmup_rounds)
		else:
			if self.lr_global_decay_step > 0 and round_idx >= self.lr_global_warmup_rounds:
				decay_rounds = round_idx - self.lr_global_warmup_rounds
				decay_steps = decay_rounds // self.lr_global_decay_step
				factor = base * (self.lr_global_decay_gamma ** decay_steps)

		factor = max(self.lr_global_min, min(1.0, factor))
		self.lr_global = factor
		return factor

	# ------------------------------------------------------------------
	# Helpers
	# ------------------------------------------------------------------
	def _initialise_client_profiles(self, data_dir: str, num_clients: int) -> List[Dict[str, object]]:
		compute_levels = self._expand_compute_schedule(num_clients)
		profiles: List[Dict[str, object]] = []
		for cid in range(num_clients):
			available_modalities = self._detect_modalities(data_dir, cid)
			profiles.append(
				{
					"available_modalities": available_modalities,
					"compute_level": compute_levels[cid],
				}
			)
		return profiles

	def _expand_compute_schedule(self, num_clients: int) -> List[float]:
		model_size = getattr(self.args, "model_size", None)
		model_dist = getattr(self.args, "model_dist", None)
		if model_size and model_dist:
			sizes = [float(x) for x in model_size]
			counts = [int(x) for x in model_dist]
			schedule: List[float] = []
			for size, count in zip(sizes, counts):
				schedule.extend([max(0.0, min(1.0, size))] * count)
			if len(schedule) < num_clients:
				schedule.extend([schedule[-1]] * (num_clients - len(schedule)))
			return schedule[:num_clients]
		return [1.0 for _ in range(num_clients)]

	def _detect_modalities(self, data_dir: str, client_id: int) -> List[str]:
		modalities: List[str] = []
		data_path = os.path.join(data_dir, f"data_{client_id}.pt")
		if not os.path.exists(data_path):
			return ["image", "text", "tabular"]

		data = torch.load(data_path, map_location=self.device,weights_only=False)
		if getattr(data, "v_dim", 0) > 0:
			modalities.append("image")
		if getattr(data, "t_dim", 0) > 0:
			modalities.append("text")
		tab_dim = data.x.size(1) - getattr(data, "v_dim", 0) - getattr(data, "t_dim", 0)
		if tab_dim > 0:
			modalities.append("tabular")
		if not modalities:
			modalities = ["image"]
		return modalities

