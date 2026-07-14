import os
import pickle
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf, open_dict
from os import path as osp

from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from mm_openfgl.data.processing import processing
from mm_openfgl.configs.config import load_yaml_to_namespace


def _namespace_to_dict(obj):
	if isinstance(obj, dict):
		return {k: _namespace_to_dict(v) for k, v in obj.items()}
	if isinstance(obj, SimpleNamespace):
		return {k: _namespace_to_dict(v) for k, v in vars(obj).items()}
	if hasattr(obj, "__dict__") and not isinstance(obj, type):
		return {k: _namespace_to_dict(v) for k, v in vars(obj).items()}
	if isinstance(obj, list):
		return [_namespace_to_dict(v) for v in obj]
	return obj


def _import_g2image_modules():
	from mm_openfgl.g2image.process import preprocess_dataset
	from mm_openfgl.g2image.train import main as train_entry
	from mm_openfgl.g2image.test import main as test_entry

	return preprocess_dataset, train_entry, test_entry


def _build_g2image_cfg(args):
	if not hasattr(args, "task_config") or args.task_config is None:
		config_path = os.path.abspath(
			os.path.join(os.path.dirname(__file__), "../configs/task/g2image.yaml")
		)
		args.task_config = load_yaml_to_namespace(config_path)

	if isinstance(args.model, (list, tuple)) and args.model:
		model_name = args.model[0]
	elif isinstance(args.model, str) and args.model:
		model_name = args.model
	else:
		model_name = "gcn"

	model_cfg = {
		"name": model_name,
		"num_layers": getattr(args, "num_layers", 2),
		"dropout": getattr(args, "dropout", 0.0),
		"heads": getattr(args, "gt_heads", getattr(args, "gat_heads", 4)),
		"hyper_num": getattr(args, "hyper_num", 8),
		"alpha": getattr(args, "alpha", 0.1),
		"beta": getattr(args, "beta", 0.1),
	}

	cfg = OmegaConf.create(
		{
			"dataset": _namespace_to_dict(args.dataset),
			"model": model_cfg,
			"task": _namespace_to_dict(args.task_config),
		}
	)

	return cfg


def _apply_g2image_paths(cfg):
	with open_dict(cfg):
		dataset_name = cfg.dataset.name
		model_name = cfg.model.name if "name" in cfg.model else "model"
		base_output_dir = cfg.task.output_dir
		base_logging_dir = cfg.task.logging_dir
		base_test_output_dir = cfg.task.test_output_dir if "test_output_dir" in cfg.task else None
		base_model_dir = cfg.task.model_dir if "model_dir" in cfg.task else None

		cfg.task.output_dir = os.path.join(base_output_dir, dataset_name, model_name)
		cfg.task.train_data_dir = os.path.join(cfg.dataset.data_root, dataset_name, "train")
		cfg.task.save_data_path = os.path.join(cfg.dataset.data_root, dataset_name)
		cfg.task.test_dir = os.path.join(cfg.dataset.data_root, dataset_name, "test")
		cfg.task.logging_dir = os.path.join(base_logging_dir, dataset_name, model_name)
		cfg.task.pretrained_image_embedding_dir = cfg.dataset.v_emb_path
		cfg.task.image_path = cfg.dataset.image_path

		if base_test_output_dir:
			cfg.task.test_output_dir = os.path.join(base_test_output_dir, dataset_name, model_name)
		if base_model_dir in (None, "", base_output_dir):
			cfg.task.model_dir = cfg.task.output_dir
		cfg.task.test_dir = os.path.join(cfg.dataset.data_root, dataset_name, "test")


def _is_processed(cfg):
	asin_map_path = os.path.join(cfg.task.save_data_path, "processed", "node_2_asin.pt")
	train_meta_path = os.path.join(cfg.task.save_data_path, "train", "metadata.jsonl")
	test_meta_path = os.path.join(cfg.task.save_data_path, "test", "metadata.jsonl")

	def check_file_valid(path):
		return os.path.exists(path) and os.path.getsize(path) > 0

	return (
		check_file_valid(asin_map_path)
		and check_file_valid(train_meta_path)
		and check_file_valid(test_meta_path)
	)


class G2ImageTask(BaseTask):
	def __init__(self, args, client_id, data, data_dir, device):
		super(G2ImageTask, self).__init__(args, client_id, data, data_dir, device)

	def train(self):
		preprocess_dataset, train_entry, _ = _import_g2image_modules()

		cfg = _build_g2image_cfg(self.args)
		with open_dict(cfg):
			cfg.task.mode = "train"
			cfg.task.device = str(self.device)
		_apply_g2image_paths(cfg)

		if not _is_processed(cfg):
			preprocess_dataset(cfg)

		os.makedirs(cfg.task.output_dir, exist_ok=True)
		OmegaConf.save(cfg, os.path.join(cfg.task.output_dir, "hydra_config.yaml"))
		train_entry(cfg)

	def evaluate(self, splitted_data=None, mute=False):
		_, _, test_entry = _import_g2image_modules()

		cfg = _build_g2image_cfg(self.args)
		with open_dict(cfg):
			cfg.task.mode = "test"
			cfg.task.device = str(self.device)
		_apply_g2image_paths(cfg)
		test_entry(cfg)
		return None

	@property
	def default_model(self):
		return load_node_edge_level_default_model(
			self.args,
			input_dim=self.num_feats,
			output_dim=self.num_global_classes,
			v_feat_dim=self.data.v_dim,
			t_feat_dim=self.data.t_dim,
			device=self.device,
			num_nodes=self.num_samples,
			client_id=self.client_id,
		)

	@property
	def default_optim(self):
		if self.args.optim == "adam":
			from torch.optim import Adam

			return Adam

	@property
	def num_samples(self):
		return self.data.x.shape[0]

	@property
	def num_feats(self):
		return self.data.x.shape[1]

	@property
	def num_global_classes(self):
		return self.data.num_global_classes

	@property
	def default_loss_fn(self):
		if self.args.dp_mech != "no_dp":
			return nn.CrossEntropyLoss(reduction="none")
		return nn.CrossEntropyLoss()

	@property
	def default_train_val_test_split(self):
		if self.client_id is None:
			return None
		return self.args.dataset.train_ratio, self.args.dataset.val_ratio, self.args.dataset.test_ratio

	@property
	def train_val_test_path(self):
		if self.args.train_val_test == "default_split":
			return osp.join(self.data_dir, "node_cls", "default_split")
		split_dir = f"split_{self.args.train_val_test}"
		return osp.join(self.data_dir, "node_cls", split_dir)

	def load_train_val_test_split(self):
		if self.client_id is None and len(self.args.dataset_name) == 1:
			glb_train = []
			glb_val = []
			glb_test = []

			for client_id in range(self.args.num_clients):
				glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{client_id}.pkl")
				glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{client_id}.pkl")
				glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{client_id}.pkl")

				with open(glb_train_path, "rb") as file:
					glb_train_data = pickle.load(file)
					glb_train += glb_train_data

				with open(glb_val_path, "rb") as file:
					glb_val_data = pickle.load(file)
					glb_val += glb_val_data

				with open(glb_test_path, "rb") as file:
					glb_test_data = pickle.load(file)
					glb_test += glb_test_data

			train_mask = idx_to_mask_tensor(glb_train, self.num_samples).bool()
			val_mask = idx_to_mask_tensor(glb_val, self.num_samples).bool()
			test_mask = idx_to_mask_tensor(glb_test, self.num_samples).bool()

		else:
			train_path = osp.join(self.train_val_test_path, f"train_{self.client_id}.pt")
			val_path = osp.join(self.train_val_test_path, f"val_{self.client_id}.pt")
			test_path = osp.join(self.train_val_test_path, f"test_{self.client_id}.pt")
			glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{self.client_id}.pkl")
			glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{self.client_id}.pkl")
			glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{self.client_id}.pkl")

			if (
				osp.exists(train_path)
				and osp.exists(val_path)
				and osp.exists(test_path)
				and osp.exists(glb_train_path)
				and osp.exists(glb_val_path)
				and osp.exists(glb_test_path)
			):
				train_mask = torch.load(train_path)
				val_mask = torch.load(val_path)
				test_mask = torch.load(test_path)
			else:
				train_mask, val_mask, test_mask = self.local_subgraph_train_val_test_split(
					self.data, self.args.train_val_test
				)

				if not osp.exists(self.train_val_test_path):
					os.makedirs(self.train_val_test_path)

				torch.save(train_mask, train_path)
				torch.save(val_mask, val_path)
				torch.save(test_mask, test_path)

				if len(self.args.dataset_name) == 1:
					glb_train_id = []
					glb_val_id = []
					glb_test_id = []
					for id_train in train_mask.nonzero():
						glb_train_id.append(self.data.global_map[id_train.item()])
					for id_val in val_mask.nonzero():
						glb_val_id.append(self.data.global_map[id_val.item()])
					for id_test in test_mask.nonzero():
						glb_test_id.append(self.data.global_map[id_test.item()])
					with open(glb_train_path, "wb") as file:
						pickle.dump(glb_train_id, file)
					with open(glb_val_path, "wb") as file:
						pickle.dump(glb_val_id, file)
					with open(glb_test_path, "wb") as file:
						pickle.dump(glb_test_id, file)

		self.train_mask = train_mask.to(self.device)
		self.val_mask = val_mask.to(self.device)
		self.test_mask = test_mask.to(self.device)

		self.splitted_data = {
			"data": self.data,
			"train_mask": self.train_mask,
			"val_mask": self.val_mask,
			"test_mask": self.test_mask,
		}

		self.processed_data = processing(
			args=self.args,
			splitted_data=self.splitted_data,
			processed_dir=self.data_dir,
			client_id=self.client_id,
		)

	def local_subgraph_train_val_test_split(self, local_subgraph, split, shuffle=True):
		num_nodes = local_subgraph.x.shape[0]

		if split == "default_split":
			train_, val_, test_ = self.default_train_val_test_split
		else:
			train_, val_, test_ = extract_floats(split)

		train_mask = idx_to_mask_tensor([], num_nodes)
		val_mask = idx_to_mask_tensor([], num_nodes)
		test_mask = idx_to_mask_tensor([], num_nodes)
		for class_i in range(local_subgraph.num_global_classes):
			class_i_node_mask = local_subgraph.y == class_i
			num_class_i_nodes = class_i_node_mask.sum()

			class_i_node_list = mask_tensor_to_idx(class_i_node_mask)
			if shuffle:
				np.random.shuffle(class_i_node_list)
			train_mask += idx_to_mask_tensor(class_i_node_list[: int(train_ * num_class_i_nodes)], num_nodes)
			val_mask += idx_to_mask_tensor(
				class_i_node_list[int(train_ * num_class_i_nodes) : int((train_ + val_) * num_class_i_nodes)],
				num_nodes,
			)
			test_mask += idx_to_mask_tensor(
				class_i_node_list[
					int((train_ + val_) * num_class_i_nodes) : min(
						num_class_i_nodes, int((train_ + val_ + test_) * num_class_i_nodes)
					)
				],
				num_nodes,
			)

		train_mask = train_mask.bool()
		val_mask = val_mask.bool()
		test_mask = test_mask.bool()
		return train_mask, val_mask, test_mask
