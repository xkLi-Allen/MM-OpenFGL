from __future__ import annotations
import math
from typing import Dict, Iterable, List, Optional
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.hooks import RemovableHandle
DEFAULT_MODALITY_KEYWORDS: Dict[str, Iterable[str]] = {
    "image": ("image", "vision", "visual", "v_", "v_gcn"),
    "text": ("text", "language", "t_", "t_gcn"),
    "tabular": ("tab", "mlp", "fusion", "fc"),
}


class FIARSEModelAdapter(nn.Module):
    """Wrap an existing mm_openfgl model and add FIARSE masking utilities."""

    def __init__(
        self,
        base_model: nn.Module,
        modality_keywords: Optional[Dict[str, Iterable[str]]] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.modality_keywords = modality_keywords or DEFAULT_MODALITY_KEYWORDS

        self._mask_handles: List[RemovableHandle] = []
        self._mask_dict: Dict[str, Tensor] = {}
        self._current_profile: Optional[Dict[str, object]] = None

    # ------------------------------------------------------------------
    # Delegation helpers
    # ------------------------------------------------------------------
    def forward(self, *args, **kwargs):  # type: ignore[override]
        return self.base_model(*args, **kwargs)

    def __getattr__(self, name: str):
        if name in {"base_model", "modality_keywords", "_mask_handles", "_mask_dict", "_current_profile"}:
            return super().__getattr__(name)
        return getattr(self.base_model, name)

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return self.base_model.parameters(recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True):  # type: ignore[override]
        return self.base_model.named_parameters(prefix, recurse)

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        return self.base_model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        return self.base_model.load_state_dict(state_dict, strict)

    def to(self, *args, **kwargs):  # type: ignore[override]
        self.base_model = self.base_model.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    # ------------------------------------------------------------------
    # Mask management
    # ------------------------------------------------------------------
    def clear_masks(self) -> None:
        for handle in self._mask_handles:
            handle.remove()
        self._mask_handles.clear()
        self._mask_dict.clear()
        self._current_profile = None

    def generate_mask(
        self,
        profile: Optional[Dict[str, object]] = None,
        *,
        topk: bool = True,
        bern: bool = False,
        mask_override: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Tensor]:
        profile = profile or {}
        available_modalities = set(profile.get("available_modalities", ["image", "text", "tabular"]))
        keep_ratio = float(profile.get("compute_level", 1.0))
        keep_ratio = max(0.0, min(1.0, keep_ratio))
        mask_override = mask_override or {}

        mode = "topk" if topk else ("bern" if bern else "topk")
        self.clear_masks()

        for name, param in self.base_model.named_parameters():
            if not param.requires_grad:
                continue

            param_device = param.device
            override_mask = mask_override.get(name)
            # Only trust override masks that match shape; otherwise regenerate locally to avoid heterogeneity crashes
            if override_mask is not None and override_mask.shape == param.data.shape:
                mask = override_mask.to(param_device, dtype=param.data.dtype)
            else:
                modality = self._classify_modality(name)
                if modality is not None and modality not in available_modalities:
                    mask = torch.zeros_like(param.data)
                else:
                    mask = self._create_sparse_mask(param.data, keep_ratio, mode)

            param.data.mul_(mask)
            handle = param.register_hook(self._mask_hook(mask))
            self._mask_handles.append(handle)
            self._mask_dict[name] = mask

        self._current_profile = {
            "available_modalities": list(available_modalities),
            "compute_level": keep_ratio,
            "mode": mode,
        }
        return self._mask_dict

    def _classify_modality(self, param_name: str) -> Optional[str]:
        lower_name = param_name.lower()
        for modality, keywords in self.modality_keywords.items():
            for kw in keywords:
                if kw and kw in lower_name:
                    return modality
        return None

    def _create_sparse_mask(self, tensor: Tensor, keep_ratio: float, mode: str) -> Tensor:
        if keep_ratio >= 1.0 or tensor.numel() == 0:
            return torch.ones_like(tensor)
        if keep_ratio <= 0.0:
            return torch.zeros_like(tensor)

        if mode == "topk":
            flat = tensor.detach().abs().view(-1)
            k = int(math.ceil(flat.numel() * keep_ratio))
            k = max(1, min(flat.numel(), k))
            threshold = torch.topk(flat, k, largest=True, sorted=False).values.min()
            mask = (tensor.detach().abs() >= threshold).to(tensor.dtype)
        else:  # bernoulli
            prob = torch.full_like(tensor, keep_ratio)
            mask = torch.bernoulli(prob)
        return mask

    @staticmethod
    def _mask_hook(mask: Tensor):
        def hook(grad: Tensor) -> Tensor:
            return grad * mask

        return hook

    @property
    def current_mask(self) -> Dict[str, Tensor]:
        return self._mask_dict

    @property
    def current_profile(self) -> Optional[Dict[str, object]]:
        return self._current_profile


def wrap_model_with_fiarse(model: nn.Module, modality_keywords: Optional[Dict[str, Iterable[str]]] = None) -> FIARSEModelAdapter:
    if isinstance(model, FIARSEModelAdapter):
        return model
    return FIARSEModelAdapter(model, modality_keywords)
