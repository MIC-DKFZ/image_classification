from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sparse_topk_attention(
    attention_logits: torch.Tensor,
    *,
    k: int = 2,
    tau: float = 0.25,
    stochastic: bool = True,
    training: bool = True,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sparse top-k attention weights from raw attention logits."""
    original_dim = attention_logits.dim()
    if original_dim == 1:
        logits = attention_logits.unsqueeze(0).unsqueeze(0)
    elif original_dim == 2:
        logits = attention_logits.unsqueeze(0)
    elif original_dim == 3:
        logits = attention_logits
    else:
        raise ValueError(
            f"sparse_topk_attention expects 1D/2D/3D attention, got shape={tuple(attention_logits.shape)}"
        )

    mask_3d = _normalize_attention_mask(mask, logits)
    if stochastic and training:
        uniform = torch.rand_like(logits).clamp_min(1e-9)
        logits = logits + (-torch.log(-torch.log(uniform)))
    logits = logits / float(tau)
    weights = _masked_softmax(logits, mask_3d)

    if mask_3d is not None:
        valid_counts = mask_3d.sum(dim=-1).clamp_min(1)
        max_k = int(valid_counts.min().item())
    else:
        max_k = logits.shape[-1]
    k_eff = max(1, min(int(k), max_k))
    topk_idx = weights.topk(k_eff, dim=-1).indices
    topk_mask = torch.zeros_like(weights).scatter_(-1, topk_idx, 1.0)
    sparse = weights * topk_mask
    sparse = sparse / (sparse.sum(dim=-1, keepdim=True) + eps)

    if original_dim == 1:
        return sparse.squeeze(0).squeeze(0), topk_idx.squeeze(0).squeeze(0)
    if original_dim == 2:
        return sparse.squeeze(0), topk_idx.squeeze(0)
    return sparse, topk_idx


class CosineClassifier(nn.Module):
    def __init__(self, dim: int, num_classes: int, scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        weight = F.normalize(self.weight, dim=-1)
        return self.scale * (x @ weight.t())


class CosineBinaryHead(nn.Module):
    def __init__(self, dim: int, scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, dim))
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        weight = F.normalize(self.weight, dim=-1)
        return self.scale * (x @ weight.t())


class FeaturePrep(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, l2_normalize: bool = True):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim, eps=eps)
        self.l2_normalize = bool(l2_normalize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        if self.l2_normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x

    def linearized(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with the LayerNorm std and the L2 norm held constant (LN-rule of LRP), which makes it affine in x."""
        ln = self.layer_norm
        std = (x.var(dim=-1, unbiased=False, keepdim=True) + ln.eps).sqrt().detach()
        x = (x - x.mean(dim=-1, keepdim=True)) / std * ln.weight + ln.bias
        if self.l2_normalize:
            x = x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12).detach()
        return x


class AttnNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, n_classes: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x), x


class GatedAttnNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, n_classes: int):
        super().__init__()
        a_layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        b_layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Sigmoid()]
        if dropout > 0:
            a_layers.append(nn.Dropout(dropout))
            b_layers.append(nn.Dropout(dropout))
        self.attention_a = nn.Sequential(*a_layers)
        self.attention_b = nn.Sequential(*b_layers)
        self.attention_c = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.attention_a(x)
        b = self.attention_b(x)
        return self.attention_c(a * b), x


def _normalize_attention_mask(mask: torch.Tensor | None, attention: torch.Tensor) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if attention.dim() != 3:
        raise ValueError(f"Expected 3D attention for mask normalization, got {attention.dim()}D.")
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    if mask.dim() != 2:
        raise ValueError(f"Expected 1D/2D mask, got shape={tuple(mask.shape)}")
    if mask.shape[0] != attention.shape[0] or mask.shape[1] != attention.shape[2]:
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} is incompatible with attention shape {tuple(attention.shape)}."
        )
    return mask.unsqueeze(1).expand(-1, attention.shape[1], -1)


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return F.softmax(logits, dim=-1)
    masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    weights = F.softmax(masked_logits, dim=-1)
    weights = weights * mask.to(dtype=weights.dtype)
    denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return weights / denom


def _attention_dropout_mask(
    attention_logits: torch.Tensor,
    *,
    p_drop: float,
    training: bool,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not training or p_drop <= 0:
        return None

    dropout_mask = torch.rand_like(attention_logits).gt(p_drop)
    if valid_mask is not None:
        dropout_mask = dropout_mask & valid_mask
        top_source = attention_logits.masked_fill(~valid_mask, torch.finfo(attention_logits.dtype).min)
    else:
        top_source = attention_logits
    top_idx = top_source.argmax(dim=-1, keepdim=True)
    dropout_mask.scatter_(-1, top_idx, True)
    return dropout_mask


def _select_topk(scores: torch.Tensor, k: int, *, largest: bool, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is not None:
        fill_value = torch.finfo(scores.dtype).min if largest else torch.finfo(scores.dtype).max
        scores = scores.masked_fill(~valid_mask, fill_value)
        valid_count = int(valid_mask.sum().item())
    else:
        valid_count = int(scores.numel())
    if valid_count <= 0:
        raise ValueError("Cannot select top-k instances from an empty bag.")
    return torch.topk(scores, k=min(k, valid_count), largest=largest).indices


def _unpack_bag_input(x: torch.Tensor | dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(x, dict):
        if "features" not in x:
            raise KeyError("MIL bag input dict must contain a 'features' entry.")
        features = x["features"]
        mask = x.get("mask")
    else:
        features = x
        mask = None

    if features.ndim not in (2, 3):
        raise ValueError(
            f"CLAM expects a bag tensor with shape [N, D] or [B, N, D], got {tuple(features.shape)}."
        )

    if mask is not None:
        if mask.ndim == 1 and features.ndim == 2:
            return features, mask.bool()
        if mask.ndim == 2 and features.ndim == 3:
            return features, mask.bool()
        raise ValueError(
            f"Bag mask shape {tuple(mask.shape)} is incompatible with feature shape {tuple(features.shape)}."
        )
    return features, None


class _BaseClam(nn.Module):
    consumes_raw_features = True

    def __init__(
        self,
        *,
        gate: bool,
        size_arg: str,
        dropout: float,
        k_sample: int,
        n_classes: int,
        subtyping: bool,
        embed_dim: int,
        feature_prep: bool,
        l2_normalize_features: bool,
        layer_norm_eps: float,
        cosine_head: bool,
        cosine_scale: float,
        instance_eval: bool,
        instance_loss_weight: float,
        attn_drop: float,
        topk_k: int,
        topk_tau: float,
        stochastic_topk: bool,
        topk_noise_std: float,
        topk_consistency_weight: float,
    ):
        super().__init__()
        self.size_dict = {
            "tiny": [embed_dim, 256, 128],
            "small": [embed_dim, 512, 256],
            "big": [embed_dim, 512, 384],
        }
        if size_arg not in self.size_dict:
            raise ValueError(f"Unknown CLAM size_arg={size_arg!r}.")

        size = self.size_dict[size_arg]
        prep_layers: list[nn.Module] = []
        if feature_prep:
            prep_layers.append(
                FeaturePrep(
                    size[0],
                    eps=layer_norm_eps,
                    l2_normalize=l2_normalize_features,
                )
            )
        prep_layers.extend([nn.Linear(size[0], size[1]), nn.ReLU()])
        if dropout > 0:
            prep_layers.append(nn.Dropout(dropout))
        attention_cls = GatedAttnNet if gate else AttnNet
        prep_layers.append(
            attention_cls(
                input_dim=size[1],
                hidden_dim=size[2],
                dropout=dropout,
                n_classes=self._attention_branches(n_classes),
            )
        )
        self.attention_net = nn.Sequential(*prep_layers)
        self.instance_classifiers = nn.ModuleList(
            [nn.Linear(size[1], 2) for _ in range(n_classes)]
        )
        self.instance_loss_fn = nn.CrossEntropyLoss()
        self.k_sample = int(k_sample)
        self.n_classes = int(n_classes)
        self.subtyping = bool(subtyping)
        self.instance_eval_enabled = bool(instance_eval)
        self.instance_loss_weight = float(instance_loss_weight)
        self.attn_drop = float(attn_drop)
        self.k_topk = int(topk_k)
        self.attn_tau = float(topk_tau)
        self.stochastic_topk = bool(stochastic_topk)
        self.topk_noise_std = float(topk_noise_std)
        self.topk_consistency_weight = float(topk_consistency_weight)
        self.projected_dim = int(size[1])
        self.classifiers = self._build_classifiers(
            hidden_dim=size[1],
            n_classes=n_classes,
            cosine_head=cosine_head,
            cosine_scale=cosine_scale,
        )
        self.last_aux: dict[str, torch.Tensor] = {}

    @staticmethod
    def create_positive_targets(length: int, device: torch.device) -> torch.Tensor:
        return torch.ones(length, device=device, dtype=torch.long)

    @staticmethod
    def create_negative_targets(length: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(length, device=device, dtype=torch.long)

    def _attention_branches(self, n_classes: int) -> int:
        raise NotImplementedError

    def _build_classifiers(
        self,
        *,
        hidden_dim: int,
        n_classes: int,
        cosine_head: bool,
        cosine_scale: float,
    ) -> nn.Module:
        raise NotImplementedError

    def _bag_logits(self, bag_features: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _prepare_attention(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        features, mask = _unpack_bag_input(x)
        raw_attention, projected = self.attention_net(features)

        if raw_attention.dim() == 2:
            attention_logits = raw_attention.transpose(1, 0).unsqueeze(0)
            projected = projected.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)
        else:
            attention_logits = raw_attention.transpose(1, 2)

        valid_mask = _normalize_attention_mask(mask, attention_logits)
        keep_mask = _attention_dropout_mask(
            attention_logits,
            p_drop=self.attn_drop,
            training=self.training,
            valid_mask=valid_mask,
        )
        # attention dropout only acts on the pooling weights; the returned logits (used for the
        # instance selection, top-k branch and attention outputs) are the undropped ones
        pooling_logits = attention_logits
        if keep_mask is not None:
            if valid_mask is not None:
                keep_mask = keep_mask & valid_mask
            pooling_logits = attention_logits.masked_fill(
                ~keep_mask, torch.finfo(attention_logits.dtype).min
            )

        attention_weights = _masked_softmax(pooling_logits, valid_mask)
        bag_features = torch.matmul(attention_weights, projected)
        if features.dim() == 2:
            bag_features = bag_features.squeeze(0)
            attention_weights = attention_weights.squeeze(0)
            attention_logits = attention_logits.squeeze(0)
            projected = projected.squeeze(0)
        return attention_logits, bag_features, projected, mask

    def _in_class_mask(self, label: torch.Tensor, batch_size: int) -> torch.Tensor:
        """(B, C) bool: the classes each bag belongs to. Class indices (one per bag, multiclass) are one-hot
        encoded; multi-hot targets (one entry per bag and class, multilabel) are used directly."""
        if self.n_classes > 1 and label.numel() == batch_size * self.n_classes:
            return label.reshape(batch_size, self.n_classes) > 0.5
        if label.numel() != batch_size:
            raise ValueError(
                f"CLAM instance loss expects one class index or {self.n_classes} multi-hot entries per bag, "
                f"got a label of shape {tuple(label.shape)} for {batch_size} bag(s)."
            )
        return F.one_hot(label.reshape(-1).long(), num_classes=self.n_classes).bool()

    def _instance_eval_single_bag(
        self,
        attention_weights: torch.Tensor,
        projected_features: torch.Tensor,
        label: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        inst_labels = self._in_class_mask(label, 1)[0].tolist()
        total_inst_loss: torch.Tensor | None = None
        valid_mask = mask if mask is not None else None

        for class_index, classifier in enumerate(self.instance_classifiers):
            inst_label = int(inst_labels[class_index])
            branch_attention = attention_weights[min(class_index, attention_weights.shape[0] - 1)]

            if inst_label == 1:
                loss = self._positive_negative_instance_loss(
                    branch_attention,
                    projected_features,
                    classifier,
                    valid_mask=valid_mask,
                )
            elif self.subtyping:
                loss = self._out_of_class_instance_loss(
                    branch_attention,
                    projected_features,
                    classifier,
                    valid_mask=valid_mask,
                )
            else:
                continue
            total_inst_loss = loss if total_inst_loss is None else total_inst_loss + loss

        if total_inst_loss is None:
            return None
        if self.subtyping and len(self.instance_classifiers) > 0:
            total_inst_loss = total_inst_loss / len(self.instance_classifiers)
        return total_inst_loss

    def _instance_eval_batched(
        self,
        attention_weights: torch.Tensor,
        projected_features: torch.Tensor,
        label: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Instance loss of all bags at once: the same losses as `_instance_eval_single_bag`, averaged
        over the batch, without per-bag host syncs. `attention_weights` is (B, branches, N),
        `projected_features` (B, N, H). Returns None if a bag has fewer than k_sample instances,
        which the per-bag path handles."""
        k = self.k_sample
        min_instances = attention_weights.shape[-1] if mask is None else int(mask.sum(dim=-1).min())
        if min_instances < k:
            return None

        branches = [min(c, attention_weights.shape[1] - 1) for c in range(self.n_classes)]
        scores = attention_weights[:, branches]  # (B, C, N): attention branch used by each class
        top_scores, bottom_scores = scores, scores
        if mask is not None:
            valid = mask.unsqueeze(1)
            top_scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            bottom_scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).max)

        def instance_logits(idx: torch.Tensor) -> torch.Tensor:
            # (B, C, k) indices -> (B, C, k, 2) logits of each class's instance classifier
            features = projected_features.unsqueeze(1).expand(-1, self.n_classes, -1, -1)
            gathered = torch.gather(features, 2, idx.unsqueeze(-1).expand(-1, -1, -1, features.shape[-1]))
            return torch.stack([clf(gathered[:, c]) for c, clf in enumerate(self.instance_classifiers)], dim=1)

        def mean_ce(logits: torch.Tensor, target: int) -> torch.Tensor:
            targets = torch.full(logits.shape[:3], target, dtype=torch.long, device=logits.device)
            return F.cross_entropy(logits.flatten(0, 2), targets.flatten(), reduction="none").view(logits.shape[:3]).mean(-1)

        top_logits = instance_logits(top_scores.topk(k, dim=-1).indices)
        bottom_logits = instance_logits(bottom_scores.topk(k, dim=-1, largest=False).indices)
        in_class = self._in_class_mask(label, attention_weights.shape[0])  # (B, C)
        # in-class: top-k are positives, bottom-k negatives (equal counts, so the mean of both halves);
        # out-of-class (subtyping): top-k are negatives
        out_of_class = mean_ce(top_logits, 0) if self.subtyping else torch.zeros_like(in_class, dtype=top_logits.dtype)
        losses = torch.where(in_class, (mean_ce(top_logits, 1) + mean_ce(bottom_logits, 0)) / 2, out_of_class)
        per_bag = losses.sum(dim=1)
        if self.subtyping:
            per_bag = per_bag / len(self.instance_classifiers)
        return per_bag.mean()

    def _positive_negative_instance_loss(
        self,
        attention: torch.Tensor,
        projected_features: torch.Tensor,
        classifier: nn.Module,
        *,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        device = projected_features.device
        top_pos_idx = _select_topk(attention, self.k_sample, largest=True, valid_mask=valid_mask)
        top_neg_idx = _select_topk(attention, self.k_sample, largest=False, valid_mask=valid_mask)
        top_pos = torch.index_select(projected_features, dim=0, index=top_pos_idx)
        top_neg = torch.index_select(projected_features, dim=0, index=top_neg_idx)
        pos_targets = self.create_positive_targets(top_pos.shape[0], device)
        neg_targets = self.create_negative_targets(top_neg.shape[0], device)
        all_instances = torch.cat([top_pos, top_neg], dim=0)
        all_targets = torch.cat([pos_targets, neg_targets], dim=0)
        logits = classifier(all_instances)
        return self.instance_loss_fn(logits, all_targets)

    def _out_of_class_instance_loss(
        self,
        attention: torch.Tensor,
        projected_features: torch.Tensor,
        classifier: nn.Module,
        *,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        device = projected_features.device
        top_idx = _select_topk(attention, self.k_sample, largest=True, valid_mask=valid_mask)
        top_features = torch.index_select(projected_features, dim=0, index=top_idx)
        neg_targets = self.create_negative_targets(top_features.shape[0], device)
        logits = classifier(top_features)
        return self.instance_loss_fn(logits, neg_targets)

    def get_aux_loss(self) -> torch.Tensor | None:
        return self.last_aux.get("loss")

    def _topk_consistency_loss(
        self,
        *,
        attention_logits: torch.Tensor,
        projected_features: torch.Tensor,
        mask: torch.Tensor | None,
        reference_logits: torch.Tensor,
    ) -> torch.Tensor:
        topk_attention, topk_indices = sparse_topk_attention(
            attention_logits,
            k=self.k_topk,
            tau=self.attn_tau,
            stochastic=self.stochastic_topk,
            training=self.training,
            mask=mask,
        )

        if projected_features.dim() == 2:
            perturbed_features = projected_features.clone()
            noise = torch.randn(
                (topk_indices.numel(), perturbed_features.shape[-1]),
                device=perturbed_features.device,
                dtype=perturbed_features.dtype,
            ) * self.topk_noise_std
            flat_indices = topk_indices.reshape(-1)
            perturbed_features[flat_indices] = perturbed_features[flat_indices] + noise
        else:
            perturbed_features = projected_features.clone()
            batch_size = projected_features.shape[0]
            for batch_idx in range(batch_size):
                batch_indices = topk_indices[batch_idx].reshape(-1)
                noise = torch.randn(
                    (batch_indices.numel(), perturbed_features.shape[-1]),
                    device=perturbed_features.device,
                    dtype=perturbed_features.dtype,
                ) * self.topk_noise_std
                perturbed_features[batch_idx, batch_indices] = (
                    perturbed_features[batch_idx, batch_indices] + noise
                )

        perturbed_bag_features = torch.matmul(topk_attention, perturbed_features)
        perturbed_logits = self._bag_logits(perturbed_bag_features)
        return F.mse_loss(perturbed_logits, reference_logits)

    def forward(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        *,
        label: torch.Tensor | None = None,
        attention_only: bool = False,
    ) -> torch.Tensor:
        attention_logits, bag_features, projected_features, mask = self._prepare_attention(x)
        if attention_only:
            return attention_logits

        logits = self._bag_logits(bag_features)
        self.last_aux = {}
        total_aux_loss: torch.Tensor | None = None

        # a training regulariser (random noise): skipped in eval so validation losses are deterministic
        if self.training and self.stochastic_topk and self.topk_consistency_weight > 0:
            topk_loss = self._topk_consistency_loss(
                attention_logits=attention_logits,
                projected_features=projected_features,
                mask=mask,
                reference_logits=logits.detach(),
            )
            self.last_aux["topk_consistency_loss"] = topk_loss
            total_aux_loss = topk_loss * self.topk_consistency_weight

        if self.instance_eval_enabled and label is not None:
            if attention_logits.dim() == 2:
                instance_loss = self._instance_eval_single_bag(
                    attention_weights=_masked_softmax(
                        attention_logits.unsqueeze(0),
                        _normalize_attention_mask(mask, attention_logits.unsqueeze(0)),
                    ).squeeze(0),
                    projected_features=projected_features,
                    label=label,
                    mask=None if mask is None else mask.reshape(-1),
                )
            else:
                batch_losses = []
                mask_batch = mask
                attention_weights = _masked_softmax(
                    attention_logits,
                    _normalize_attention_mask(mask, attention_logits),
                )
                instance_loss = self._instance_eval_batched(attention_weights, projected_features, label, mask)
                for batch_idx in range(attention_logits.shape[0] if instance_loss is None else 0):
                    batch_losses.append(
                        self._instance_eval_single_bag(
                            attention_weights=attention_weights[batch_idx],
                            projected_features=projected_features[batch_idx],
                            label=label[batch_idx],
                            mask=None if mask_batch is None else mask_batch[batch_idx],
                        )
                    )
                valid_losses = [loss for loss in batch_losses if loss is not None]
                if valid_losses:
                    instance_loss = torch.stack(valid_losses).mean()
            if instance_loss is not None and self.instance_loss_weight > 0:
                self.last_aux["instance_loss"] = instance_loss
                weighted_instance_loss = instance_loss * self.instance_loss_weight
                total_aux_loss = (
                    weighted_instance_loss
                    if total_aux_loss is None
                    else total_aux_loss + weighted_instance_loss
                )

        if total_aux_loss is not None:
            self.last_aux["loss"] = total_aux_loss

        return logits

    def forward_with_attn(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        *,
        return_topk: bool = False,
        k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attention_logits, bag_features, _, mask = self._prepare_attention(x)
        logits = self._bag_logits(bag_features)
        if not return_topk:
            return logits, attention_logits

        attention_topk, topk_indices = sparse_topk_attention(
            attention_logits,
            k=self.k_topk if k is None else k,
            tau=self.attn_tau,
            stochastic=self.stochastic_topk,
            training=self.training,
            mask=mask,
        )
        return logits, attention_logits, attention_topk, topk_indices

    def forward_for_heatmap(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention_logits, bag_features, _, _ = self._prepare_attention(x)
        logits = self._bag_logits(bag_features)
        return logits, attention_logits

    # explanations (used by glovita.explain)

    def instance_embedding(self, features: torch.Tensor) -> torch.Tensor:
        """Projected instances h' = ReLU(W prep(x)) that the attention pooling averages."""
        return self.attention_net[:-1](features)

    def forward_from_embedding(self, hidden: torch.Tensor) -> torch.Tensor:
        """Bag logits from unpadded projected instances (N, H) or (B, N, H)."""
        raw_attention, _ = self.attention_net[-1](hidden)
        attention = torch.softmax(raw_attention.transpose(-1, -2), dim=-1)
        return self._bag_logits(torch.matmul(attention, hidden))

    def lrp_linearized(self, features: torch.Tensor) -> torch.Tensor:
        """Pre-activations of h' with the normalisation denominators held constant: affine in the instance features."""
        x = features
        for module in self.attention_net[:-1]:
            if isinstance(module, FeaturePrep):
                x = module.linearized(x)
            elif isinstance(module, nn.Linear):
                return module(x)
        raise RuntimeError("CLAM attention net has no instance projection layer.")

    @torch.no_grad()
    def explain_instances(self, features: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Explain the score `target @ logits` of one unpadded bag (N, D) with xMIL-LRP (Hense et al., NeurIPS 2024).

        The attention weights (AH-rule) and the norm inside a cosine classifier (LN-rule) are held constant,
        so the score is linear in the projected instances and decomposes exactly: score = sum(lrp) + bias.
        `lrp_scale` (N, H) is the relevance per unit of the pre-activations returned by `lrp_linearized`
        (zero for inactive ReLU units); it carries the relevance further into the instance features.
        """
        hidden = self.instance_embedding(features)
        raw_attention, _ = self.attention_net[-1](hidden)
        attention = torch.softmax(raw_attention.transpose(0, 1), dim=-1)  # (K, N), K attention branches
        bag = attention @ hidden
        weight, bias = self._linearized_classifier(bag)  # (C, K, H), (C,)
        target = target.to(hidden)
        scale = attention.transpose(0, 1) @ torch.einsum("c,ckh->kh", target, weight)  # (N, H)
        explained_class = int(target.argmax())
        instance_logits = self.instance_classifiers[min(explained_class, len(self.instance_classifiers) - 1)](hidden)
        return {
            "score": target @ self._bag_logits(bag).reshape(-1),
            "bias": target @ bias,
            "lrp": (scale * hidden).sum(dim=-1),
            "lrp_scale": scale * (hidden > 0),
            "attention": attention[min(explained_class, attention.shape[0] - 1)],
            "instance": instance_logits[:, 1] - instance_logits[:, 0],
        }

    def _linearized_classifier(self, bag_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Weights (C, K, H) and bias (C,) of the bag classifier, linear in the K branch features for a fixed bag."""
        raise NotImplementedError


class CLAM_SB(_BaseClam):
    def _attention_branches(self, n_classes: int) -> int:
        _ = n_classes
        return 1

    def _build_classifiers(
        self,
        *,
        hidden_dim: int,
        n_classes: int,
        cosine_head: bool,
        cosine_scale: float,
    ) -> nn.Module:
        if cosine_head:
            return CosineClassifier(hidden_dim, n_classes, scale=cosine_scale)
        return nn.Linear(hidden_dim, n_classes)

    def _bag_logits(self, bag_features: torch.Tensor) -> torch.Tensor:
        if bag_features.dim() == 3:
            bag_features = bag_features.squeeze(1)
        return self.classifiers(bag_features)

    def _linearized_classifier(self, bag_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        classifier = self.classifiers
        if isinstance(classifier, CosineClassifier):
            weight = classifier.scale * F.normalize(classifier.weight, dim=-1) / bag_features[0].norm().clamp_min(1e-12)
            return weight.unsqueeze(1), weight.new_zeros(weight.shape[0])
        return classifier.weight.unsqueeze(1), classifier.bias


class CLAM_MB(_BaseClam):
    def _attention_branches(self, n_classes: int) -> int:
        return n_classes

    def _build_classifiers(
        self,
        *,
        hidden_dim: int,
        n_classes: int,
        cosine_head: bool,
        cosine_scale: float,
    ) -> nn.Module:
        if cosine_head:
            return nn.ModuleList(
                [CosineBinaryHead(hidden_dim, scale=cosine_scale) for _ in range(n_classes)]
            )
        return nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_classes)])

    def _bag_logits(self, bag_features: torch.Tensor) -> torch.Tensor:
        if bag_features.dim() == 2:
            bag_features = bag_features.unsqueeze(0)
        batch_size = bag_features.shape[0]
        logits = torch.empty(batch_size, self.n_classes, device=bag_features.device)
        for class_index, classifier in enumerate(self.classifiers):
            logits[:, class_index] = classifier(bag_features[:, class_index, :]).squeeze(-1)
        return logits

    def _linearized_classifier(self, bag_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = bag_features.new_zeros(self.n_classes, *bag_features.shape)
        bias = bag_features.new_zeros(self.n_classes)
        for class_index, classifier in enumerate(self.classifiers):
            if isinstance(classifier, CosineBinaryHead):
                norm = bag_features[class_index].norm().clamp_min(1e-12)
                weight[class_index, class_index] = classifier.scale * F.normalize(classifier.weight[0], dim=-1) / norm
            else:
                weight[class_index, class_index] = classifier.weight[0]
                bias[class_index] = classifier.bias[0]
        return weight, bias
