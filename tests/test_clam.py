import pytest
import torch

from glovita.models.heads.mil.clam import CLAM_MB, CLAM_SB, _masked_softmax, _normalize_attention_mask


def _clam(cls, n_classes, subtyping, k_sample=4):
    torch.manual_seed(0)
    return cls(
        gate=True, size_arg="tiny", dropout=0.0, k_sample=k_sample, n_classes=n_classes, subtyping=subtyping,
        embed_dim=16, feature_prep=True, l2_normalize_features=True, layer_norm_eps=1e-6, cosine_head=True,
        cosine_scale=20.0, instance_eval=True, instance_loss_weight=1.0, attn_drop=0.0, topk_k=2, topk_tau=0.25,
        stochastic_topk=False, topk_noise_std=0.1, topk_consistency_weight=1.0,
    )


def _per_bag_instance_loss(head, x, label):
    """Reference: the per-bag instance loss averaged over the batch."""
    attention_logits, _, projected, mask = head._prepare_attention(x)
    weights = _masked_softmax(attention_logits, _normalize_attention_mask(mask, attention_logits))
    losses = [head._instance_eval_single_bag(weights[b], projected[b], label[b], mask[b]) for b in range(len(label))]
    return torch.stack([loss for loss in losses if loss is not None]).mean()


def _bags(lengths, dim=16):
    torch.manual_seed(1)
    features = torch.zeros(len(lengths), max(lengths), dim)
    mask = torch.zeros(len(lengths), max(lengths), dtype=torch.bool)
    for b, n in enumerate(lengths):
        features[b, :n] = torch.randn(n, dim)
        mask[b, :n] = True
    return {"features": features, "mask": mask}


@pytest.mark.parametrize("cls", [CLAM_SB, CLAM_MB])
@pytest.mark.parametrize("n_classes,subtyping", [(2, False), (3, True)])
def test_batched_instance_loss_matches_per_bag(cls, n_classes, subtyping):
    head = _clam(cls, n_classes, subtyping).train()
    x = _bags([9, 30, 17, 12])
    label = torch.tensor([0, 1, n_classes - 1, 1])

    head(x, label=label)
    batched = head.last_aux["instance_loss"]
    reference = _per_bag_instance_loss(head, x, label)
    assert torch.allclose(batched, reference, atol=1e-6)

    grads = torch.autograd.grad(batched, list(head.parameters()), allow_unused=True)
    ref_grads = torch.autograd.grad(reference, list(head.parameters()), allow_unused=True)
    for g, r in zip(grads, ref_grads):
        assert (g is None) == (r is None)
        if g is not None:
            assert torch.allclose(g, r, atol=1e-6)


def test_short_bag_falls_back_to_per_bag():
    head = _clam(CLAM_SB, 2, False, k_sample=8).train()
    x = _bags([20, 5, 11])  # the second bag has fewer than k_sample instances
    label = torch.tensor([1, 0, 1])
    attention_logits, _, projected, mask = head._prepare_attention(x)
    weights = _masked_softmax(attention_logits, _normalize_attention_mask(mask, attention_logits))
    assert head._instance_eval_batched(weights, projected, label, mask) is None

    head(x, label=label)
    assert torch.allclose(head.last_aux["instance_loss"], _per_bag_instance_loss(head, x, label), atol=1e-6)
