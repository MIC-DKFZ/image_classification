from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence

import torch
from torch import nn

from glovita.models.peft.adapt_former import first_tensor, replace_first_tensor
from glovita.models.peft.arch import (
    attach_grid_recorder,
    declared_num_prefix_tokens,
    find_patch_embed_conv,
    get_module,
    require_blocks,
    unfreeze_head,
)
from glovita.models.peft.ssf import output_dim


class VisualPromptTuning:
    """
    Visual Prompt Tuning (VPT, ECCV 2022): learnable prompt tokens in the token sequence of a ViT,
    inserted with forward hooks (no backbone edits).

    - Shallow VPT: prompts are inserted before the first block and flow through all blocks.
    - Deep VPT: prompts are inserted before the first of `deep_layers` and replaced by new,
      per-layer prompts before every following layer in `deep_layers` (all blocks by default).

    Prompts are inserted after all prefix tokens (CLS, registers, distillation token), i.e. right
    before the patch tokens, and removed again after the last block, so the encoder output (and
    any token aggregation or register slicing downstream) sees the original token layout.
    Attention modules that exclude prefix tokens from RoPE (timm Eva, PRIMUS) get their prefix
    count raised by the prompt count; DINOv3 derives it from the patch count itself.

    Parameters: `prompt_embeddings` [1, T, d] (the first prompted layer) and, for deep VPT,
    `deep_prompt_embeddings` [len(deep_layers) - 1, T, d] (the following ones), plus the
    optional projection `prompt_proj` when `project_dim` differs from the hidden size.

    Paper: https://arxiv.org/abs/2203.12119
    """

    def __init__(
        self,
        num_tokens: int = 20,
        deep: bool = False,
        project_dim: Optional[int] = None,
        dropout: float = 0.0,
        init_scale: float = 1.0,
        hidden_dim: Optional[int] = None,
        deep_layers: Optional[Sequence[int]] = None,
        *args, **kwargs,
    ) -> None:
        # Applied as `VisualPromptTuning.__init__(model, ...)`: `self` is the wrapped model,
        # which lacks this class's methods, so helpers are called through the class.
        self.num_tokens = int(num_tokens)
        self.deep = bool(deep)
        self.dropout = nn.Dropout(dropout)

        blocks = [blk for _, blk, _ in require_blocks(self.model, "visual_prompt_tuning")]
        layout = require_blocks(self.model, "visual_prompt_tuning")[0][2]
        n_blocks = len(blocks)

        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else output_dim(get_module(blocks[0], layout.norm1))
        prompt_in_dim = self.hidden_dim if project_dim is None else int(project_dim)

        if self.deep:
            layers = sorted(set(deep_layers)) if deep_layers is not None else list(range(n_blocks))
            bad = [i for i in layers if not 0 <= i < n_blocks]
            if bad or not layers:
                raise ValueError(f"VPT deep_layers must be non-empty block indices in [0, {n_blocks}), got {deep_layers}.")
        else:
            layers = [0]
        self.vpt_layers: List[int] = layers

        # Xavier-like uniform range (common VPT init heuristic)
        val = init_scale * math.sqrt(6.0 / (3 * 16 * 16 + prompt_in_dim))
        self.prompt_embeddings = nn.Parameter(torch.empty(1, self.num_tokens, prompt_in_dim))
        nn.init.uniform_(self.prompt_embeddings, -val, val)
        if len(layers) > 1:
            self.deep_prompt_embeddings = nn.Parameter(torch.empty(len(layers) - 1, self.num_tokens, prompt_in_dim))
            nn.init.uniform_(self.deep_prompt_embeddings, -val, val)
        else:
            self.register_parameter("deep_prompt_embeddings", None)

        if project_dim is not None and project_dim != self.hidden_dim:
            self.prompt_proj = nn.Linear(prompt_in_dim, self.hidden_dim)
            nn.init.kaiming_normal_(self.prompt_proj.weight, a=0.0, mode="fan_out")
        else:
            self.prompt_proj = nn.Identity()

        # Prefix-token count: declared by the encoder / backbone, else inferred from the patch grid
        self._vpt_prefix = declared_num_prefix_tokens(self)
        self._vpt_grid = None
        if self._vpt_prefix is None:
            if find_patch_embed_conv(self.model) is None:
                raise ValueError("VPT: cannot determine the number of prefix tokens of this backbone.")
            self._vpt_grid = attach_grid_recorder(self.model)

        # Attention modules that apply RoPE after their own prefix count must skip the prompts too
        for blk in blocks:
            attn = get_module(blk, layout.attn)
            if isinstance(getattr(attn, "num_prefix_tokens", None), int):
                attn.num_prefix_tokens += self.num_tokens

        VisualPromptTuning._install_hooks(self, blocks)

        for p in self.model.parameters():
            p.requires_grad = False
        for p in VisualPromptTuning.prompt_parameters(self):
            p.requires_grad = True
        unfreeze_head(self)

    def prompt_parameters(self) -> Iterable[nn.Parameter]:
        yield self.prompt_embeddings
        if isinstance(self.prompt_proj, nn.Linear):
            yield from self.prompt_proj.parameters()
        if self.deep_prompt_embeddings is not None:
            yield self.deep_prompt_embeddings

    # ---------- Internal: hooks ----------

    def _prefix_count(self, x: torch.Tensor) -> int:
        if self._vpt_prefix is not None:
            return self._vpt_prefix
        n_prefix = x.shape[1] - math.prod(self._vpt_grid.grid)
        if n_prefix < 0:
            raise RuntimeError("VPT: fewer tokens than patches; token dropping is not supported.")
        return n_prefix

    def _prompts(self, index: int, batch: int) -> torch.Tensor:
        emb = self.prompt_embeddings[0] if index == 0 else self.deep_prompt_embeddings[index - 1]
        return self.dropout(self.prompt_proj(emb).expand(batch, -1, -1))

    def _install_hooks(self, blocks: list) -> None:
        state = {}
        model = self

        def make_insert_hook(index: int):
            def hook(_module, inputs):
                x = first_tensor(inputs[0])
                if index == 0:
                    state["pos"] = VisualPromptTuning._prefix_count(model, x)
                p = state["pos"]
                if index > 0:  # drop the previous layer's prompts
                    x = torch.cat((x[:, :p], x[:, p + model.num_tokens :]), dim=1)
                x = torch.cat((x[:, :p], VisualPromptTuning._prompts(model, index, x.shape[0]), x[:, p:]), dim=1)
                return (replace_first_tensor(inputs[0], x), *inputs[1:])
            return hook

        def strip_hook(_module, _inputs, output):
            x = first_tensor(output)
            p = state["pos"]
            return replace_first_tensor(output, torch.cat((x[:, :p], x[:, p + model.num_tokens :]), dim=1))

        for index, layer in enumerate(self.vpt_layers):
            blocks[layer].register_forward_pre_hook(make_insert_hook(index))
        blocks[-1].register_forward_hook(strip_hook)
