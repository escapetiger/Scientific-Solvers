"""Differentiable kernels, imported only by an explicit training call."""

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from .architecture import Block


def forward(
    batch: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    blocks: tuple[Block, ...],
    synth: torch.Tensor,
    analysis: torch.Tensor,
    edges: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map [example, node, feature] to flattened time and channel outputs."""
    h = batch @ weights["lift"] + weights["lift_bias"]
    size, n, width = h.shape
    m = len(analysis) // 2
    f = b = g = 0
    for layer, block in enumerate(blocks):
        change = h @ weights["local"][layer] + weights["bias"][layer]
        if block.kind == "fourier":
            wr, wi = weights["spectrum"][f].unbind(0)
            # [c, s] @ [[W_r, -W_i], [W_i, W_r]] for each harmonic.
            matrix = torch.cat(
                (torch.cat((wr, -wi), dim=2), torch.cat((wi, wr), dim=2)), dim=1
            )
            coeff = (analysis @ h).reshape(size, m, 2 * width)
            filt = torch.bmm(coeff.transpose(0, 1), matrix).transpose(0, 1)
            change = change + synth @ filt.reshape(size, 2 * m, width)
            f += 1
        elif block.kind == "branch":
            moments = (analysis @ h).flatten(1)
            branch = torch.tanh(
                moments @ weights["branch"][b] + weights["branch_bias"][b]
            )
            trunk = torch.tanh(synth @ weights["trunk"][b] + weights["trunk_bias"][b])
            change = change + (branch[:, None, :] * trunk) @ weights["mix"][b]
            b += 1
        elif block.kind == "graph":
            assert edges is not None
            dense = h.transpose(0, 1).reshape(n, size * width)
            pooled = torch.sparse.mm(edges, dense).reshape(n, -1, size, width)
            messages = pooled.permute(2, 0, 1, 3).reshape(size, n, -1)
            change = change + messages @ weights["message"][g]
            g += 1
        if block.activation == "silu":
            change = F.silu(change)
        elif block.activation == "tanh":
            change = torch.tanh(change)
        elif block.activation == "relu":
            change = F.relu(change)
        elif block.activation == "gelu":
            change = F.gelu(change)
        h = block.skip * h + change
    return h @ weights["head"] + weights["head_bias"]
