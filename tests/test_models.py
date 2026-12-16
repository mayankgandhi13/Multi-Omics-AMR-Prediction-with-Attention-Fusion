"""The neural networks: output shapes and the attention mechanism."""
import numpy as np
import torch

from src.models import AttentionFusion, FCGRCNN, SNPCNN1D


def test_fcgr_cnn_forward_and_embed_shapes():
    model = FCGRCNN(embed_dim=64)
    x = torch.randn(4, 1, 64, 64)
    assert model(x).shape == (4,)             # one logit per isolate
    assert model.embed(x).shape == (4, 64)    # the WGS-branch summary fusion will use


def test_snp_cnn_1d_forward_shape():
    model = SNPCNN1D(n_positions=200)
    assert model(torch.randn(3, 1, 200)).shape == (3,)


def test_attention_weights_sum_to_one_and_are_recorded():
    model = AttentionFusion(sizes=[10, 6], embed_dim=8, hidden=16)
    x = torch.randn(5, 16)                    # 10 + 6 columns side by side
    out = model(x)
    assert out.shape == (5,)
    w = model.last_weights
    assert w.shape == (5, 2)                  # one weight per source per isolate
    assert torch.allclose(w.sum(dim=1), torch.ones(5), atol=1e-5)
    assert (w >= 0).all()


def test_single_source_fusion_puts_all_weight_on_one_branch():
    # With one source there is nothing to weigh: softmax over a single score is 1.0.
    model = AttentionFusion(sizes=[12])
    model(torch.randn(7, 12))
    assert torch.allclose(model.last_weights, torch.ones(7, 1), atol=1e-6)


def test_fusion_splits_input_by_source_sizes():
    # sizes must add up to the input width, or the split is wrong.
    model = AttentionFusion(sizes=[3, 4, 5])
    model(torch.randn(2, 12))
    assert model.last_weights.shape == (2, 3)
