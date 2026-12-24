import math

import pytest
import torch

from experiments.temporal_net import BallHeatmap, heatmap_loss, heatmap_target


@pytest.mark.parametrize("channels", [3, 9])
def test_sparse_training_does_not_collapse_to_corner(channels):
    torch.manual_seed(17)
    model = BallHeatmap(channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    x = torch.rand(4, channels, 64, 64) * .25
    points = [(16, 32), (40, 40), (32, 16), (48, 24)]
    target = torch.stack([heatmap_target(64, 64, [p]) for p in points])
    for i, (cx, cy) in enumerate(points):
        for j in range(channels // 3):
            left = cx - 4 + 4 * (j + 1 - channels // 3)
            x[i, 3*j:3*j+3, cy-4:cy+5, left:left+9] = 1
    for _ in range(40):
        optimizer.zero_grad()
        heatmap_loss(model(x), target).backward()
        optimizer.step()
    peaks = model.eval()(x).flatten(1).argmax(1)
    for peak, (cx, cy) in zip(peaks.tolist(), points):
        assert math.dist((peak % 16 * 4, peak // 16 * 4), (cx, cy)) <= 8


def test_model_output_shape_and_single_frame_control():
    with torch.no_grad():
        assert BallHeatmap()(torch.randn(2, 9, 64, 96)).shape == (2, 1, 16, 24)
        assert BallHeatmap(in_channels=3)(torch.randn(1, 3, 64, 64)).shape == (1, 1, 16, 16)
        assert BallHeatmap()(torch.randn(1, 9, 50, 70)).shape == (1, 1, 12, 17)


def test_model_rejects_input_that_does_not_match_channels():
    with pytest.raises(ValueError):
        BallHeatmap(in_channels=9)(torch.randn(1, 3, 32, 32))


def test_heatmap_target_is_empty_without_visible_centres():
    target = heatmap_target(64, 96, [])
    assert target.shape == (1, 16, 24)
    assert target.dtype == torch.float32
    assert torch.equal(target, torch.zeros(1, 16, 24))


def test_heatmap_target_has_normalized_gaussian_peaks():
    target = heatmap_target(64, 96, [(40, 28), (8, 56)])
    assert target.shape == (1, 16, 24)
    assert target.max().item() == pytest.approx(1.0)
    assert target[0, 7, 10].item() == pytest.approx(1.0)
    assert target[0, 14, 2].item() == pytest.approx(1.0)
    assert target[0, 7, 11].item() == pytest.approx(math.exp(-0.5), abs=1e-6)
    assert target[0, 0, 23].item() < 1e-6


def test_focal_loss_is_numerically_stable_and_penalizes_wrong_logits():
    logits = torch.tensor([[[[-100.0, 100.0], [100.0, -100.0]]]])
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    loss = heatmap_loss(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() > 0

    right = torch.tensor([[[[4.0, -4.0]]]])
    wrong = -right
    target = torch.tensor([[[[1.0, 0.0]]]])
    assert heatmap_loss(right, target) < heatmap_loss(wrong, target)

    zero_logit = torch.zeros(1, 1, 1, 1)
    assert heatmap_loss(zero_logit, torch.ones_like(zero_logit)).item() == pytest.approx(
        0.25 * 0.25 * math.log(2)
    )
    assert heatmap_loss(zero_logit, torch.zeros_like(zero_logit)).item() == pytest.approx(
        0.75 * 0.25 * math.log(2)
    )


def test_model_has_finite_gradients_for_visible_and_empty_targets():
    torch.manual_seed(0)
    model = BallHeatmap()
    x = torch.randn(2, 9, 32, 48, requires_grad=True)
    logits = model(x)
    target = heatmap_target(32, 48, [(12, 10)])
    loss = heatmap_loss(logits, target) + heatmap_loss(logits, heatmap_target(32, 48, []))
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
