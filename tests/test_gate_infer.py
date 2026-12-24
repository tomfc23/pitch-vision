import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def test_normalized_preprocessing_matches_training_contract():
    from gate.infer import TrackGate

    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)

    plain = object.__new__(TrackGate)
    plain.normalize = False
    raw = plain.preprocess(image)
    normalized = object.__new__(TrackGate)
    normalized.normalize = True
    got = normalized.preprocess(image)

    cropped = image.crop((0, int(720 * .12), 1280, 720)).resize((224, 126))
    expected_raw = transforms.ToTensor()(cropped)
    mean = expected_raw.mean((-2, -1), keepdim=True)
    std = expected_raw.var((-2, -1), unbiased=False, keepdim=True).sqrt()
    expected = (expected_raw - mean) / (std + 1e-3)

    assert torch.equal(raw, expected_raw)
    assert torch.allclose(got, expected, atol=1e-6)
    assert torch.allclose(got.mean((-2, -1)), torch.zeros(3), atol=1e-5)


def test_normalized_gate_uses_calibrated_single_threshold():
    from gate.infer import NORMALIZED_THRESHOLD, TrackGate

    assert NORMALIZED_THRESHOLD == 0.4
    gate = object.__new__(TrackGate)
    gate.normalize = True
    gate.grass_fraction = lambda image: 0.99
    image = Image.new("RGB", (16, 16), (0, 255, 0))
    gate.score_frames = lambda images: np.array([0.39])
    assert gate.decide([image])["keep"] is False
    gate.score_frames = lambda images: np.array([0.40])
    assert gate.decide([image])["keep"] is True
