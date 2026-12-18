"""Offline contracts for the vehicle mask head: designs, combined model."""

import pytest
import torch
from torchvision.models import resnet18

from huginn.vehicles import mask_model as model
from huginn.vehicles import usability_model


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return resnet18(weights=None, num_classes=2).eval()


@pytest.fixture
def heads(encoder):
    torch.manual_seed(1)
    return encoder, usability_model.UsabilityHead().eval()


def _inputs(n=2):
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(n, 3, 224, 224, generator=generator)
    return x, torch.tensor([[300, 200], [96, 640]][:n])


def test_encode_maps_follows_resnet_forward(encoder):
    x, _ = _inputs()
    with torch.inference_mode():
        maps = model.encode_maps(encoder, x)
        layer4, logits = usability_model.encode(encoder, x)
        expected = encoder(x)
    assert [m.shape[1:] for m in maps] == [(64, 56, 56), (128, 28, 28), (256, 14, 14), (512, 7, 7)]
    assert torch.equal(maps[-1], layer4)
    assert torch.equal(encoder.fc(torch.flatten(encoder.avgpool(maps[-1]), 1)), expected)
    assert torch.equal(logits, expected)


def _expected_parameters(width: int, edge: bool) -> int:
    laterals = sum(channels * width + width for channels in (64, 128, 256, 512))
    smooth = 9 * width * width + 2 * width  # 3×3 conv without bias, batch norm
    e = model.EDGE_WIDTH if edge else 0
    stem = (27 * e + 2 * e + 9 * e * e + 2 * e) if edge else 0
    return laterals + smooth + stem + 9 * (width + e) + 1


def test_designs_are_registered_with_their_parameter_counts():
    assert tuple(model.DESIGNS) == ("w16", "w16e", "w32", "w32e", "w64", "w64e")
    counts = model.parameter_counts()
    assert counts == {
        name: _expected_parameters(width, edge) for name, (width, edge) in model.DESIGNS.items()
    }
    assert counts["w16"] < counts["w16e"] < counts["w32"] < counts["w64e"] < 120_000
    with pytest.raises(ValueError, match="unknown mask design"):
        model.decoder("w48")


@pytest.mark.parametrize("name", ["w16", "w16e", "w32", "w32e", "w64", "w64e"])
def test_every_design_outputs_one_224_mask_per_image(encoder, name):
    x, _ = _inputs()
    decoder = model.decoder(name).eval()
    with torch.inference_mode():
        logits = decoder(model.encode_maps(encoder, x), x)
    assert logits.shape == (2, 1, 224, 224)
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()


def test_edge_path_reads_the_input_and_plain_designs_do_not(encoder):
    x, _ = _inputs()
    with torch.inference_mode():
        maps = model.encode_maps(encoder, x)
        for name, edge in (("w16", False), ("w16e", True)):
            torch.manual_seed(3)
            decoder = model.decoder(name).eval()
            changed = not torch.equal(decoder(maps, x), decoder(maps, x + 1))
            assert changed == edge


@pytest.mark.parametrize("training", [False, True])
def test_one_pass_keeps_orientation_and_usability_bit_identical(heads, training):
    encoder, head = heads
    x, size = _inputs()
    with torch.inference_mode():
        expected = encoder(x)
        expected_usability = usability_model.UsabilityModel(encoder, head)(x, size)[1]
    combined = model.VehicleModel(encoder, head, model.decoder("w32e"))
    combined.train(training)
    with torch.no_grad():
        orientation, usability, mask = combined(x, size)
    assert torch.equal(orientation, expected)
    assert torch.equal(usability, expected_usability)
    assert mask.shape == (2, 1, 224, 224)
    assert combined.mask.training == training
    assert not combined.encoder.training and not combined.usability.training


def test_only_the_decoder_requires_grad(heads):
    encoder, head = heads
    combined = model.VehicleModel(encoder, head, model.decoder("w16"))
    frozen = [*combined.encoder.parameters(), *combined.usability.parameters()]
    assert frozen and not any(p.requires_grad for p in frozen)
    assert all(p.requires_grad for p in combined.mask.parameters())
    trainable = {id(p) for p in combined.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in combined.mask.parameters()}
