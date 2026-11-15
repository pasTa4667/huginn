import math
import socket

import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel

from kobalos.cli import main
from kobalos.tariffs.model import TariffModel, masked_losses, run_smoke


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("model tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture
def model():
    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    return TariffModel(BertModel(config)).eval()


@pytest.mark.parametrize("batch_size", [1, 3])
def test_forward_keeps_batch_dimension_and_returns_raw_logits(model, batch_size):
    with torch.no_grad():
        model.tariff_head.weight.zero_()
        model.tariff_head.bias.fill_(2.0)
        model.impact_head.weight.zero_()
        model.impact_head.bias.fill_(-3.0)
    ids = torch.tensor([[2, 5, 3, 0]] * batch_size)
    tariff, impact = model(ids, attention_mask=(ids != 0).long())
    assert tariff.shape == impact.shape == (batch_size,)
    torch.testing.assert_close(tariff, torch.full((batch_size,), 2.0))
    torch.testing.assert_close(impact, torch.full((batch_size,), -3.0))
    assert isinstance(model.encoder, BertModel)
    assert isinstance(model.tariff_head, nn.Linear)
    assert isinstance(model.impact_head, nn.Linear)


def test_losses_match_hand_computed_means_with_different_denominators():
    losses = masked_losses(
        torch.tensor([0.0, math.log(3), -math.log(3), 0.0]),
        torch.tensor([math.log(3), 99.0, 0.0, -99.0]),
        torch.tensor([1.0, 0.0, 1.0, 1.0]),
        torch.tensor([1.0, float("nan"), 0.0, float("nan")]),
    )
    expected_tariff = (2 * math.log(2) + 2 * math.log(4)) / 4
    expected_impact = (math.log(4 / 3) + math.log(2)) / 2
    assert losses.tariff.item() == pytest.approx(expected_tariff)
    assert losses.impact.item() == pytest.approx(expected_impact)
    assert losses.total.item() == pytest.approx(expected_tariff + expected_impact)


@pytest.mark.parametrize("placeholder", [0.0, 1.0, -123.0, float("nan"), float("inf")])
def test_non_tariff_placeholders_do_not_change_loss_or_impact_head_gradients(model, placeholder):
    results = []
    for value in [0.0, placeholder]:
        model.zero_grad(set_to_none=True)
        tariff, impact = model(torch.tensor([[2, 5, 3], [2, 6, 3], [2, 7, 3]]))
        losses = masked_losses(
            tariff,
            impact,
            torch.tensor([1.0, 0.0, 1.0]),
            torch.tensor([1.0, value, float("nan")]),
        )
        losses.total.backward()
        results.append(
            (losses.total.detach(), *(p.grad.clone() for p in model.impact_head.parameters()))
        )
    for before, after in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("tariff_targets", [[0.0, 0.0], [1.0, 1.0]])
def test_empty_impact_subset_has_finite_zero_loss_and_zero_gradients(model, tariff_targets):
    tariff, impact = model(torch.tensor([[2, 5, 3], [2, 6, 3]]))
    losses = masked_losses(
        tariff, impact, torch.tensor(tariff_targets), torch.full((2,), float("nan"))
    )
    assert losses.impact.item() == 0.0
    assert torch.isfinite(losses.total)
    losses.total.backward()
    for parameter in model.impact_head.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0


@pytest.mark.parametrize("task", ["tariff", "impact"])
def test_each_task_reaches_shared_encoder_and_its_own_head(model, task):
    tariff, impact = model(torch.tensor([[2, 5, 3]]))
    losses = masked_losses(tariff, impact, torch.ones(1), torch.ones(1))
    getattr(losses, task).backward()
    for module in [model.encoder, getattr(model, f"{task}_head")]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)
    other_head = model.impact_head if task == "tariff" else model.tariff_head
    assert all(p.grad is None for p in other_head.parameters())


@pytest.mark.parametrize(
    ("tariff_targets", "impact_targets", "message"),
    [
        ([2.0], [1.0], "tariff targets"),
        ([float("nan")], [1.0], "tariff targets"),
        ([1.0], [-1.0], "impact targets"),
        ([1.0], [float("inf")], "impact targets"),
    ],
)
def test_invalid_targets_are_rejected(tariff_targets, impact_targets, message):
    with pytest.raises(ValueError, match=message):
        masked_losses(
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor(tariff_targets),
            torch.tensor(impact_targets),
        )


@pytest.mark.parametrize("shape", [(0,), (2,), (1, 1)])
def test_empty_mismatched_or_broadcastable_batches_are_rejected(shape):
    with pytest.raises(ValueError, match="nonempty.*one-dimensional"):
        masked_losses(torch.zeros(1), torch.zeros(shape), torch.ones(1), torch.ones(1))


def test_smoke_cli_reports_finite_losses_and_all_gradient_paths(capsys):
    assert main(["tariffs", "smoke"]) == 0
    output = capsys.readouterr().out
    assert "random" in output and "synthetic" in output
    assert "tariff_loss=" in output and "impact_loss=" in output and "total_loss=" in output
    for name in ["encoder", "tariff_head", "impact_head"]:
        assert f"{name}: finite nonzero gradients" in output


@pytest.mark.parametrize("fault", ["detached", "nonfinite", "zero_gradient"])
def test_smoke_rejects_broken_gradient_paths(monkeypatch, fault):
    original = TariffModel.forward

    def broken(self, *args, **kwargs):
        tariff, impact = original(self, *args, **kwargs)
        if fault == "detached":
            impact = impact.detach()
        elif fault == "nonfinite":
            impact = impact * float("nan")
        else:
            impact = impact * 0
        return tariff, impact

    monkeypatch.setattr(TariffModel, "forward", broken)
    with pytest.raises(RuntimeError, match="loss|gradient"):
        run_smoke()


def test_smoke_rejects_nonfinite_gradients_even_with_finite_losses(monkeypatch):
    original = TariffModel.__init__

    def corrupt_gradient(self, encoder):
        original(self, encoder)
        self.impact_head.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))

    monkeypatch.setattr(TariffModel, "__init__", corrupt_gradient)
    with pytest.raises(RuntimeError, match="nonfinite gradients"):
        run_smoke()


def test_smoke_cli_failure_is_nonzero_and_clear(monkeypatch, capsys):
    def fail():
        raise RuntimeError("invalid gradients")

    monkeypatch.setattr("kobalos.tariffs.model.run_smoke", fail)
    assert main(["tariffs", "smoke"]) == 1
    assert "tariffs smoke: invalid gradients" in capsys.readouterr().err
