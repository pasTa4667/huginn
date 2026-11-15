"""Two binary heads on a shared BERT encoder; no downloads on construction."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from transformers import BertConfig, BertModel


class TariffModel(nn.Module):
    """Accept a random or pretrained BERT; return two raw (batch,) logits."""

    def __init__(self, encoder: BertModel) -> None:
        super().__init__()
        self.encoder = encoder
        self.tariff_head = nn.Linear(encoder.config.hidden_size, 1)
        self.impact_head = nn.Linear(encoder.config.hidden_size, 1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # BERT's pooler transforms the first ([CLS]) token into one vector per post.
        # https://huggingface.co/docs/transformers/v5.22.2/en/model_doc/bert#transformers.BertModel
        pooled = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        ).pooler_output
        return self.tariff_head(pooled).squeeze(-1), self.impact_head(pooled).squeeze(-1)


@dataclass(frozen=True)
class TaskLosses:
    tariff: Tensor
    impact: Tensor

    @property
    def total(self) -> Tensor:
        return self.tariff + self.impact


def masked_losses(
    tariff_logits: Tensor,
    impact_logits: Tensor,
    tariff_targets: Tensor,
    impact_targets: Tensor,
) -> TaskLosses:
    """Mean tariff BCE plus mean applicable impact BCE, with equal task weights.

    Inputs are aligned, nonempty one-dimensional tensors. Tariff targets are
    binary; impact targets on true tariff rows are binary or NaN (missing).
    Non-tariff impact placeholders are ignored, regardless of their value.
    Dataset JSON nulls must become NaN, never bearish/zero, when batching.
    """
    tensors = (tariff_logits, impact_logits, tariff_targets, impact_targets)
    if any(t.ndim != 1 or t.numel() == 0 or t.shape != tariff_logits.shape for t in tensors):
        raise ValueError("loss inputs must be aligned nonempty one-dimensional tensors")
    if not ((tariff_targets == 0) | (tariff_targets == 1)).all():
        raise ValueError("tariff targets must be binary")
    mask = (tariff_targets == 1) & ~torch.isnan(impact_targets)
    if not ((impact_targets[mask] == 0) | (impact_targets[mask] == 1)).all():
        raise ValueError("applicable impact targets must be binary or NaN for missing")

    # Select BEFORE BCE: multiplying an unmasked NaN loss by zero still gives NaN.
    criterion = nn.BCEWithLogitsLoss()
    tariff = criterion(tariff_logits, tariff_targets.to(dtype=tariff_logits.dtype))
    impact = (
        criterion(impact_logits[mask], impact_targets[mask].to(dtype=impact_logits.dtype))
        if mask.any()
        else impact_logits[mask].sum()  # differentiable zero, even for an empty subset
    )
    return TaskLosses(tariff, impact)


def run_smoke() -> dict[str, float]:
    """One CPU backward pass on random tiny BERT and synthetic IDs, seed 42.

    No tokenizer, pretrained weights, dataset, network, or output artifacts.
    Raises RuntimeError on nonfinite loss or missing/nonfinite/zero gradient paths.
    """
    torch.manual_seed(42)
    config = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    model = TariffModel(BertModel(config)).cpu().train()
    ids = torch.tensor([[2, 5, 3, 0], [2, 6, 7, 3], [2, 8, 3, 0]], device="cpu")
    tariff, impact = model(ids, attention_mask=(ids != 0).long())
    losses = masked_losses(
        tariff,
        impact,
        torch.tensor([1.0, 0.0, 1.0], device="cpu"),
        torch.tensor([1.0, float("nan"), 0.0], device="cpu"),
    )
    report = {
        "tariff_loss": losses.tariff.item(),
        "impact_loss": losses.impact.item(),
        "total_loss": losses.total.item(),
    }
    if not all(torch.isfinite(loss) for loss in (losses.tariff, losses.impact, losses.total)):
        raise RuntimeError("smoke produced nonfinite loss")
    losses.total.backward()
    for name in ("encoder", "tariff_head", "impact_head"):
        grads = [parameter.grad for parameter in getattr(model, name).parameters()]
        if not all(grad is not None and torch.isfinite(grad).all() for grad in grads):
            raise RuntimeError(f"{name}: missing or nonfinite gradients")
        if not any(torch.count_nonzero(grad) for grad in grads):
            raise RuntimeError(f"{name}: zero gradients")
    return report
