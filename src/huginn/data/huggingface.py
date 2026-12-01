"""Hugging Face text datasets pinned to a resolved commit revision."""

from collections.abc import Iterator

from datasets import load_dataset
from huggingface_hub import HfApi


class HuggingFaceTextSource:
    """Resolve a revision on construction; stream dataset rows on iteration."""

    def __init__(
        self,
        *,
        dataset_name: str = "Salesforce/wikitext",
        dataset_config: str = "wikitext-103-raw-v1",
        split: str = "train",
        revision: str = "main",
    ) -> None:
        resolved_revision = HfApi().dataset_info(dataset_name, revision=revision).sha
        if not isinstance(resolved_revision, str) or not resolved_revision:
            raise ValueError("dataset revision could not be resolved to a commit SHA")
        self._provenance = {
            "dataset": dataset_name,
            "dataset_config": dataset_config,
            "split": split,
            "revision": resolved_revision,
            "requested_revision": revision,
        }

    @property
    def provenance(self) -> dict[str, str]:
        return self._provenance.copy()

    def iter_texts(self) -> Iterator[str]:
        dataset = load_dataset(
            self._provenance["dataset"],
            self._provenance["dataset_config"],
            split=self._provenance["split"],
            streaming=True,
            revision=self._provenance["revision"],
        )
        for index, row in enumerate(dataset):
            text = row.get("text")
            if not isinstance(text, str):
                raise ValueError(f"dataset row {index} has no text string")
            yield text
