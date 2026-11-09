# Reviewing and labeling tariff candidates

The [canonical guide](../src/kobalos/tariffs/labeling-guide.md) is packaged with
`kobalos` and copied verbatim into each local batch as `guide.md`, with its initial
SHA-256 recorded in the manifest. Review the batch's copy at checkpoint A before
labeling; the guide is a draft until you approve it.

```sh
uv run kobalos tariffs prepare data/tariffs/sources/<snapshot-id>
uv run kobalos tariffs prepare --help
```

The command is offline and never changes the snapshot or generates labels.
Inspect `manifest.json` for candidate counts (fewer than 300 is possible),
`posts.json` for preserved cleaned context/raw record references, `exclusions.csv`
for automatic exclusions, and `duplicate_review.csv` for lexical candidates.
`labels.csv` contains the first 300 provisional rows and `replacements.csv` the
later ordered pool. Edit with a UTF-8 text/CSV editor, not a spreadsheet; retain
all context columns and follow the guide's review/replacement rules.

No human checkpoint is automatically approved. Dataset freezing, model training,
and prediction are later tasks, not part of preparation.
