# Kobalos

A learning playground for training different models on data from different origins.

## Language

**Source**:
An origin from which training data can be obtained, such as a hosted dataset, an external API, or manually downloaded files.
_Avoid_: Corpus, corpus snapshot

**Text source**:
A source that supplies text documents for training, independent of how those documents are stored or retrieved.
_Avoid_: Universal data provider

**Text document**:
One text example supplied by a text source. A document may contain multiple lines; it is not necessarily an entire dataset file.
_Avoid_: Line, dataset file

**Source provenance**:
Information identifying where training data came from and which source version was used, when available. Provenance alone does not preserve the data or guarantee that it remains accessible.
_Avoid_: Corpus snapshot

**Corpus**:
A collection of text selected for training, potentially drawn from one or more sources.
_Avoid_: Source, corpus snapshot

**Corpus snapshot**:
A preserved, fixed version of a corpus that identifies the exact text available for a training run.
_Avoid_: Source revision, tokenizer artifact
