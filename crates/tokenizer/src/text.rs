use std::ops::{Deref, Range};

use crate::tokenizer::SymbolId;

pub struct NormalizedText(String);

impl NormalizedText {
    pub fn new(s: String) -> Self {
        Self(s)
    }

    pub fn into_string(self) -> String {
        self.0
    }
}

impl Deref for NormalizedText {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for NormalizedText {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// One contiguous UTF-8 buffer; each span is one BPE "word" (one pre-token).
/// Every `Range` must lie on valid UTF-8 boundaries in `buffer`.
pub struct PreTokenized {
    buffer: String,
    spans: Vec<Range<usize>>,
}

impl PreTokenized {
    pub fn new(buffer: String, spans: Vec<Range<usize>>) -> Self {
        Self { buffer, spans }
    }

    /// Build from independent strings (training tests, ad-hoc corpora): append with no separator.
    pub fn from_words(words: &[&str]) -> Self {
        let mut buffer = String::new();
        let mut spans = Vec::with_capacity(words.len());
        for word in words {
            let start = buffer.len();
            buffer.push_str(word);
            spans.push(start..buffer.len());
        }
        Self { buffer, spans }
    }

    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    pub fn spans(&self) -> &[Range<usize>] {
        &self.spans
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn word(&self, i: usize) -> &str {
        let r = &self.spans[i];
        &self.buffer[r.start..r.end]
    }

    pub fn words(&self) -> impl Iterator<Item = &str> + '_ {
        self.spans.iter().map(|r| &self.buffer[r.start..r.end])
    }
}

/// Flat token id sequence (model input).
pub struct Encoding {
    pub ids: Vec<SymbolId>,
}

impl Encoding {
    pub fn new(ids: Vec<SymbolId>) -> Self {
        Self { ids }
    }

    pub fn ids(&self) -> &[SymbolId] {
        &self.ids
    }

    pub fn into_ids(self) -> Vec<SymbolId> {
        self.ids
    }
}
