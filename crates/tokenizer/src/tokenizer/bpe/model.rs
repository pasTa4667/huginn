use std::collections::HashMap;

use anyhow::anyhow;

use crate::text::{Encoding, PreTokenized};
use crate::tokenizer::{Model, Pair, Symbol, SymbolId, bpe::to_bytes};

pub struct BPEModel {
    symbol_map: HashMap<SymbolId, Symbol>,
    merges: Vec<Pair>,
}

impl BPEModel {
    pub fn new(symbol_map: HashMap<SymbolId, Symbol>, merges: Vec<Pair>) -> Self {
        Self { symbol_map, merges }
    }

    pub fn from_merges(merges: Vec<Pair>) -> anyhow::Result<Self> {
        let mut symbol_map: HashMap<SymbolId, Symbol> = (0u8..=255)
            .map(|byte| (byte as SymbolId, vec![byte]))
            .collect();
        for (index, &(left, right)) in merges.iter().enumerate() {
            let left_symbol = symbol_map
                .get(&left)
                .ok_or_else(|| anyhow!("invalid merge {index}: unknown left symbol {left}"))?;
            let right_symbol = symbol_map
                .get(&right)
                .ok_or_else(|| anyhow!("invalid merge {index}: unknown right symbol {right}"))?;
            let mut merged = left_symbol.clone();
            merged.extend_from_slice(right_symbol);
            symbol_map.insert(256 + index, merged);
        }
        Ok(Self { symbol_map, merges })
    }

    pub fn merges(&self) -> &[Pair] {
        &self.merges
    }

    pub fn symbol_map(&self) -> &HashMap<SymbolId, Symbol> {
        &self.symbol_map
    }

    fn apply_merge(&self, word: &mut Vec<SymbolId>, a: SymbolId, b: SymbolId, new_id: SymbolId) {
        let mut i = 0;
        let mut out = Vec::with_capacity(word.len());
        while i < word.len() {
            if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                out.push(new_id);
                i += 2;
            } else {
                out.push(word[i]);
                i += 1;
            }
        }
        *word = out;
    }
}

impl Model for BPEModel {
    fn encode(&self, input: &PreTokenized) -> anyhow::Result<Encoding> {
        let bytes = to_bytes(input);
        let mut words: Vec<Vec<SymbolId>> = bytes
            .iter()
            .map(|word| word.iter().map(|&byte| byte as SymbolId).collect())
            .collect();

        for (i, &(a, b)) in self.merges.iter().enumerate() {
            let new_id = 256 + i;
            for word in &mut words {
                self.apply_merge(word, a, b, new_id);
            }
        }

        Ok(Encoding::new(words.iter().flatten().copied().collect()))
    }

    fn decode(&self, encoding: Encoding) -> anyhow::Result<String> {
        let mut bytes: Vec<u8> = Vec::with_capacity(encoding.ids.len());

        for id in encoding.ids {
            let sym = self
                .symbol_map
                .get(&id)
                .ok_or_else(|| anyhow!("[bpe model] Unknown token id: {}", id))?;
            bytes.extend(sym);
        }

        Ok(String::from_utf8(bytes)?)
    }
}
