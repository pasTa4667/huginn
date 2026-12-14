pub mod bpe;

pub use bpe::{BPEModel, BPETrainer};

use crate::text::{Encoding, PreTokenized};

pub type Symbol = Vec<u8>;
pub type SymbolId = usize;

pub type Pair = (SymbolId, SymbolId);
pub type PairOccuranceId = usize;

/// Equality and hashing use only `value`, so equal occurrences hash alike.
#[derive(Clone, Eq)]
pub struct PairOccurance {
    pub value: Pair,
    pub count: usize,
    pub left_pair: Vec<Pair>,
    pub right_pair: Vec<Pair>,
    pub word_ids: Vec<usize>,
    pub indices: Vec<usize>,
}

impl PartialEq for PairOccurance {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl std::hash::Hash for PairOccurance {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct PrioQueueItem {
    rank: usize,
    id: PairOccuranceId,
    pair: Pair,
}

impl PrioQueueItem {
    pub fn new(rank: usize, id: PairOccuranceId, pair: Pair) -> Self {
        Self { rank, id, pair }
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn id(&self) -> PairOccuranceId {
        self.id
    }
}

impl Ord for PrioQueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank
            .cmp(&other.rank)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for PrioQueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

pub trait Model {
    fn encode(&self, input: &PreTokenized) -> anyhow::Result<Encoding>;
    fn decode(&self, encoding: Encoding) -> anyhow::Result<String>;
}

pub enum ModelType {
    BPE(BPEModel),
}

pub struct Tokenizer;

impl Tokenizer {
    pub fn encode(&self, model: ModelType, input: &PreTokenized) -> anyhow::Result<Encoding> {
        match model {
            ModelType::BPE(bpe) => bpe.encode(input),
        }
    }
}
