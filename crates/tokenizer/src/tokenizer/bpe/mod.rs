mod model;
mod trainer;

pub use model::BPEModel;
pub use trainer::BPETrainer;

use crate::text::PreTokenized;
use crate::tokenizer::Symbol;

pub fn to_bytes(input: &PreTokenized) -> Vec<Symbol> {
    input
        .words()
        .map(|word| word.as_bytes().to_vec())
        .collect()
}
