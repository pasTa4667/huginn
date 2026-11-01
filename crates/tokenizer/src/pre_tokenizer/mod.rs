use crate::pre_tokenizer::basic::{SplitPreTokenizer, WhiteSpaceSplitPreTokenizer};
use crate::text::{NormalizedText, PreTokenized};

pub mod basic;

pub trait PreTokenizer {
    fn pre_tokenize(input: NormalizedText) -> anyhow::Result<PreTokenized>;
}

pub enum PreTokenizerType {
    WhiteSpaceSplit,
    Split,
}

pub fn pre_tokenize(
    pre_tokenizer: PreTokenizerType,
    input: NormalizedText,
) -> anyhow::Result<PreTokenized> {
    match pre_tokenizer {
        PreTokenizerType::WhiteSpaceSplit => WhiteSpaceSplitPreTokenizer::pre_tokenize(input),
        PreTokenizerType::Split => SplitPreTokenizer::pre_tokenize(input),
    }
}
