use crate::normalizer::unicode::{NFC, NFD, NFKC, NFKD};
use crate::text::NormalizedText;

pub mod unicode;

pub trait Normalizer {
    fn normalize(input: &str) -> anyhow::Result<NormalizedText>;
}

pub enum NormalizerType {
    NFC,
    NFD,
    NFKC,
    NFKD,
}

pub fn normalize(normalizer: NormalizerType, input: &str) -> anyhow::Result<NormalizedText> {
    match normalizer {
        NormalizerType::NFC => NFC::normalize(input),
        NormalizerType::NFD => NFD::normalize(input),
        NormalizerType::NFKC => NFKC::normalize(input),
        NormalizerType::NFKD => NFKD::normalize(input),
    }
}
