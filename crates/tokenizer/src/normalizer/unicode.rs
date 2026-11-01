use unicode_normalization::UnicodeNormalization;

use crate::normalizer::Normalizer;
use crate::text::NormalizedText;

pub struct NFC;
impl Normalizer for NFC {
    fn normalize(input: &str) -> anyhow::Result<NormalizedText> {
        let output = input.nfc().collect();
        Ok(NormalizedText::new(output))
    }
}

pub struct NFD;
impl Normalizer for NFD {
    fn normalize(input: &str) -> anyhow::Result<NormalizedText> {
        let output = input.nfd().collect();
        Ok(NormalizedText::new(output))
    }
}

pub struct NFKC;
impl Normalizer for NFKC {
    fn normalize(input: &str) -> anyhow::Result<NormalizedText> {
        let output = input.nfkc().collect();
        Ok(NormalizedText::new(output))
    }
}

pub struct NFKD;
impl Normalizer for NFKD {
    fn normalize(input: &str) -> anyhow::Result<NormalizedText> {
        let output = input.nfkd().collect();
        Ok(NormalizedText::new(output))
    }
}
