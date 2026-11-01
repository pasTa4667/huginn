use regex::Regex;

use crate::pre_tokenizer::PreTokenizer;
use crate::text::{NormalizedText, PreTokenized};

/// Splits string slice by whitespace.
pub struct WhiteSpaceSplitPreTokenizer;
impl PreTokenizer for WhiteSpaceSplitPreTokenizer {
    fn pre_tokenize(input: NormalizedText) -> anyhow::Result<PreTokenized> {
        let buffer = input.into_string();
        let mut spans = Vec::new();
        let mut offset = 0;
        let mut rest = buffer.as_str();
        while let Some(token) = rest.split_whitespace().next() {
            let start_in_rest = rest
                .find(token)
                .expect("split_whitespace token must appear in remainder");
            offset += start_in_rest;
            spans.push(offset..offset + token.len());
            offset += token.len();
            rest = &rest[start_in_rest + token.len()..];
        }
        Ok(PreTokenized::new(buffer, spans))
    }
}

/// Splits string slice by characters, includes whitespaces in the output.
pub struct SplitPreTokenizer;
impl PreTokenizer for SplitPreTokenizer {
    fn pre_tokenize(input: NormalizedText) -> anyhow::Result<PreTokenized> {
        let buffer = input.into_string();
        let re = Regex::new(r"\s+\S+|\S+")?;
        let spans: Vec<_> = re
            .find_iter(&buffer)
            .map(|m| m.start()..m.end())
            .collect();
        Ok(PreTokenized::new(buffer, spans))
    }
}

#[cfg(test)]
mod tests {
    use super::SplitPreTokenizer;
    use crate::pre_tokenizer::PreTokenizer;
    use crate::text::NormalizedText;

    #[test]
    fn split_pre_tokenizer_preserves_leading_whitespace_on_tokens() {
        let tokens = SplitPreTokenizer::pre_tokenize(NormalizedText::new(
            "hello  world".to_string(),
        ))
        .unwrap();
        assert_eq!(tokens.words().collect::<Vec<_>>(), vec!["hello", "  world"]);
    }
}
