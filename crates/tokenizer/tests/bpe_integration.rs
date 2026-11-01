use tokenizer::normalizer::{NormalizerType, normalize};
use tokenizer::pre_tokenizer::{PreTokenizerType, pre_tokenize};
use tokenizer::text::PreTokenized;
use tokenizer::tokenizer::{BPETrainer, Model};

fn normalize_and_pre_tokenize(raw: &str, normalizer: NormalizerType) -> PreTokenized {
    let normalized = normalize(normalizer, raw).expect("normalize should succeed");
    pre_tokenize(PreTokenizerType::WhiteSpaceSplit, normalized)
        .expect("pre_tokenize should succeed")
}

fn train_model(words: &[&str], vocab_size: usize) -> tokenizer::tokenizer::BPEModel {
    let data = PreTokenized::from_words(words);
    let mut trainer = BPETrainer::default();
    trainer
        .train(&data, vocab_size)
        .expect("training should succeed");
    trainer.into_model()
}

#[test]
fn normalize_pre_tokenize_encode_decode_roundtrip() {
    // NFKC: ﬁ (U+FB01) -> "fi"
    let raw = "\u{FB01}re";
    let pre = normalize_and_pre_tokenize(raw, NormalizerType::NFKC);
    assert_eq!(pre.word(0), "fire");

    let mut trainer = BPETrainer::default();
    trainer.train(&pre, 256).expect("training should succeed");
    let model = trainer.into_model();

    let encoding = model.encode(&pre).expect("encode should succeed");
    let decoded = model.decode(encoding).expect("decode should succeed");

    assert_eq!(decoded, pre.buffer());
}

#[test]
fn encode_decode_roundtrip_single_word() {
    let model = train_model(&["hello"], 260);
    let input = PreTokenized::from_words(&["hello"]);

    let encoding = model.encode(&input).expect("encode should succeed");
    let decoded = model.decode(encoding).expect("decode should succeed");

    assert_eq!(decoded, "hello");
}

#[test]
fn encode_decode_roundtrip_preserves_concatenated_words() {
    let model = train_model(&["aa", "aaa"], 258);
    let input = PreTokenized::from_words(&["aa", "aaa"]);

    let encoding = model.encode(&input).expect("encode should succeed");
    let decoded = model.decode(encoding).expect("decode should succeed");

    assert_eq!(decoded, "aaaaa");
}

#[test]
fn training_merges_reduce_token_count_on_repetitive_corpus() {
    let raw = PreTokenized::from_words(&["aaa"]);
    let mut trainer = BPETrainer::default();
    trainer.train(&raw, 258).unwrap();
    let model = trainer.into_model();

    let encoding = model.encode(&raw).unwrap();
    assert!(
        encoding.ids().len() < 3,
        "expected merges to produce fewer than 3 token ids for \"aaa\", got {:?}",
        encoding.ids()
    );
}

#[test]
fn encode_is_deterministic_for_same_input() {
    let model = train_model(&["banana", "band"], 262);
    let input = PreTokenized::from_words(&["banana"]);

    let first = model.encode(&input).unwrap();
    let second = model.encode(&input).unwrap();

    assert_eq!(first.ids(), second.ids());
}
