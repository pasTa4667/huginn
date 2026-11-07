use pyo3::prelude::*;

use tokenizer::normalizer::{NormalizerType, normalize};
use tokenizer::pre_tokenizer::{PreTokenizerType, pre_tokenize};
use tokenizer::text::{Encoding, PreTokenized};
use tokenizer::tokenizer::{BPEModel, BPETrainer, Model};

/// A trained byte-level BPE model.
#[pyclass(name = "BpeModel", module = "kobalos_core.tokenizer")]
pub struct PyBpeModel {
    inner: BPEModel,
}

#[pymethods]
impl PyBpeModel {
    /// Encode a list of pre-tokenized words into a flat list of token ids.
    fn encode(&self, words: Vec<String>) -> PyResult<Vec<usize>> {
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let input = PreTokenized::from_words(&refs);
        Ok(self.inner.encode(&input)?.into_ids())
    }

    /// Decode a list of token ids back into text.
    fn decode(&self, ids: Vec<usize>) -> PyResult<String> {
        Ok(self.inner.decode(Encoding::new(ids))?)
    }

    /// Ordered list of learned merges as (left_id, right_id) pairs.
    fn merges(&self) -> Vec<(usize, usize)> {
        self.inner.merges().to_vec()
    }

    /// Number of symbols in the vocabulary (256 bytes + merges).
    fn vocab_size(&self) -> usize {
        self.inner.symbol_map().len()
    }

    /// Raw bytes for a token id, or None if unknown.
    fn symbol(&self, id: usize) -> Option<Vec<u8>> {
        self.inner.symbol_map().get(&id).cloned()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&serde_json::json!({
            "format_version": 1,
            "merges": self.inner.merges(),
        }))
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        let value: serde_json::Value = serde_json::from_str(data)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        if value.get("format_version").and_then(|v| v.as_u64()) != Some(1) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "unsupported tokenizer format_version; expected 1",
            ));
        }
        let merges: Vec<(usize, usize)> = serde_json::from_value(
            value
                .get("merges")
                .cloned()
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing merges"))?,
        )
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        let inner = BPEModel::from_merges(merges)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("BpeModel(vocab_size={})", self.vocab_size())
    }
}

/// Train a byte-level BPE model on a list of pre-tokenized words.
#[pyfunction]
fn train_bpe(words: Vec<String>, vocab_size: usize) -> PyResult<PyBpeModel> {
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let data = PreTokenized::from_words(&refs);
    let mut trainer = BPETrainer::default();
    trainer.train(&data, vocab_size)?;
    Ok(PyBpeModel {
        inner: trainer.into_model(),
    })
}

fn parse_normalizer(name: &str) -> PyResult<NormalizerType> {
    match name.to_ascii_lowercase().as_str() {
        "nfc" => Ok(NormalizerType::NFC),
        "nfd" => Ok(NormalizerType::NFD),
        "nfkc" => Ok(NormalizerType::NFKC),
        "nfkd" => Ok(NormalizerType::NFKD),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown normalizer {other:?}; expected one of nfc, nfd, nfkc, nfkd"
        ))),
    }
}

fn parse_pre_tokenizer(name: &str) -> PyResult<PreTokenizerType> {
    match name.to_ascii_lowercase().as_str() {
        "whitespace" => Ok(PreTokenizerType::WhiteSpaceSplit),
        "split" => Ok(PreTokenizerType::Split),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown pre-tokenizer {other:?}; expected one of whitespace, split"
        ))),
    }
}

/// Normalize raw text and split it into words ready for BPE training/encoding.
#[pyfunction]
#[pyo3(signature = (text, normalizer = "nfkc", pre_tokenizer = "whitespace"))]
fn pre_tokenize_text(text: &str, normalizer: &str, pre_tokenizer: &str) -> PyResult<Vec<String>> {
    let normalized = normalize(parse_normalizer(normalizer)?, text)?;
    let pre = pre_tokenize(parse_pre_tokenizer(pre_tokenizer)?, normalized)?;
    Ok(pre.words().map(str::to_owned).collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBpeModel>()?;
    m.add_function(wrap_pyfunction!(train_bpe, m)?)?;
    m.add_function(wrap_pyfunction!(pre_tokenize_text, m)?)?;
    Ok(())
}
