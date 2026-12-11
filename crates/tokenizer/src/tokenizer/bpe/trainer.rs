use std::collections::{BinaryHeap, HashMap};

use anyhow::ensure;
use rayon::prelude::*;

use crate::text::PreTokenized;
use crate::tokenizer::bpe::model::BPEModel;
use crate::tokenizer::bpe::to_bytes;
use crate::tokenizer::{Pair, PairOccurance, PairOccuranceId, PrioQueueItem, Symbol, SymbolId};

const SENTINEL_PAIR: Pair = (SymbolId::MAX, SymbolId::MAX);

pub struct BPETrainer {
    corpus: Vec<Vec<SymbolId>>,
    symbol_map: HashMap<SymbolId, Symbol>,
    occurances: Vec<PairOccurance>,
    pair_index: HashMap<Pair, PairOccuranceId>,
    merges: Vec<Pair>,
    next_symbol_id: SymbolId,
    prio_queue: BinaryHeap<PrioQueueItem>,
}

impl Default for BPETrainer {
    fn default() -> Self {
        Self {
            corpus: Vec::new(),
            symbol_map: HashMap::new(),
            occurances: Vec::new(),
            pair_index: HashMap::new(),
            merges: Vec::new(),
            next_symbol_id: 256,
            prio_queue: BinaryHeap::new(),
        }
    }
}

impl BPETrainer {
    pub fn train(&mut self, data: &PreTokenized, vocab_size: usize) -> anyhow::Result<()> {
        ensure!(
            vocab_size >= 256,
            "vocab_size must be at least 256 (byte alphabet)"
        );

        let words = to_bytes(data);
        self.init_byte_symbols();
        self.corpus = words
            .iter()
            .map(|word| word.iter().map(|&byte| byte as SymbolId).collect())
            .collect();

        self.occurances.clear();
        self.pair_index.clear();
        self.merges.clear();
        self.prio_queue.clear();
        self.next_symbol_id = 256;

        self.build_initial_pair_stats();

        while self.symbol_map.len() < vocab_size {
            let Some(occ_id) = self.pop_valid_pair() else {
                break;
            };

            let pair = self.occurances[occ_id].value;
            let (left_id, right_id) = pair;
            let new_id = self.next_symbol_id;
            self.next_symbol_id += 1;

            let mut merged = self.symbol_map[&left_id].clone();
            merged.extend_from_slice(&self.symbol_map[&right_id]);
            self.symbol_map.insert(new_id, merged);
            self.merges.push(pair);

            self.apply_merge(occ_id, new_id);
        }

        Ok(())
    }

    pub fn into_model(self) -> BPEModel {
        BPEModel::new(self.symbol_map, self.merges)
    }

    pub fn merges(&self) -> &[Pair] {
        &self.merges
    }

    pub fn vocab_len(&self) -> usize {
        self.symbol_map.len()
    }

    fn init_byte_symbols(&mut self) {
        for byte in 0u8..=255 {
            self.symbol_map
                .entry(byte as SymbolId)
                .or_insert_with(|| vec![byte]);
        }
    }

    fn build_initial_pair_stats(&mut self) {
        let local_maps: Vec<HashMap<Pair, PairOccurance>> = self
            .corpus
            .par_iter()
            .enumerate()
            .map(|(word_id, word)| {
                let mut map = HashMap::new();
                if word.len() < 2 {
                    return map;
                }

                for index in 0..word.len() - 1 {
                    let pair = (word[index], word[index + 1]);
                    let left = if index > 0 {
                        (word[index - 1], word[index])
                    } else {
                        SENTINEL_PAIR
                    };
                    let right = if index + 2 < word.len() {
                        (word[index + 1], word[index + 2])
                    } else {
                        SENTINEL_PAIR
                    };

                    let entry = map.entry(pair).or_insert_with(|| PairOccurance {
                        value: pair,
                        count: 0,
                        left_pair: Vec::new(),
                        right_pair: Vec::new(),
                        word_ids: Vec::new(),
                        indices: Vec::new(),
                    });
                    entry.count += 1;
                    entry.word_ids.push(word_id);
                    entry.indices.push(index);
                    entry.left_pair.push(left);
                    entry.right_pair.push(right);
                }

                map
            })
            .collect();

        for local in local_maps {
            for (pair, local_occ) in local {
                let id = if let Some(&id) = self.pair_index.get(&pair) {
                    id
                } else {
                    let id = self.occurances.len();
                    self.occurances.push(PairOccurance {
                        value: pair,
                        count: 0,
                        left_pair: Vec::new(),
                        right_pair: Vec::new(),
                        word_ids: Vec::new(),
                        indices: Vec::new(),
                    });
                    self.pair_index.insert(pair, id);
                    id
                };

                let occ = &mut self.occurances[id];
                occ.count += local_occ.count;
                occ.word_ids.extend(local_occ.word_ids);
                occ.indices.extend(local_occ.indices);
                occ.left_pair.extend(local_occ.left_pair);
                occ.right_pair.extend(local_occ.right_pair);
            }
        }

        for (id, occ) in self.occurances.iter().enumerate() {
            if occ.count > 0 {
                self.prio_queue
                    .push(PrioQueueItem::new(occ.count, id, occ.value));
            }
        }
    }

    fn pop_valid_pair(&mut self) -> Option<PairOccuranceId> {
        while let Some(item) = self.prio_queue.pop() {
            let occ = &self.occurances[item.id()];
            if occ.count == 0 {
                continue;
            }
            if item.rank() == occ.count {
                return Some(item.id());
            }
        }
        None
    }

    fn apply_merge(&mut self, occ_id: PairOccuranceId, new_id: SymbolId) {
        let pair = self.occurances[occ_id].value;
        let occurrences: Vec<(usize, usize)> = {
            let occ: &PairOccurance = &self.occurances[occ_id];
            occ.word_ids
                .iter()
                .zip(occ.indices.iter())
                .map(|(&word_id, &index)| (word_id, index))
                .collect()
        };

        let mut by_word: HashMap<usize, Vec<usize>> = HashMap::new();
        for (word_id, index) in occurrences {
            by_word.entry(word_id).or_default().push(index);
        }

        let mut word_ids: Vec<usize> = by_word.keys().copied().collect();
        word_ids.sort_unstable();
        for word_id in word_ids {
            let mut items = by_word.remove(&word_id).unwrap();
            items.sort_unstable();
            let mut filtered = Vec::new();
            let mut last_end = 0usize;
            for index in items {
                if index >= last_end {
                    filtered.push(index);
                    last_end = index + 2;
                }
            }
            filtered.sort_unstable_by(|left, right| right.cmp(left));

            for index in filtered {
                let (left, right, new_left, new_right) = {
                    let word = &self.corpus[word_id];
                    if index + 1 >= word.len() || (word[index], word[index + 1]) != pair {
                        continue;
                    }

                    let left = if index > 0 {
                        (word[index - 1], word[index])
                    } else {
                        SENTINEL_PAIR
                    };
                    let right = if index + 2 < word.len() {
                        (word[index + 1], word[index + 2])
                    } else {
                        SENTINEL_PAIR
                    };
                    let new_left = (index > 0).then(|| (word[index - 1], new_id));
                    let new_right = (index + 2 < word.len()).then(|| (new_id, word[index + 2]));
                    (left, right, new_left, new_right)
                };

                if left != SENTINEL_PAIR {
                    self.bump(left, -1, word_id, index - 1);
                }
                if right != SENTINEL_PAIR {
                    self.bump(right, -1, word_id, index + 1);
                }

                {
                    let word = &mut self.corpus[word_id];
                    word[index] = new_id;
                    word.remove(index + 1);
                }

                if self.corpus[word_id].len() < 2 {
                    self.purge_occurrences_for_word(word_id);
                    continue;
                }

                self.shift_indices(word_id, index);

                if let Some(left_pair) = new_left {
                    self.bump(left_pair, 1, word_id, index - 1);
                }
                if let Some(right_pair) = new_right {
                    self.bump(right_pair, 1, word_id, index);
                }
            }
        }

        let occ = &mut self.occurances[occ_id];
        occ.count = 0;
        occ.left_pair.clear();
        occ.right_pair.clear();
        occ.word_ids.clear();
        occ.indices.clear();
        self.prio_queue.push(PrioQueueItem::new(0, occ_id, pair));
    }

    fn bump(&mut self, pair: Pair, delta: i32, word_id: usize, index: usize) {
        if delta == 0 {
            return;
        }

        let occ_id = if let Some(&id) = self.pair_index.get(&pair) {
            id
        } else if delta > 0 {
            let id = self.occurances.len();
            self.occurances.push(PairOccurance {
                value: pair,
                count: 0,
                left_pair: Vec::new(),
                right_pair: Vec::new(),
                word_ids: Vec::new(),
                indices: Vec::new(),
            });
            self.pair_index.insert(pair, id);
            id
        } else {
            return;
        };

        let occ = &mut self.occurances[occ_id];

        if delta > 0 {
            let word = &self.corpus[word_id];
            let left = if index > 0 {
                (word[index - 1], word[index])
            } else {
                SENTINEL_PAIR
            };
            let right = if index + 2 < word.len() {
                (word[index + 1], word[index + 2])
            } else {
                SENTINEL_PAIR
            };

            occ.count += 1;
            occ.word_ids.push(word_id);
            occ.indices.push(index);
            occ.left_pair.push(left);
            occ.right_pair.push(right);
        } else {
            let Some(pos) = (0..occ.word_ids.len())
                .find(|&i| occ.word_ids[i] == word_id && occ.indices[i] == index)
            else {
                return;
            };

            occ.word_ids.swap_remove(pos);
            occ.indices.swap_remove(pos);
            occ.left_pair.swap_remove(pos);
            occ.right_pair.swap_remove(pos);
            occ.count = occ.count.saturating_sub(1);
        }

        self.prio_queue
            .push(PrioQueueItem::new(occ.count, occ_id, pair));
    }

    fn shift_indices(&mut self, word_id: usize, after: usize) {
        for occ in &mut self.occurances {
            for i in 0..occ.word_ids.len() {
                if occ.word_ids[i] == word_id && occ.indices[i] > after {
                    occ.indices[i] -= 1;
                }
            }
        }
    }

    fn purge_occurrences_for_word(&mut self, word_id: usize) {
        for occ_id in 0..self.occurances.len() {
            let occ = &mut self.occurances[occ_id];
            let mut i = 0;
            while i < occ.word_ids.len() {
                if occ.word_ids[i] == word_id {
                    occ.word_ids.swap_remove(i);
                    occ.indices.swap_remove(i);
                    occ.left_pair.swap_remove(i);
                    occ.right_pair.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            if occ.count != occ.word_ids.len() {
                occ.count = occ.word_ids.len();
                self.prio_queue
                    .push(PrioQueueItem::new(occ.count, occ_id, occ.value));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_merges_most_frequent_pair_first() {
        let mut trainer = BPETrainer::default();
        let data = PreTokenized::from_words(&["aa", "aaa"]);
        trainer.train(&data, 258).unwrap();

        let a = b'a' as SymbolId;
        assert_eq!(trainer.merges()[0], (a, a));
        assert_eq!(trainer.vocab_len(), 258);
    }

    #[test]
    fn train_is_deterministic() {
        let data = PreTokenized::from_words(&["aa", "aaa", "banana"]);

        for _ in 0..10 {
            let mut first = BPETrainer::default();
            first.train(&data, 260).unwrap();

            let mut second = BPETrainer::default();
            second.train(&data, 260).unwrap();

            assert_eq!(first.merges(), second.merges());
        }
    }
}
