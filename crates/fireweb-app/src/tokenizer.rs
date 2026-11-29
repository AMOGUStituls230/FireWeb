//! Tokenizer for FireWeb `.fwb` models — Rust port of `python/fireweb/tokenizer.py`.
//!
//! Reads the tokenizer KV section embedded in the `.fwb` (via `fireweb_master`),
//! then provides `encode` / `decode` / `apply_chat_template` covering:
//!   * byte-level BPE models (GPT-2/Qwen style: `tokenizer.ggml.merges` present)
//!   * greedy longest-match models (SentencePiece style, `▁` prefixes)
//!
//! This mirrors the Python implementation closely so prompt ids produced here
//! match `FireWebTokenizer` exactly.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use fireweb_master::gguf::GgufMetadataValue;
use fireweb_master::fwb::FwbFile;

// ---------------------------------------------------------------------------
// GPT-2 bytes <-> unicode mapping (identical to python _gpt2_bytes_to_unicode)
// ---------------------------------------------------------------------------

fn build_b2u() -> Vec<char> {
    // table indexed by BYTE VALUE -> unicode char (python _gpt2_bytes_to_unicode)
    let mut table = vec!['\u{fffd}'; 256];
    for b in 0u8..=255 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if printable {
            table[b as usize] = b as char;
        }
    }
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if !printable {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

// We can't use once_cell; build once per process via std::sync::Once.
// indexed by byte -> unicode char; built once per process.
fn b2u_table() -> &'static [char] {
    static TABLE: std::sync::OnceLock<Vec<char>> = std::sync::OnceLock::new();
    TABLE.get_or_init(build_b2u).as_slice()
}

fn u2b_map() -> HashMap<char, u8> {
    b2u_table().iter().enumerate().map(|(b, &c)| (c, b as u8)).collect()
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

pub struct FwbTokenizer {
    pub id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    pub bos_token_id: i64,
    pub eos_token_id: i64,
    pub pad_token_id: i64,
    unk_token_id: i64,
    chat_template: Option<String>,
    bpe_ranks: HashMap<(String, String), u32>,
    special_tokens: HashMap<String, u32>,
    special_re: Option<regex::Regex>,
    pretoken_re: Option<regex::Regex>,
    use_bpe: bool,
}

fn get_kv<'a>(kv: &'a [(String, GgufMetadataValue)], key: &str) -> Option<&'a GgufMetadataValue> {
    kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn val_i64(v: Option<&GgufMetadataValue>, default: i64) -> i64 {
    match v {
        Some(GgufMetadataValue::Uint8(x)) => *x as i64,
        Some(GgufMetadataValue::Int8(x)) => *x as i64,
        Some(GgufMetadataValue::Uint16(x)) => *x as i64,
        Some(GgufMetadataValue::Int16(x)) => *x as i64,
        Some(GgufMetadataValue::Uint32(x)) => *x as i64,
        Some(GgufMetadataValue::Int32(x)) => *x as i64,
        Some(GgufMetadataValue::Uint64(x)) => *x as i64,
        Some(GgufMetadataValue::Int64(x)) => *x,
        _ => default,
    }
}

fn val_strings(v: Option<&GgufMetadataValue>) -> Vec<String> {
    match v {
        Some(GgufMetadataValue::Array(arr)) => arr
            .iter()
            .filter_map(|x| match x {
                GgufMetadataValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        Some(GgufMetadataValue::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

fn val_u32s(v: Option<&GgufMetadataValue>) -> Vec<u32> {
    match v {
        Some(GgufMetadataValue::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as u32))
            .collect(),
        _ => Vec::new(),
    }
}

impl FwbTokenizer {
    /// Load tokenizer data from a `.fwb` file.
    pub fn from_fwb(path: &Path) -> std::io::Result<Self> {
        let f = std::fs::File::open(path)?;
        let mut fwb = FwbFile::open(&mut std::io::BufReader::new(f))?;
        let kv = std::mem::take(&mut fwb.tokenizer_metadata);
        Self::from_kv(&kv)
    }

    fn from_kv(kv: &[(String, GgufMetadataValue)]) -> std::io::Result<Self> {
        let tokens = val_strings(get_kv(kv, "tokenizer.ggml.tokens"));
        let merges = val_strings(get_kv(kv, "tokenizer.ggml.merges"));
        let token_type = val_u32s(get_kv(kv, "tokenizer.ggml.token_type"));
        let chat_template = match get_kv(kv, "tokenizer.chat_template") {
            Some(GgufMetadataValue::String(s)) => Some(s.clone()),
            _ => None,
        };

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let mut bpe_ranks = HashMap::new();
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }

        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        if !token_type.is_empty() && token_type.len() == tokens.len() {
            for (idx, (tok, &tt)) in tokens.iter().zip(token_type.iter()).enumerate() {
                if tt == 3 && !tok.is_empty() {
                    special_tokens.insert(tok.clone(), idx as u32);
                }
            }
        }
        for tok in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<role>",
            "<|role_end|>",
            "<|endoftext|>",
            "<|im_sep|>",
        ] {
            if let Some(&id) = token_to_id.get(tok) {
                special_tokens.insert(tok.to_string(), id);
            }
        }

        let special_re = if special_tokens.is_empty() {
            None
        } else {
            let mut keys: Vec<&String> = special_tokens.keys().collect();
            keys.sort_by_key(|k| std::cmp::Reverse(k.len()));
            let pat = keys
                .iter()
                .map(|k| regex::escape(k))
                .collect::<Vec<_>>()
                .join("|");
            regex::Regex::new(&format!("({pat})")).ok()
        };

        // GPT-2 pretokenizer (port of python tokenizer.py gpt2_pat).
        // `\s+(?!\S)` lookahead is dropped: rust `regex` has no lookahead and
        // both alternatives yield the same whitespace-run token anyway.
        let pretoken_re = regex::Regex::new(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿА-Яа-яЁё]+| ?[0-9]| ?[^\sA-Za-z0-9А-Яа-яЁё]+|\s+",
        )
        .ok();

        Ok(Self {
            id_to_token: tokens,
            token_to_id,
            bos_token_id: val_i64(get_kv(kv, "tokenizer.ggml.bos_token_id"), 1),
            eos_token_id: val_i64(get_kv(kv, "tokenizer.ggml.eos_token_id"), 2),
            pad_token_id: val_i64(
                get_kv(kv, "tokenizer.ggml.padding_token_id"),
                val_i64(get_kv(kv, "tokenizer.ggml.eos_token_id"), 2),
            ),
            unk_token_id: val_i64(get_kv(kv, "tokenizer.ggml.unknown_token_id"), 0),
            chat_template,
            bpe_ranks,
            special_tokens,
            special_re,
            pretoken_re,
            use_bpe: !merges.is_empty(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn debug_bpe(&self, s: &str) -> Vec<String> { self.bpe(s) }
    pub fn debug_rank(&self, a: &str, b: &str) -> Option<u32> { self.bpe_ranks.get(&(a.to_string(), b.to_string())).copied() }

    pub fn debug_stats(&self) -> (usize, usize, bool) {
        (self.bpe_ranks.len(), self.special_tokens.len(), self.use_bpe)
    }

    // -- BPE core (port of FireWebTokenizer._bpe) --------------------------------

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        let mut word = chars;
        while word.len() > 1 {
            let mut best: Option<(usize, u32)> = None; // (pair_idx, rank)
            for i in 0..word.len() - 1 {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&key) {
                    if best.map_or(true, |(_, r)| rank < r) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((bi, _)) = best else { break };
            let first = word[bi].clone();
            let second = word[bi + 1].clone();
            let mut new_word: Vec<String> = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i < word.len() - 1 && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
        }
        word
    }

    // -- encode -------------------------------------------------------------------

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        if self.use_bpe {
            self.encode_bpe(text)
        } else {
            self.encode_greedy(text, add_special_tokens)
        }
    }

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        // Split keeping the special-token separators (regex::split drops them).
        let mut pieces: Vec<String> = Vec::new();
        if let Some(re) = &self.special_re {
            let mut last = 0usize;
            for m in re.find_iter(text) {
                if m.start() > last {
                    pieces.push(text[last..m.start()].to_string());
                }
                pieces.push(m.as_str().to_string());
                last = m.end();
            }
            if last < text.len() {
                pieces.push(text[last..].to_string());
            }
        } else {
            pieces.push(text.to_string());
        }

        let b2u = b2u_table();
        for chunk in pieces {
            if chunk.is_empty() {
                continue;
            }
            if let Some(&sid) = self.special_tokens.get(&chunk) {
                ids.push(sid);
                continue;
            }
            if let Some(re) = &self.pretoken_re {
                for m in re.find_iter(&chunk) {
                    let word = m.as_str();
                    // map UTF-8 bytes -> GPT-2 unicode chars
                    let mapped: String = word
                        .bytes()
                        .map(|b| b2u[b as usize])
                        .collect();
                    for bpe_tok in self.bpe(&mapped) {
                        if let Some(&id) = self.token_to_id.get(&bpe_tok) {
                            ids.push(id);
                        } else {
                            for ch in bpe_tok.chars() {
                                ids.push(
                                    self.token_to_id
                                        .get(&ch.to_string())
                                        .copied()
                                        .unwrap_or(self.unk_token_id as u32),
                                );
                            }
                        }
                    }
                }
            } else {
                let mapped: String = chunk.bytes().map(|b| b2u[b as usize]).collect();
                for bpe_tok in self.bpe(&mapped) {
                    if let Some(&id) = self.token_to_id.get(&bpe_tok) {
                        ids.push(id);
                    }
                }
            }
        }
        ids
    }

    fn encode_greedy(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        if add_special_tokens && self.bos_token_id >= 0 {
            ids.push(self.bos_token_id as u32);
        }
        // greedy longest-match over chars (mirrors python char-indexed loop)
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let max_tok_len = 16usize;
        let mut i = 0usize;
        while i < n {
            let mut matched: Option<u32> = None;
            let mut consumed = 0usize;
            let end_max = (i + max_tok_len).min(n);
            for end in (i + 1..=end_max).rev() {
                let sub: String = chars[i..end].iter().collect();
                if let Some(&id) = self.token_to_id.get(&sub) {
                    matched = Some(id);
                    consumed = end - i;
                    break;
                }
                let sp_sub = format!("▁{sub}");
                if let Some(&id) = self.token_to_id.get(&sp_sub) {
                    matched = Some(id);
                    consumed = end - i;
                    break;
                }
            }
            if let Some(id) = matched {
                ids.push(id);
                i += consumed;
            } else {
                // fallback: UTF-8 byte tokens
                let ch = chars[i];
                let mut buf = [0u8; 4];
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    let byte_tok = format!("<0x{b:02X}>");
                    ids.push(
                        self.token_to_id
                            .get(&byte_tok)
                            .copied()
                            .unwrap_or(self.unk_token_id as u32),
                    );
                }
                i += 1;
            }
        }
        ids
    }

    // -- decode ---------------------------------------------------------------------

    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> String {
        let specials: Vec<i64> = vec![self.bos_token_id, self.eos_token_id, self.pad_token_id, self.unk_token_id];
        let u2b = if self.use_bpe { Some(u2b_map()) } else { None };
        let mut out_parts: Vec<String> = Vec::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        macro_rules! flush {
            () => {
                if !byte_buf.is_empty() {
                    out_parts.push(String::from_utf8_lossy(&byte_buf).into_owned());
                    byte_buf.clear();
                }
            };
        }

        for &tid_u in token_ids {
            let tid = tid_u as i64;
            if skip_special_tokens
                && (specials.contains(&tid)
                    || self
                        .id_to_token
                        .get(tid_u as usize)
                        .map(|t| self.special_tokens.contains_key(t))
                        .unwrap_or(false))
            {
                continue;
            }
            let Some(tok) = self.id_to_token.get(tid_u as usize) else {
                continue;
            };
            // byte fallback token <0xNN>
            if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_buf.push(b);
                    continue;
                }
            }
            if self.use_bpe {
                if let Some(map) = &u2b {
                    for ch in tok.chars() {
                        if let Some(&b) = map.get(&ch) {
                            byte_buf.push(b);
                        } else {
                            flush!();
                            out_parts.push(ch.to_string());
                        }
                    }
                    continue;
                }
            } else {
                flush!();
                out_parts.push(tok.replace('▁', " ").replace('Ġ', " "));
                continue;
            }
        }
        flush!();
        out_parts.concat()
    }

    // -- chat template (port of apply_chat_template) ---------------------------------

    pub fn apply_chat_template(
        &self,
        conversation: &[ChatMsg],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> String {
        let is_llama_style = self
            .chat_template
            .as_deref()
            .map(|t| t.contains("<role>HUMAN</role>"))
            .unwrap_or(false);

        if is_llama_style {
            let mut parts = String::new();
            for msg in conversation {
                let role = msg.role.to_lowercase();
                let content = &msg.content;
                match role.as_str() {
                    "system" => {
                        parts.push_str(&format!("<role>SYSTEM</role>{content}<|role_end|>"))
                    }
                    "assistant" => parts.push_str(&format!(
                        "<role>ASSISTANT</role>\n<think></think>{content}<|role_end|>"
                    )),
                    _ => parts.push_str(&format!("<role>HUMAN</role>{content}<|role_end|>")),
                }
            }
            if add_generation_prompt {
                if enable_thinking {
                    parts.push_str("<role>ASSISTANT</role>\n<think>");
                } else {
                    parts.push_str("<role>ASSISTANT</role>\n<think></think>");
                }
            }
            parts
        } else {
            // Clean ChatML default (Qwen3 / Ling / modern GGUF)
            let mut parts = String::new();
            for msg in conversation {
                parts.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    msg.role, msg.content
                ));
            }
            if add_generation_prompt {
                if enable_thinking {
                    parts.push_str("<|im_start|>assistant\n");
                } else {
                    parts.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                }
            }
            parts
        }
    }

    pub fn chat_template_ids(
        &self,
        conversation: &[ChatMsg],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Vec<u32> {
        let rendered = self.apply_chat_template(conversation, add_generation_prompt, enable_thinking);
        self.encode(&rendered, false)
    }
}

/// Shared tokenizer handle (cheap to clone — Arc inside callers).
pub type SharedTokenizer = Arc<FwbTokenizer>;
