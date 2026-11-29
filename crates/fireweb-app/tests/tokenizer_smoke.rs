//! Smoke test: load a real .fwb tokenizer and verify encode/decode/chat-template.
//! Run: cargo test -p fireweb-app --test tokenizer_smoke -- --nocapture

use std::path::PathBuf;

use fireweb_app::tokenizer::{ChatMsg, FwbTokenizer};

fn find_model() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest.parent()?.parent()?;
    for name in [
        "models/Qwen3-4B-Q4_K_M.fwb",
        "models/Ling-3.0-tiny-Q4_K_M.fwb",
    ] {
        let p = repo.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[test]
fn tokenizer_smoke() {
    let Some(model) = find_model() else {
        eprintln!("no .fwb model found, skipping");
        return;
    };
    let tok = FwbTokenizer::from_fwb(&model).expect("tokenizer load");
    eprintln!("model: {} vocab={}", model.display(), tok.vocab_size());

    let conv = vec![
        ChatMsg {
            role: "user".into(),
            content: "Hello, what is 2+2?".into(),
        },
    ];
    let ids = tok.chat_template_ids(&conv, true, false);
    assert!(!ids.is_empty());
    eprintln!("chat ids ({}): {:?}", ids.len(), &ids[..ids.len().min(20)]);

    // generation prompt must end with assistant marker; special tokens must appear
    let rendered = tok.apply_chat_template(&conv, true, false);
    assert!(rendered.contains("<|im_start|>user"));
    assert!(rendered.contains("<|im_start|>assistant"));
    assert!(rendered.contains("<think>"));

    // decode a trivial sequence
    let text = tok.decode(&ids, true);
    assert!(text.contains("Hello"), "decoded: {text:?}");
    eprintln!("decoded ok");
}
