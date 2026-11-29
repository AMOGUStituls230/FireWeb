use fireweb_app::tokenizer::FwbTokenizer;
fn main() {
    let t = FwbTokenizer::from_fwb(std::path::Path::new("models/Qwen3-4B-Q4_K_M.compact.fwb")).unwrap();
    let text = "<|im_start|>user\nWhat is 15% of 240? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let ids = t.encode(text, false);
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
}
