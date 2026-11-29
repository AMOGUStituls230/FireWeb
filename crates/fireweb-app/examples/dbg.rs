use fireweb_master::fwb::FwbFile;
use fireweb_master::gguf::GgufMetadataValue;
fn main() {
    let f = std::fs::File::open("models/Qwen3-4B-Q4_K_M.compact.fwb").unwrap();
    let mut r = std::io::BufReader::new(f);
    let mut fwb = FwbFile::open(&mut r).unwrap();
    for (k,v) in &mut fwb.tokenizer_metadata {
        if k == "tokenizer.ggml.merges" {
            if let GgufMetadataValue::Array(a) = v {
                for i in 0..5 { println!("merge{}: {:?}", i, a.get(i)); }
                println!("total {}", a.len());
            } else { println!("merges not array: {:?}", std::mem::discriminant(v)); }
        }
        if k == "tokenizer.ggml.tokens" {
            if let GgufMetadataValue::Array(a) = v {
                for i in 3800..3810 { println!("tok{}: {:?}", i, a.get(i)); }
            }
        }
    }
}
