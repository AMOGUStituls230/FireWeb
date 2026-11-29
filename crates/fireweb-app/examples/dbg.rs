use fireweb_master::fwb::FwbFile;
use fireweb_master::gguf::GgufMetadataValue;
fn main() {
    let f = std::fs::File::open("models/Qwen3-4B-Q4_K_M.fwb").unwrap();
    let mut r = std::io::BufReader::new(f);
    let fwb = FwbFile::open(&mut r).unwrap();
    for (k,v) in &fwb.tokenizer_metadata {
        if k.contains("merge") || k.contains("token_type") || k.contains("model") {
            match v {
                GgufMetadataValue::Array(a) => println!("{k}: array len {} first {:?}", a.len(), a.get(0)),
                _ => println!("{k}: {:?}", v),
            }
        }
    }
}
