use std::error::Error;

fn main() -> Result<(), Box<dyn Error + Sync + Send>> {
    lady_lsp::run()
}
