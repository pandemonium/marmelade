use std::error::Error;

fn main() -> Result<(), Box<dyn Error + Sync + Send>> {
    marmelade_lsp::run()
}
