use clap::Parser;
use marmelade_compiler::compiler;

fn main() {
    marmelade_compiler::trace::init();
    tracing::info!("Marmelade Compiler v420");

    let compiler = compiler::Compiler::parse();
    match compiler.compiler_main() {
        Ok(..) => (),
        Err(error) => {
            eprintln!("$$$$ {error}");
            std::process::exit(1);
        }
    }
}
