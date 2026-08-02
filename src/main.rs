use clap::Parser;
mod train;

/// Train a byte-pair-encoding tokenizer on a text corpus
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// Path of the corpus file
    #[arg(short, long)]
    file_path: String,

    /// Path to write the trained tokenizer JSON to
    #[arg(short, long, default_value = "tokenizer.json")]
    output_path: String,

    /// Number of merges to perform
    #[arg(short, long, default_value_t = 50)]
    vocab_size: usize,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    train::train_bpe_tokenizer(&args.file_path, &args.output_path, args.vocab_size)?;
    Ok(())
}
