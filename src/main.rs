mod chunker;
mod clone;
mod cli;
mod config;
mod embedder;
mod index;
mod query;
mod repo;
mod sync;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    let args = cli::Cli::parse();
    cli::run(args)
}
