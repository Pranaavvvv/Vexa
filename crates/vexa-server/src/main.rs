//! `vexa-server`: runs the Vexa REST API.
//!
//! `vexa-server --data-dir ./data --listen 0.0.0.0:8080`
#![forbid(unsafe_code)]
#![allow(clippy::print_stderr)]

use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use vexa_engine::{Database, DbOptions, FsyncPolicy};
use vexa_storage::RealFs;

#[derive(Parser)]
#[command(
    name = "vexa-server",
    about = "Vexa vector database REST server",
    version
)]
struct Args {
    /// Directory holding the database files (created if missing).
    #[arg(long, env = "VEXA_DATA_DIR", default_value = "./data")]
    data_dir: PathBuf,
    /// Address to listen on.
    #[arg(long, env = "VEXA_LISTEN", default_value = "127.0.0.1:8080")]
    listen: String,
    /// When writes are fsynced: `always` (every write is durable when acknowledged), `never`
    /// (only on flush and checkpoint), or a number of milliseconds (background fsync).
    #[arg(long, env = "VEXA_FSYNC", default_value = "always")]
    fsync: String,
}

fn fsync_policy(s: &str) -> Option<FsyncPolicy> {
    match s {
        "always" => Some(FsyncPolicy::Always),
        "never" => Some(FsyncPolicy::Never),
        ms => ms
            .parse()
            .ok()
            .filter(|&m: &u64| m > 0)
            .map(|millis| FsyncPolicy::Interval { millis }),
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let Some(fsync) = fsync_policy(&args.fsync) else {
        eprintln!("--fsync must be always, never or a number of milliseconds");
        return ExitCode::from(2);
    };
    let _lock = match vexa_storage::fs::lock_dir(&args.data_dir) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot lock {}: {e}", args.data_dir.display());
            return ExitCode::FAILURE;
        }
    };
    let opts = DbOptions {
        fsync,
        ..DbOptions::default()
    };
    let (db, report) = match Database::open_with_report(Arc::new(RealFs), &args.data_dir, opts) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("cannot open {}: {e}", args.data_dir.display());
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "vexa {} opened {} (replayed {} log records)",
        vexa_engine::VERSION,
        args.data_dir.display(),
        report.wal_records
    );
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("cannot start the runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(&args.listen).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        axum::serve(listener, vexa_server::router(db.clone()))
            .with_graceful_shutdown(shutdown_signal())
            .await
    });
    if let Err(e) = result {
        eprintln!("server error: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("shutting down");
    match db.shutdown() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("shutdown: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Ctrl-C, or SIGTERM (what `docker stop` sends).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = term => {},
    }
}
