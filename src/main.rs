mod attest;
mod config;
mod engine;
mod guard;
mod llamacpp_status;
mod models;
mod privilege;
mod proxy;
mod sealed;
mod tls;
mod usage;

#[cfg(test)]
mod e2e_tests;

use anyhow::{Context, Result};
use config::Config;
use engine::{spawn_child_reaper, spawn_supervisor, EngineHandle};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use proxy::ProxyService;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tls::RotatingTls;
use tokio::sync::{Mutex, Semaphore};
use tokio_rustls::TlsAcceptor;
use tracing::{error, info, warn};

type BoxResponse = Response<proxy::Body>;

const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    tls::init_crypto_provider()?;

    let config = Config::from_env()?;
    // TPM device and IMA log are root-only: open them before privileges are dropped.
    attest::open_handles(&config);
    privilege::prepare_models_volume(&config.models_dir)?;
    privilege::harden_self()?;
    let guard_mode = guard::GuardMode::from_env()?;
    guard::preflight(guard_mode)?;
    info!(
        https_port = config.https_port,
        tls_rotate_secs = config.tls_rotate_secs,
        models_dir = %config.models_dir,
        engine = config::ENGINE,
        inference_auth = !config.inference_token.is_empty(),
        plaintext_inference = config.allow_plaintext_inference,
        e2ee_rotate_secs = config.e2ee_rotate_secs,
        attestation = ?config.attestation,
        hf_token_configured = config.hf_token.is_some(),
        "starting mtrxai-icell"
    );

    if config.dev {
        warn!("INFERENCE_DEV=1: development mode, do not use in production");
    }
    if config.cell_admin_token.is_empty() {
        warn!("CELL_ADMIN_TOKEN is empty (INFERENCE_DEV): admin model routes are open");
    }
    if config.inference_token.is_empty() {
        warn!(
            "CELL_INFERENCE_TOKEN is empty: inference routes accept any caller that can reach \
             the cell; keep it on an internal network or set a token"
        );
    }
    if config.hf_token.is_none() {
        warn!("HF_TOKEN is not set: gated Hugging Face models will fail with 403");
    }

    spawn_child_reaper();

    let mut engine = EngineHandle::new(config.clone());
    engine.start().await?;

    let engine = Arc::new(Mutex::new(engine));
    spawn_supervisor(Arc::clone(&engine));

    let tls = Arc::new(RotatingTls::new(
        &config.tls_cert_cn,
        config.tls_rotate_secs,
    )?);

    let sealed = sealed::SealedKeys::new(&config).await?;
    guard::spawn(
        guard_mode,
        std::sync::Arc::clone(&sealed),
        config.llama_server_bin.clone(),
    );
    let proxy = Arc::new(ProxyService::new(
        config.clone(),
        Arc::clone(&engine),
        sealed,
    )?);
    let connections = Arc::new(Semaphore::new(config.max_connections));
    let addr: SocketAddr = format!("{}:{}", config.https_bind, config.https_port)
        .parse()
        .context("parse HTTPS listen address")?;

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind HTTPS on {addr}"))?;
    info!(%addr, "listening for TLS connections");

    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            accept = listener.accept() => {
                let (stream, peer) = match accept {
                    Ok(conn) => conn,
                    Err(err) => {
                        // EMFILE and friends are transient; never take the cell down for them.
                        warn!(error = %err, "accept failed");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                let Ok(permit) = Arc::clone(&connections).try_acquire_owned() else {
                    warn!(%peer, "connection limit reached; dropping connection");
                    continue;
                };
                let acceptor = TlsAcceptor::from(tls.server_config());
                let proxy = Arc::clone(&proxy);
                tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(err) = serve_connection(acceptor, stream, proxy).await {
                        tracing::warn!(%peer, error = %err, "connection closed");
                    }
                });
            }
            _ = &mut shutdown => {
                info!("shutdown signal received");
                break;
            }
        }
    }

    engine.lock().await.stop();
    Ok(())
}

async fn serve_connection(
    acceptor: TlsAcceptor,
    stream: tokio::net::TcpStream,
    proxy: Arc<ProxyService>,
) -> Result<()> {
    let tls_stream = tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream))
        .await
        .context("TLS handshake timed out")?
        .context("TLS handshake")?;
    let io = TokioIo::new(tls_stream);

    let service = service_fn(move |req: Request<Incoming>| {
        let proxy = Arc::clone(&proxy);
        async move { handle_request(proxy, req).await }
    });

    let mut builder =
        hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(HEADER_READ_TIMEOUT)
        .max_buf_size(64 * 1024);
    if let Err(err) = builder.http1_only().serve_connection(io, service).await {
        // Clients keep a connection open for their next request; closing an unused one is
        // routine and says nothing about the engine.
        if err
            .downcast_ref::<hyper::Error>()
            .is_some_and(hyper::Error::is_timeout)
        {
            tracing::debug!("idle connection closed");
            return Ok(());
        }
        anyhow::bail!("serve HTTP connection: {err}");
    }

    Ok(())
}

async fn handle_request(
    proxy: Arc<ProxyService>,
    req: Request<Incoming>,
) -> Result<BoxResponse, hyper::Error> {
    match proxy.handle(req).await {
        Ok(resp) => Ok(resp),
        Err(err) => {
            // Never echo internal errors (paths, engine output) to the caller.
            error!(error = %format!("{err:#}"), "request failed");
            Ok(proxy::json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal server error",
            ))
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("register ctrl-c handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("register SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
