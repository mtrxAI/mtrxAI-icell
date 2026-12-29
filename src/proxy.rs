use crate::config::{Config, ENGINE, INFERENCE_API};
use crate::engine::{EngineHandle, LlamaMode};
use crate::llamacpp_status::{build_v1_models_payload, fetch_router_model_states};
use crate::models::{authorized, ModelsService};
use crate::sealed::SealedKeys;
use crate::usage::{
    valid_request_id, UsageScanner, UsageStore, REQUEST_ID_HEADER, USAGE_PATH_PREFIX,
};
use anyhow::{Context, Result};
use futures_util::StreamExt;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full, Limited, StreamBody};
use hyper::body::{Bytes, Frame, Incoming};
use hyper::header::{HeaderName, HeaderValue, CONNECTION, UPGRADE};
use hyper::{header, Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use mtrxai_icell_api::{
    AttestChallenge, CellInfo, ADMIN_API_PREFIX, ATTEST_PATH, INFO_PATH, SEALED_PATH,
};
use mtrxai_sealed::{InnerRequest, ResponseHead, ResponseSealer, SealedError, SealedRequest};
use mtrxai_tpm::enroll::{ActivatedCredential, CELL_ACTIVATE_PATH, CELL_IDENTITY_PATH};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{debug, warn};

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;
pub type Body = BoxBody<Bytes, BoxError>;

const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

/// Client headers never forwarded to the engine (credentials, browser context).
const STRIPPED_REQUEST_HEADERS: [&str; 9] = [
    "authorization",
    "x-api-key",
    "cookie",
    "origin",
    "referer",
    "sec-fetch-site",
    "sec-fetch-mode",
    "sec-fetch-dest",
    "forwarded",
];

/// Engine routes reachable through icell. Everything else on llama-server (`/slots`, `/props`
/// POST, `/lora-adapters`, `/metrics`, `/models/load`, `/cors-proxy`, `/tools`, `/v1/streams/*`,
/// the web UI, ...) can leak or persist conversations or change engine state, and is refused.
const ALLOWED_POST: &[&str] = &[
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/completions",
    "/completions",
    "/completion",
    "/v1/responses",
    "/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/chat/completions/input_tokens",
    "/chat/completions/input_tokens",
    "/v1/responses/input_tokens",
    "/responses/input_tokens",
    "/v1/embeddings",
    "/embeddings",
    "/embedding",
    "/v1/rerank",
    "/v1/reranking",
    "/rerank",
    "/reranking",
    "/infill",
    "/tokenize",
    "/detokenize",
    "/apply-template",
];
const ALLOWED_GET: &[&str] = &["/health", "/v1/health", "/v1/models", "/models", "/props"];

const ENGINE_IDLE_TIMEOUT: Duration = Duration::from_secs(4);

pub fn inference_route_allowed(method: &Method, path: &str) -> bool {
    match *method {
        Method::POST => ALLOWED_POST.contains(&path),
        Method::GET => ALLOWED_GET.contains(&path),
        _ => false,
    }
}

pub struct ProxyService {
    config: Config,
    client: Client<HttpConnector, Body>,
    upstream_base: String,
    engine: Arc<Mutex<EngineHandle>>,
    models: ModelsService,
    sealed: Arc<SealedKeys>,
    engine_auth: HeaderValue,
    usage: Arc<UsageStore>,
}

impl ProxyService {
    pub fn new(
        config: Config,
        engine: Arc<Mutex<EngineHandle>>,
        sealed: Arc<SealedKeys>,
    ) -> Result<Self> {
        let upstream_base = config.upstream_base();
        let models = ModelsService::new(config.clone(), engine.clone());
        let client: Client<HttpConnector, Body> = Client::builder(TokioExecutor::new())
            // llama-server closes an idle connection after 5 s: never send a request on
            // one that it is about to close.
            .pool_idle_timeout(ENGINE_IDLE_TIMEOUT)
            .build_http();
        let mut engine_auth = HeaderValue::from_str(&format!("Bearer {}", config.engine_api_key))
            .context("engine key header")?;
        engine_auth.set_sensitive(true);

        Ok(Self {
            config,
            client,
            upstream_base,
            engine,
            models,
            sealed,
            engine_auth,
            usage: Arc::new(UsageStore::default()),
        })
    }

    pub async fn handle(&self, req: Request<Incoming>) -> Result<Response<Body>> {
        let method = req.method().clone();
        let path = req.uri().path().to_string();

        if req.headers().contains_key(UPGRADE) {
            return Ok(json_error(
                StatusCode::BAD_REQUEST,
                "protocol upgrades are not supported",
            ));
        }

        if path == INFO_PATH && method == Method::GET {
            return self.mtrxai_info();
        }

        if path.starts_with("/mtrxai/v1/models") {
            let resp = self.models.handle(&method, &path, req).await?;
            let (parts, body) = resp.into_parts();
            return Ok(Response::from_parts(parts, full_body(body)));
        }

        if path == SEALED_PATH {
            if method != Method::POST {
                return Ok(json_error(StatusCode::METHOD_NOT_ALLOWED, "use POST"));
            }
            if !self.inference_authorized(&req) {
                return Ok(unauthorized());
            }
            return self.handle_sealed(req).await;
        }

        if path == ATTEST_PATH {
            if method != Method::POST {
                return Ok(json_error(StatusCode::METHOD_NOT_ALLOWED, "use POST"));
            }
            if !self.inference_authorized(&req) {
                return Ok(unauthorized());
            }
            return self.handle_attest(req).await;
        }

        if path == CELL_IDENTITY_PATH || path == CELL_ACTIVATE_PATH {
            if method != Method::POST {
                return Ok(json_error(StatusCode::METHOD_NOT_ALLOWED, "use POST"));
            }
            if !self.inference_authorized(&req) {
                return Ok(unauthorized());
            }
            return self.handle_tpm(path == CELL_ACTIVATE_PATH, req).await;
        }

        if let Some(id) = path.strip_prefix(USAGE_PATH_PREFIX) {
            if method != Method::GET {
                return Ok(json_error(StatusCode::METHOD_NOT_ALLOWED, "use GET"));
            }
            if !self.inference_authorized(&req) {
                return Ok(unauthorized());
            }
            return Ok(match self.usage.take(id) {
                Some(usage) => json_ok(serde_json::to_vec(&usage)?),
                None => json_error(StatusCode::NOT_FOUND, "no usage recorded"),
            });
        }

        if path.starts_with(ADMIN_API_PREFIX) {
            return Ok(json_error(StatusCode::NOT_FOUND, "not found"));
        }

        if !inference_route_allowed(&method, &path) {
            return Ok(json_error(
                StatusCode::NOT_FOUND,
                "route not available on a sealed inference cell",
            ));
        }

        let is_health = matches!(path.as_str(), "/health" | "/v1/health");
        if !is_health {
            if !self.config.allow_plaintext_inference {
                return Ok(json_error(
                    StatusCode::FORBIDDEN,
                    "plaintext inference is disabled on this cell; use sealed requests",
                ));
            }
            if !self.inference_authorized(&req) {
                return Ok(unauthorized());
            }
        }

        if path == "/v1/models" && method == Method::GET {
            return self.v1_models().await;
        }

        if exceeds_content_length(&req, self.config.max_body_bytes) {
            return Ok(json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large",
            ));
        }
        let (parts, body) = req.into_parts();
        let body = Limited::new(body, self.config.max_body_bytes)
            .map_err(BoxError::from)
            .boxed();
        self.proxy_http(Request::from_parts(parts, body)).await
    }

    fn inference_authorized(&self, req: &Request<Incoming>) -> bool {
        self.config.inference_token.is_empty() || authorized(req, &self.config.inference_token)
    }

    fn mtrxai_info(&self) -> Result<Response<Body>> {
        let (e2ee, attestation) = self.sealed.info();
        let info = CellInfo {
            engine: ENGINE.to_string(),
            inference_api: Some(INFERENCE_API.to_string()),
            admin_api: Some(ADMIN_API_PREFIX.trim_start_matches('/').to_string()),
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            e2ee: Some(e2ee),
            attestation,
            inference_auth: !self.config.inference_token.is_empty(),
        };
        Ok(json_ok(serde_json::to_vec(&info)?))
    }

    async fn v1_models(&self) -> Result<Response<Body>> {
        // The lock is held while the engine starts: list the models without waiting for it, or
        // clients would think that the cell is gone.
        let mode = tokio::time::timeout(Duration::from_secs(1), self.engine.lock())
            .await
            .map(|engine| engine.mode());
        let single_model_path = match mode {
            Ok(LlamaMode::Model { path }) => Some(path),
            Ok(LlamaMode::Router) | Err(_) => None,
        };

        let router_states = fetch_router_model_states(&self.config).await;
        let payload = build_v1_models_payload(
            &self.config.models_dir,
            single_model_path.as_deref(),
            &router_states,
        );
        Ok(json_ok(serde_json::to_vec(&payload)?))
    }

    fn upstream_uri(&self, path_and_query: &str) -> Result<Uri> {
        format!("{}{}", self.upstream_base, path_and_query)
            .parse()
            .context("build upstream uri")
    }

    fn prepare_upstream_headers(&self, headers: &mut hyper::HeaderMap) {
        strip_hop_by_hop(headers);
        for name in STRIPPED_REQUEST_HEADERS {
            headers.remove(name);
        }
        headers.remove(header::HOST);
        headers.insert(header::AUTHORIZATION, self.engine_auth.clone());
    }

    async fn proxy_http(&self, mut req: Request<Body>) -> Result<Response<Body>> {
        let path_and_query = req
            .uri()
            .path_and_query()
            .map(|pq| pq.as_str().to_string())
            .unwrap_or_else(|| "/".to_string());
        *req.uri_mut() = self.upstream_uri(&path_and_query)?;
        self.prepare_upstream_headers(req.headers_mut());

        let upstream_resp = match self.client.request(req).await {
            Ok(resp) => resp,
            Err(err) => {
                let (status, message) = engine_failure(&err);
                return Ok(json_error(status, message));
            }
        };
        log_engine_error(upstream_resp.status());

        let (mut parts, body) = upstream_resp.into_parts();
        strip_hop_by_hop(&mut parts.headers);
        Ok(Response::from_parts(
            parts,
            body.map_err(BoxError::from).boxed(),
        ))
    }

    /// Proof for the lobby that this host's TPM is genuine (`mtrxai_tpm::enroll`).
    async fn handle_tpm(&self, activate: bool, req: Request<Incoming>) -> Result<Response<Body>> {
        const MAX_CREDENTIAL_BYTES: usize = 8192;
        let body = match Limited::new(req.into_body(), MAX_CREDENTIAL_BYTES)
            .collect()
            .await
        {
            Ok(collected) => collected.to_bytes(),
            Err(_) => {
                return Ok(json_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "credential too large",
                ))
            }
        };
        let answer = if activate {
            let Ok(credential) = serde_json::from_slice::<mtrxai_tpm::ek::Credential>(&body) else {
                return Ok(json_error(StatusCode::BAD_REQUEST, "malformed credential"));
            };
            self.sealed
                .with_tpm(&self.config, move |device| {
                    let secret = crate::attest::tpm_activate(device, &credential)?;
                    Ok(serde_json::to_vec(&ActivatedCredential { secret })?)
                })
                .await
        } else {
            self.sealed
                .with_tpm(&self.config, |device| {
                    Ok(serde_json::to_vec(&crate::attest::tpm_identity(device)?)?)
                })
                .await
        };
        match answer {
            Ok(Some(json)) => Ok(json_ok(json)),
            Ok(None) => Ok(json_error(
                StatusCode::NOT_FOUND,
                "this cell uses no TPM (CELL_ATTESTATION)",
            )),
            Err(err) => {
                warn!(error = %format!("{err:#}"), "TPM request failed");
                Ok(json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "the TPM did not answer",
                ))
            }
        }
    }

    /// Sealed request: decrypt inside the cell, run it against the engine, and stream back
    /// frames only the consumer can open. The hosting peer sees ciphertext, sizes and timing.
    /// Fresh evidence for a consumer nonce. The consumer, not the cell, decides whether the
    /// evidence is acceptable: a tampered cell could lie here, but not with a valid quote.
    async fn handle_attest(&self, req: Request<Incoming>) -> Result<Response<Body>> {
        const MAX_CHALLENGE_BYTES: usize = 4096;
        let body = match Limited::new(req.into_body(), MAX_CHALLENGE_BYTES)
            .collect()
            .await
        {
            Ok(collected) => collected.to_bytes(),
            Err(_) => {
                return Ok(json_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "challenge too large",
                ))
            }
        };
        let Some((nonce, key_id)) = parse_challenge(&body) else {
            return Ok(json_error(
                StatusCode::BAD_REQUEST,
                "challenge needs a 32-byte hex nonce",
            ));
        };
        match self
            .sealed
            .challenge(&self.config, nonce, key_id.as_deref())
            .await
        {
            Ok(Some(resp)) => Ok(json_ok(serde_json::to_vec(&resp)?)),
            Ok(None) if key_id.is_some() => Ok(json_error(StatusCode::CONFLICT, "unknown_key")),
            Ok(None) => Ok(json_error(
                StatusCode::NOT_FOUND,
                "this cell has no hardware evidence (CELL_ATTESTATION=none)",
            )),
            Err(err) => {
                warn!(error = %err, "attestation challenge failed");
                Ok(json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "attestation unavailable",
                ))
            }
        }
    }

    async fn handle_sealed(&self, req: Request<Incoming>) -> Result<Response<Body>> {
        if exceeds_content_length(&req, self.config.max_body_bytes) {
            return Ok(json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large",
            ));
        }
        let usage_id = req
            .headers()
            .get(REQUEST_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .filter(|id| valid_request_id(id))
            .map(str::to_string);
        let body = match Limited::new(req.into_body(), self.config.max_body_bytes)
            .collect()
            .await
        {
            Ok(collected) => collected.to_bytes(),
            Err(_) => {
                return Ok(json_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body too large",
                ))
            }
        };
        let Ok(envelope) = serde_json::from_slice::<SealedRequest>(&body) else {
            return Ok(json_error(
                StatusCode::BAD_REQUEST,
                "malformed sealed envelope",
            ));
        };
        let Some(key) = self.sealed.key_for(&envelope) else {
            // Consumer holds a rotated-out key: it should refetch /mtrxai/v1/info.
            return Ok(json_error(StatusCode::CONFLICT, "unknown_key"));
        };
        let (inner, mut sealer) = match key.open_request(&envelope) {
            Ok(opened) => opened,
            Err(SealedError::Version(_)) => {
                return Ok(json_error(StatusCode::BAD_REQUEST, "unsupported version"))
            }
            Err(err) => {
                debug!(error = %err, "sealed envelope rejected");
                return Ok(json_error(
                    StatusCode::BAD_REQUEST,
                    "sealed envelope rejected",
                ));
            }
        };
        if !self.sealed.check_and_record(&envelope.epk) {
            return Ok(json_error(StatusCode::CONFLICT, "replayed envelope"));
        }

        // From here on every outcome, including errors, goes back sealed.
        let upstream = match self.build_sealed_upstream(&inner) {
            Ok(req) => self.client.request(req).await.map_err(|err| {
                let (status, message) = engine_failure(&err);
                InnerRejected(status, message).into()
            }),
            Err(err) => Err(err),
        };

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Frame<Bytes>, BoxError>>(16);
        match upstream {
            Ok(resp) => {
                let (parts, body) = resp.into_parts();
                log_engine_error(parts.status);
                let head = ResponseHead {
                    status: parts.status.as_u16(),
                    content_type: parts
                        .headers
                        .get(header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string),
                };
                let usage = usage_id.map(|id| (id, Arc::clone(&self.usage)));
                tokio::spawn(pump_sealed(sealer, head, body, tx, usage));
            }
            Err(err) => {
                let (status, message) = match err.downcast_ref::<InnerRejected>() {
                    Some(rejected) => (rejected.0, rejected.1),
                    None => {
                        warn!(error = %err, "sealed request to engine failed");
                        (StatusCode::BAD_GATEWAY, "inference engine unavailable")
                    }
                };
                let frames = (|| -> Result<Vec<u8>, SealedError> {
                    let mut out = sealer.head(&ResponseHead {
                        status: status.as_u16(),
                        content_type: Some("application/json".into()),
                    })?;
                    out.extend(
                        sealer.data(
                            serde_json::json!({ "error": message })
                                .to_string()
                                .as_bytes(),
                        )?,
                    );
                    out.extend(sealer.finish()?);
                    Ok(out)
                })()
                .map_err(|e| anyhow::anyhow!("seal error response: {e}"))?;
                let _ = tx.send(Ok(Frame::data(Bytes::from(frames)))).await;
            }
        }

        let stream = tokio_stream_from(rx);
        let mut resp = Response::new(BodyExt::boxed(StreamBody::new(stream)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(mtrxai_sealed::RESPONSE_CONTENT_TYPE),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        Ok(resp)
    }

    fn build_sealed_upstream(&self, inner: &InnerRequest) -> Result<Request<Body>> {
        let method: Method = inner
            .method
            .parse()
            .map_err(|_| InnerRejected(StatusCode::BAD_REQUEST, "invalid method"))?;
        if inner.path.contains('?') || inner.path.contains('#') {
            return Err(
                InnerRejected(StatusCode::BAD_REQUEST, "query strings are not allowed").into(),
            );
        }
        if !inference_route_allowed(&method, &inner.path) {
            return Err(InnerRejected(
                StatusCode::NOT_FOUND,
                "route not available on a sealed inference cell",
            )
            .into());
        }
        let body = inner
            .body_bytes()
            .map_err(|_| InnerRejected(StatusCode::BAD_REQUEST, "invalid body encoding"))?;
        let mut builder = Request::builder()
            .method(method)
            .uri(self.upstream_uri(&inner.path)?)
            .header(header::AUTHORIZATION, self.engine_auth.clone());
        if let Some(ct) = inner.content_type.as_deref() {
            let value = HeaderValue::from_str(ct)
                .map_err(|_| InnerRejected(StatusCode::BAD_REQUEST, "invalid content type"))?;
            builder = builder.header(header::CONTENT_TYPE, value);
        }
        Ok(builder.body(full_body(Full::new(Bytes::from(body))))?)
    }
}

/// What to tell the caller when the engine gave no answer. Both are worth another try: the
/// supervisor restarts a dead engine (`engine::spawn_supervisor`).
fn engine_failure(err: &hyper_util::client::legacy::Error) -> (StatusCode, &'static str) {
    let cause = std::error::Error::source(err).map(|e| e.to_string());
    warn!(error = %err, cause = cause.as_deref().unwrap_or(""), "no answer from the engine");
    if err.is_connect() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "the inference engine is restarting; try again in a few seconds",
        )
    } else {
        (
            StatusCode::BAD_GATEWAY,
            "the inference engine stopped while answering, it may be out of memory; try again",
        )
    }
}

/// Status only: the engine's message can quote the conversation.
fn log_engine_error(status: StatusCode) {
    if status.is_server_error() {
        warn!(%status, "the engine answered with an error");
    }
}

#[derive(Debug)]
struct InnerRejected(StatusCode, &'static str);

impl std::fmt::Display for InnerRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.0, self.1)
    }
}

impl std::error::Error for InnerRejected {}

/// Read the engine response and forward it as sealed frames.
async fn pump_sealed(
    mut sealer: ResponseSealer,
    head: ResponseHead,
    body: Incoming,
    tx: tokio::sync::mpsc::Sender<Result<Frame<Bytes>, BoxError>>,
    usage: Option<(String, Arc<UsageStore>)>,
) {
    let mut scanner = usage.as_ref().map(|_| UsageScanner::default());
    let send = |bytes: Vec<u8>| {
        let tx = tx.clone();
        async move { tx.send(Ok(Frame::data(Bytes::from(bytes)))).await.is_ok() }
    };
    let head = match sealer.head(&head) {
        Ok(frame) => frame,
        Err(err) => {
            warn!(error = %err, "seal response head");
            return;
        }
    };
    if !send(head).await {
        return;
    }
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) if bytes.is_empty() => {}
            Ok(bytes) => {
                if let Some(scanner) = scanner.as_mut() {
                    scanner.push(&bytes);
                }
                match sealer.data(&bytes) {
                    Ok(frames) => {
                        if !send(frames).await {
                            return; // consumer went away
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "seal response chunk");
                        return;
                    }
                }
            }
            Err(err) => {
                // Leave the stream without a final frame: the consumer reports truncation.
                warn!(error = %err, "engine response stream failed");
                let _ = tx.send(Err(Box::new(err))).await;
                return;
            }
        }
    }
    if let (Some((id, store)), Some(scanner)) = (usage, scanner) {
        if let Some(found) = scanner.finish() {
            store.put(&id, found);
        }
    }
    if let Ok(frame) = sealer.finish() {
        let _ = send(frame).await;
    }
}

fn tokio_stream_from(
    mut rx: tokio::sync::mpsc::Receiver<Result<Frame<Bytes>, BoxError>>,
) -> impl futures_util::Stream<Item = Result<Frame<Bytes>, BoxError>> + Send + Sync + 'static {
    futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

fn parse_challenge(body: &[u8]) -> Option<([u8; 32], Option<String>)> {
    let challenge: AttestChallenge = serde_json::from_slice(body).ok()?;
    let hex = challenge.nonce.trim();
    if hex.len() != 64 {
        return None;
    }
    let mut nonce = [0u8; 32];
    for (i, byte) in nonce.iter_mut().enumerate() {
        *byte = u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some((nonce, challenge.key_id))
}

fn exceeds_content_length<B>(req: &Request<B>, max: usize) -> bool {
    req.headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .is_some_and(|len| len > max as u64)
}

pub fn full_body(body: Full<Bytes>) -> Body {
    body.map_err(|never| match never {}).boxed()
}

fn json_ok(bytes: Vec<u8>) -> Response<Body> {
    let mut resp = Response::new(full_body(Full::new(Bytes::from(bytes))));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

pub fn json_error(status: StatusCode, message: &str) -> Response<Body> {
    let mut resp = json_ok(
        serde_json::json!({ "error": message })
            .to_string()
            .into_bytes(),
    );
    *resp.status_mut() = status;
    resp
}

fn unauthorized() -> Response<Body> {
    let mut resp = json_error(StatusCode::UNAUTHORIZED, "unauthorized");
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

fn strip_hop_by_hop(headers: &mut hyper::HeaderMap) {
    let connection_tokens: Vec<String> = headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|token| token.trim().to_ascii_lowercase())
        .collect();

    for name in HOP_BY_HOP {
        headers.remove(name);
    }
    for token in connection_tokens {
        if let Ok(name) = HeaderName::from_bytes(token.as_bytes()) {
            headers.remove(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn challenge_nonce_must_be_32_hex_bytes() {
        let ok = format!(r#"{{"nonce":"{}","key_id":"abcd"}}"#, "0f".repeat(32));
        let (nonce, key) = parse_challenge(ok.as_bytes()).unwrap();
        assert_eq!(nonce, [0x0f; 32]);
        assert_eq!(key.as_deref(), Some("abcd"));
        assert!(parse_challenge(br#"{"nonce":"00"}"#).is_none());
        let bad = format!(r#"{{"nonce":"{}"}}"#, "zz".repeat(32));
        assert!(parse_challenge(bad.as_bytes()).is_none());
    }

    #[test]
    fn allowlist_admits_inference_routes_only() {
        assert!(inference_route_allowed(
            &Method::POST,
            "/v1/chat/completions"
        ));
        assert!(inference_route_allowed(&Method::POST, "/v1/embeddings"));
        assert!(inference_route_allowed(&Method::GET, "/health"));
        assert!(inference_route_allowed(&Method::GET, "/v1/models"));
        for (method, path) in [
            (Method::GET, "/slots"),
            (Method::POST, "/slots/0"),
            (Method::POST, "/props"),
            (Method::GET, "/metrics"),
            (Method::POST, "/models/load"),
            (Method::POST, "/models/unload"),
            (Method::POST, "/lora-adapters"),
            (Method::POST, "/cors-proxy"),
            (Method::POST, "/tools"),
            (Method::POST, "/v1/streams/lookup"),
            (Method::GET, "/"),
            (Method::DELETE, "/v1/chat/completions"),
            (Method::GET, "/v1/chat/completions"),
            (Method::POST, "/v1/chat/completions/"),
            (Method::POST, "/v1//chat/completions"),
        ] {
            assert!(
                !inference_route_allowed(&method, path),
                "{method} {path} must be refused"
            );
        }
    }

    #[test]
    fn hop_by_hop_and_connection_tokens_are_stripped() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(CONNECTION, HeaderValue::from_static("x-secret, keep-alive"));
        headers.insert("x-secret", HeaderValue::from_static("1"));
        headers.insert("te", HeaderValue::from_static("trailers"));
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        strip_hop_by_hop(&mut headers);
        assert!(headers.get("x-secret").is_none());
        assert!(headers.get("te").is_none());
        assert!(headers.get(CONNECTION).is_none());
        assert!(headers.get("content-type").is_some());
    }
}
