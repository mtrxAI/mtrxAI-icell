//! In-process tests of the request path: client → icell proxy (plain HTTP here, TLS is
//! covered by rustls) → mock engine. The mock records what the engine actually receives.

use crate::config::{test_config, Config};
use crate::engine::EngineHandle;
use crate::proxy::ProxyService;
use crate::sealed::SealedKeys;
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::{TokioExecutor, TokioIo};
use mtrxai_icell_api::{CellInfo, INFO_PATH, SEALED_PATH};
use mtrxai_sealed::{
    decode_public_key_b64, seal_request, InnerRequest, ResponseEvent, ResponseHead,
};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

#[derive(Clone, Debug)]
struct Seen {
    method: String,
    path: String,
    authorization: Option<String>,
    body: Vec<u8>,
}

async fn serve<F, Fut>(handler: F) -> SocketAddr
where
    F: Fn(Request<Incoming>) -> Fut + Clone + Send + Sync + 'static,
    Fut: std::future::Future<Output = Response<crate::proxy::Body>> + Send,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let handler = handler.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req| {
                    let handler = handler.clone();
                    async move { Ok::<_, std::convert::Infallible>(handler(req).await) }
                });
                let _ = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new())
                    .http1_only()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });
    addr
}

/// Mock llama-server that requires the engine key and streams an SSE answer.
async fn mock_engine(seen: Arc<Mutex<Vec<Seen>>>) -> SocketAddr {
    serve(move |req: Request<Incoming>| {
        let seen = Arc::clone(&seen);
        async move {
            let method = req.method().to_string();
            let path = req.uri().path().to_string();
            let authorization = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let body = req.into_body().collect().await.unwrap().to_bytes().to_vec();
            seen.lock().unwrap().push(Seen {
                method,
                path,
                authorization: authorization.clone(),
                body,
            });
            if authorization.as_deref() != Some("Bearer engine-key") {
                return crate::proxy::json_error(hyper::StatusCode::UNAUTHORIZED, "no key");
            }
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(crate::proxy::full_body(Full::new(Bytes::from_static(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"ciao\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\ndata: [DONE]\n\n",
                ))))
                .unwrap()
        }
    })
    .await
}

async fn start_cell(config: Config) -> (SocketAddr, Arc<Mutex<Vec<Seen>>>) {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let engine_addr = mock_engine(Arc::clone(&seen)).await;
    let mut config = config;
    config.llama_port = engine_addr.port();
    let engine = Arc::new(tokio::sync::Mutex::new(EngineHandle::new(config.clone())));
    let sealed = SealedKeys::new(&config).await.unwrap();
    let proxy = Arc::new(ProxyService::new(config, engine, sealed).unwrap());
    let addr = serve(move |req| {
        let proxy = Arc::clone(&proxy);
        async move { proxy.handle(req).await.unwrap() }
    })
    .await;
    (addr, seen)
}

fn client() -> reqwest::Client {
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::builder().no_proxy().build().unwrap()
}

#[tokio::test]
async fn sealed_round_trip_engine_sees_plaintext_wire_does_not() {
    let (addr, seen) = start_cell(test_config()).await;
    let base = format!("http://{addr}");

    let info: CellInfo = client()
        .get(format!("{base}{INFO_PATH}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info.engine, "llamacpp");
    let e2ee = info.e2ee.expect("e2ee info");
    let cell_pk = decode_public_key_b64(&e2ee.public_key).unwrap();

    let prompt = br#"{"model":"m","messages":[{"role":"user","content":"segreto"}]}"#;
    let inner = InnerRequest::json("POST", "/v1/chat/completions", prompt).with_padding(64);
    let (envelope, mut opener) = seal_request(&cell_pk, &inner).unwrap();
    let wire_request = serde_json::to_vec(&envelope).unwrap();
    assert!(!String::from_utf8_lossy(&wire_request).contains("segreto"));

    let resp = client()
        .post(format!("{base}{SEALED_PATH}"))
        .header("content-type", mtrxai_sealed::REQUEST_CONTENT_TYPE)
        .header("authorization", "Bearer consumer-secret-must-not-leak")
        .header("x-mtrxai-request-id", "req-1")
        .body(wire_request.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let wire_response = resp.bytes().await.unwrap();
    assert!(!String::from_utf8_lossy(&wire_response).contains("ciao"));

    let events = opener.push(&wire_response).unwrap();
    opener.finish().unwrap();
    assert_eq!(
        events[0],
        ResponseEvent::Head(ResponseHead {
            status: 200,
            content_type: Some("text/event-stream".into())
        })
    );
    let text: Vec<u8> = events
        .iter()
        .filter_map(|e| match e {
            ResponseEvent::Data(d) => Some(d.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(String::from_utf8(text).unwrap().contains("ciao"));

    let seen = seen.lock().unwrap().clone();
    let call = seen.last().unwrap();
    assert_eq!(call.method, "POST");
    assert_eq!(call.path, "/v1/chat/completions");
    assert_eq!(call.body, prompt);
    assert_eq!(call.authorization.as_deref(), Some("Bearer engine-key"));

    // The relay can read token counts (for accounting), once, and nothing else.
    let usage: serde_json::Value = client()
        .get(format!("{base}/mtrxai/v1/sealed/usage/req-1"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        usage,
        serde_json::json!({"prompt_tokens":7,"completion_tokens":2,"total_tokens":9})
    );
    let again = client()
        .get(format!("{base}/mtrxai/v1/sealed/usage/req-1"))
        .send()
        .await
        .unwrap();
    assert_eq!(again.status(), 404);

    // Replaying the captured envelope is refused.
    let replay = client()
        .post(format!("{base}{SEALED_PATH}"))
        .body(wire_request)
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status(), 409);
}

#[tokio::test]
async fn sealed_request_for_blocked_route_is_refused_inside_the_envelope() {
    let (addr, seen) = start_cell(test_config()).await;
    let base = format!("http://{addr}");
    let info: CellInfo = client()
        .get(format!("{base}{INFO_PATH}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cell_pk = decode_public_key_b64(&info.e2ee.unwrap().public_key).unwrap();
    let (envelope, mut opener) = seal_request(
        &cell_pk,
        &InnerRequest::json("POST", "/slots/0?action=save", b"{}"),
    )
    .unwrap();
    let resp = client()
        .post(format!("{base}{SEALED_PATH}"))
        .json(&envelope)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "outer status never reveals the outcome");
    let events = opener.push(&resp.bytes().await.unwrap()).unwrap();
    opener.finish().unwrap();
    assert!(matches!(&events[0], ResponseEvent::Head(h) if h.status == 400));
    assert!(seen.lock().unwrap().is_empty(), "engine never called");
}

#[tokio::test]
async fn plaintext_routes_are_allowlisted_and_credentials_replaced() {
    let (addr, seen) = start_cell(test_config()).await;
    let base = format!("http://{addr}");

    for (method, path) in [
        (reqwest::Method::GET, "/slots"),
        (reqwest::Method::POST, "/slots/0?action=save"),
        (reqwest::Method::POST, "/props"),
        (reqwest::Method::GET, "/metrics"),
        (reqwest::Method::POST, "/models/load"),
        (reqwest::Method::GET, "/"),
        (reqwest::Method::GET, "/mtrxai/v1/whatever"),
    ] {
        let status = client()
            .request(method.clone(), format!("{base}{path}"))
            .send()
            .await
            .unwrap()
            .status();
        assert_eq!(status, 404, "{method} {path}");
    }
    assert!(seen.lock().unwrap().is_empty());

    let resp = client()
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer consumer-secret")
        .header("cookie", "a=b")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let call = seen.lock().unwrap().last().cloned().unwrap();
    assert_eq!(call.authorization.as_deref(), Some("Bearer engine-key"));
}

#[tokio::test]
async fn inference_token_and_plaintext_switch_are_enforced() {
    let mut config = test_config();
    config.inference_token = "inference-token-inference-token".into();
    let (addr, _) = start_cell(config).await;
    let base = format!("http://{addr}");

    let anon = client()
        .post(format!("{base}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(anon.status(), 401);
    let ok = client()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("inference-token-inference-token")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);
    let health = client().get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(health.status(), 200);

    let mut config = test_config();
    config.allow_plaintext_inference = false;
    let (addr, _) = start_cell(config).await;
    let blocked = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), 403);
}

#[tokio::test]
async fn oversized_bodies_are_rejected() {
    let mut config = test_config();
    config.max_body_bytes = 1024;
    let (addr, seen) = start_cell(config).await;
    let resp = client()
        .post(format!("http://{addr}{SEALED_PATH}"))
        .body(vec![b'a'; 4096])
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 413);
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dead_engine_is_a_retryable_error_not_a_500() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let free = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut config = test_config();
    config.llama_port = free.local_addr().unwrap().port();
    drop(free);
    let engine = Arc::new(tokio::sync::Mutex::new(EngineHandle::new(config.clone())));
    let sealed = SealedKeys::new(&config).await.unwrap();
    let proxy = ProxyService::new(config, engine, sealed).unwrap();
    let proxy = Arc::new(proxy);
    let addr = serve(move |req| {
        let proxy = Arc::clone(&proxy);
        async move { proxy.handle(req).await.unwrap() }
    })
    .await;
    let resp = client()
        .post(format!("http://{addr}/v1/chat/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
    assert!(resp.text().await.unwrap().contains("restarting"));
}
