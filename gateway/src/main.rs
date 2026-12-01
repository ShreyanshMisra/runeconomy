//! Authenticated staging ingress. Each upstream is an operator-managed capture sidecar.
use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{header, HeaderMap, Response, StatusCode},
    routing::{get, post},
    Router,
};
use futures_util::StreamExt;
use reqwest::Url;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::Semaphore;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    listen: SocketAddr,
    tenants: Vec<TenantConfig>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TenantConfig {
    name: String,
    token_env: String,
    baseline: String,
    candidate: String,
    policy_file: PathBuf,
    #[serde(default)]
    baseline_replicas: Vec<String>,
    #[serde(default)]
    candidate_replicas: Vec<String>,
    #[serde(default)]
    candidate_steps: HashMap<String, String>,
    #[serde(default)]
    routing: Routing,
}

#[derive(Default, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Routing {
    #[default]
    RoundRobin,
    Affinity,
}

struct Pool {
    peers: Vec<Url>,
    next: std::sync::atomic::AtomicUsize,
}
impl Pool {
    fn select(&self, routing: Routing, tenant: &str, key: &str) -> Url {
        let slot = if self.peers.len() == 1 {
            0
        } else if matches!(routing, Routing::Affinity) && !key.is_empty() {
            // Same operator-declared prefix or workflow stays on one replica of this arm.
            bucket(tenant, key) as usize
        } else {
            self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
        self.peers[slot % self.peers.len()].clone()
    }
}

struct Tenant {
    name: String,
    baseline: Pool,
    candidate: Pool,
    candidate_steps: HashMap<String, Pool>,
    routing: Routing,
    policy_file: PathBuf,
    routes: Mutex<Routes>,
    slots: Arc<Semaphore>,
}
struct Gateway {
    client: reqwest::Client,
    tenants: HashMap<[u8; 32], Tenant>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    tenant: String,
    candidate_basis_points: u16,
    #[serde(default)]
    expires_unix: u64,
    #[serde(default)]
    epoch: String,
}

#[derive(Default)]
struct Routes {
    epoch: String,
    pinned: HashMap<String, (bool, Instant)>,
    failures: u8,
    circuit_open: bool,
    next_cleanup: Option<Instant>,
}

impl Routes {
    fn select(&mut self, policy: Option<&Policy>, tenant: &str, workflow: &str) -> bool {
        let now = Instant::now();
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let Some(p) = policy.filter(|p| {
            p.tenant == tenant
                && (1..=10_000).contains(&p.candidate_basis_points)
                && p.expires_unix > wall
                && !p.epoch.is_empty()
        }) else {
            self.pinned.clear();
            return false;
        };
        if self.epoch != p.epoch {
            *self = Self {
                epoch: p.epoch.clone(),
                ..Self::default()
            };
        }
        if self.circuit_open || workflow.is_empty() || workflow.len() > 256 {
            return false;
        }
        if self.next_cleanup.is_none_or(|t| now >= t) {
            self.pinned
                .retain(|_, (_, seen)| now.duration_since(*seen).as_secs() < 3600);
            self.next_cleanup = Some(now + Duration::from_secs(60));
        }
        if let Some((selected, last)) = self.pinned.get_mut(workflow) {
            *last = now;
            return *selected;
        }
        if self.pinned.len() >= 8192 {
            return false;
        }
        let selected = bucket(tenant, workflow) < u32::from(p.candidate_basis_points);
        self.pinned.insert(workflow.to_owned(), (selected, now));
        selected
    }

    fn observe(&mut self, epoch: &str, failed: bool) {
        if self.epoch != epoch {
            return;
        }
        self.failures = if failed {
            self.failures.saturating_add(1)
        } else {
            0
        };
        if self.failures >= 3 {
            self.circuit_open = true;
        }
    }
}

fn bucket(tenant: &str, workflow: &str) -> u32 {
    let mut digest = Sha256::new();
    digest.update(tenant.as_bytes());
    digest.update([0]);
    digest.update(workflow.as_bytes());
    let hash = digest.finalize();
    u32::from_be_bytes(hash[..4].try_into().unwrap()) % 10_000
}

fn sidecar(value: &str) -> Result<Url, &'static str> {
    let url = Url::parse(value).map_err(|_| "invalid capture sidecar URL")?;
    if url.scheme() != "http"
        || !matches!(url.host_str(), Some("127.0.0.1" | "[::1]"))
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("expected a loopback HTTP capture sidecar origin");
    }
    Ok(url)
}

fn hop(name: &str, headers: &HeaderMap) -> bool {
    matches!(
        name,
        "connection"
            | "keep-alive"
            | "transfer-encoding"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "upgrade"
            | "proxy-connection"
    ) || headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .any(|s| s.trim().eq_ignore_ascii_case(name))
}

async fn inference(
    State(gateway): State<Arc<Gateway>>,
    request: Request,
) -> Result<Response<Body>, StatusCode> {
    let headers = request.headers();
    if headers.contains_key(header::ORIGIN) {
        return Err(StatusCode::FORBIDDEN);
    }
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    let key: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    let tenant = gateway.tenants.get(&key).ok_or(StatusCode::UNAUTHORIZED)?;
    let permit = tenant
        .slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    let workflow = headers
        .get("x-runeconomy-workflow-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    // Invalid or unavailable routing policy immediately returns the tenant to baseline.
    let policy = tokio::fs::read(&tenant.policy_file)
        .await
        .ok()
        .and_then(|data| serde_json::from_slice::<Policy>(&data).ok());
    let candidate = tenant
        .routes
        .lock()
        .unwrap()
        .select(policy.as_ref(), &tenant.name, workflow);
    let role = headers
        .get("x-runeconomy-step-role")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let pool = if candidate {
        tenant
            .candidate_steps
            .get(role)
            .unwrap_or(&tenant.candidate)
    } else {
        &tenant.baseline
    };
    let affinity = headers
        .get("x-runeconomy-prefix-id")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty() && v.len() <= 256)
        .unwrap_or(workflow);
    let mut url = pool.select(tenant.routing, &tenant.name, affinity);
    url.set_path(request.uri().path());
    url.set_query(request.uri().query());
    let mut outbound = gateway.client.post(url);
    for (name, value) in headers {
        // Ingress authenticates the caller. Credentials and cookies terminate here.
        if matches!(
            name.as_str(),
            "accept"
                | "content-type"
                | "user-agent"
                | "traceparent"
                | "openai-beta"
                | "anthropic-version"
                | "anthropic-beta"
                | "x-runeconomy-workflow-id"
                | "x-runeconomy-task-id"
                | "x-runeconomy-attempt-id"
                | "x-runeconomy-span-id"
                | "x-runeconomy-depends-on"
        ) && !hop(name.as_str(), headers)
        {
            outbound = outbound.header(name, value);
        }
    }
    let body = tokio::time::timeout(
        Duration::from_secs(30),
        to_bytes(request.into_body(), 8 * 1024 * 1024),
    )
    .await
    .map_err(|_| StatusCode::REQUEST_TIMEOUT)?
    .map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
    let response = outbound.body(body).send().await;
    if candidate {
        let failed = response
            .as_ref()
            .map_or(true, |r| r.status().is_server_error());
        tenant
            .routes
            .lock()
            .unwrap()
            .observe(&policy.as_ref().unwrap().epoch, failed);
    }
    let response = response.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let mut builder = Response::builder().status(response.status());
    for (name, value) in response.headers() {
        if !hop(name.as_str(), response.headers()) && name != header::SET_COOKIE {
            builder = builder.header(name, value);
        }
    }
    builder
        .body(Body::from_stream(response.bytes_stream().map(
            move |chunk| {
                let _hold = &permit;
                chunk
            },
        )))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: runeconomy-gateway CONFIG.json")?;
    let config: Config = serde_json::from_slice(&std::fs::read(path)?)?;
    if !config.listen.ip().is_loopback() {
        return Err("gateway must bind a loopback address".into());
    }
    let mut tenants = HashMap::new();
    let mut names = std::collections::HashSet::new();
    let mut policies = std::collections::HashSet::new();
    let mut sidecars = std::collections::HashSet::new();
    for tenant in config.tenants {
        if tenant.name.is_empty()
            || !names.insert(tenant.name.clone())
            || !tenant.policy_file.is_absolute()
            || !policies.insert(tenant.policy_file.clone())
        {
            return Err("tenants require unique names and absolute policy paths".into());
        }
        let mut pool =
            |primary: &str, replicas: &[String]| -> Result<Pool, Box<dyn std::error::Error>> {
                let mut peers = Vec::new();
                for item in std::iter::once(primary).chain(replicas.iter().map(String::as_str)) {
                    let url = sidecar(item)?;
                    if !sidecars.insert(url.clone()) {
                        return Err("capture sidecars must be distinct per tenant and arm".into());
                    }
                    peers.push(url);
                }
                Ok(Pool {
                    peers,
                    next: std::sync::atomic::AtomicUsize::new(0),
                })
            };
        let token = env::var(&tenant.token_env)?;
        if token.len() < 32 {
            return Err("gateway tokens require at least 32 characters".into());
        }
        let key: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        let value = Tenant {
            name: tenant.name,
            baseline: pool(&tenant.baseline, &tenant.baseline_replicas)?,
            candidate: pool(&tenant.candidate, &tenant.candidate_replicas)?,
            candidate_steps: tenant
                .candidate_steps
                .into_iter()
                .map(|(role, url)| Ok((role, pool(&url, &[])?)))
                .collect::<Result<_, Box<dyn std::error::Error>>>()?,
            routing: tenant.routing,
            routes: Mutex::default(),
            slots: Arc::new(Semaphore::new(32)),
            policy_file: tenant.policy_file,
        };
        if tenants.insert(key, value).is_some() {
            return Err("duplicate gateway credential".into());
        }
    }
    if tenants.is_empty() {
        return Err("configure at least one tenant".into());
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(600))
        .build()?;
    let state = Arc::new(Gateway { client, tenants });
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(inference))
        .route("/v1/completions", post(inference))
        .route("/v1/responses", post(inference))
        .route("/v1/messages", post(inference))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(config.listen).await?;
    println!("LISTEN {}", listener.local_addr()?);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn policy(bps: u16) -> Policy {
        Policy {
            tenant: "a".into(),
            candidate_basis_points: bps,
            epoch: "one".into(),
            expires_unix: u64::MAX,
        }
    }
    #[test]
    fn cohort_is_sticky_and_failure_events_are_epoch_scoped() {
        let mut routes = Routes::default();
        let mut p = policy(10000);
        assert!(routes.select(Some(&p), "a", "workflow-7"));
        p.candidate_basis_points = 1;
        assert!(routes.select(Some(&p), "a", "workflow-7"));
        for _ in 0..3 {
            routes.observe("stale", true);
        }
        assert!(routes.select(Some(&p), "a", "workflow-7"));
        for _ in 0..3 {
            routes.observe("one", true);
        }
        assert!(!routes.select(Some(&p), "a", "workflow-7"));
        p.epoch = "two".into();
        p.candidate_basis_points = 10000;
        assert!(routes.select(Some(&p), "a", "workflow-7"));
    }
    #[test]
    fn affinity_reuses_one_peer_and_round_robin_balances() {
        let pool = Pool {
            peers: vec![
                sidecar("http://127.0.0.1:1").unwrap(),
                sidecar("http://127.0.0.1:2").unwrap(),
            ],
            next: std::sync::atomic::AtomicUsize::new(0),
        };
        let select = |r| pool.select(r, "tenant", "prefix");
        assert_eq!(select(Routing::Affinity), select(Routing::Affinity));
        assert_ne!(select(Routing::RoundRobin), select(Routing::RoundRobin));
    }
}
