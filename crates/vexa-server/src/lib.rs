//! The Vexa REST API: JSON over HTTP on top of [`vexa_engine::Database`].
//!
//! | Method | Path | Does |
//! |---|---|---|
//! | GET | `/health` | liveness check |
//! | GET | `/collections` | list collection names |
//! | POST | `/collections` | create a collection |
//! | GET | `/collections/{name}` | collection statistics |
//! | DELETE | `/collections/{name}` | drop a collection |
//! | POST | `/collections/{name}/indexes` | index a payload field |
//! | PUT | `/collections/{name}/points` | insert or replace points |
//! | POST | `/collections/{name}/points/delete` | delete points by id |
//! | GET | `/collections/{name}/points/{id}` | fetch one point |
//! | POST | `/collections/{name}/search` | nearest neighbours of a vector |
//! | POST | `/collections/{name}/recommend` | nearest neighbours of a stored point |
//! | POST | `/checkpoint` | seal everything to segment files |
//!
//! Errors are `{"error": code, "message": text}` with a matching HTTP status.
#![forbid(unsafe_code)]

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use vexa_engine::{
    CollectionConfig, Database, EngineError, Filter, Hit, IndexKind, Metric, Point, PointId,
    SearchRequest,
};

/// Largest request body accepted (a 10,000-point batch of 384-dim vectors fits).
pub const MAX_BODY_BYTES: usize = 64 << 20;

/// An error response.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_argument",
            message: message.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::NOT_FOUND,
            code: "not_found",
            message: message.into(),
        }
    }
}

impl From<EngineError> for ApiError {
    fn from(e: EngineError) -> ApiError {
        let code = e.code();
        let status = match code {
            "invalid_argument" => StatusCode::BAD_REQUEST,
            "not_found" => StatusCode::NOT_FOUND,
            "already_exists" => StatusCode::CONFLICT,
            "unavailable" => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        ApiError {
            status,
            code,
            message: e.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(json!({"error": self.code, "message": self.message}));
        (self.status, body).into_response()
    }
}

type ApiResult = Result<Json<Value>, ApiError>;

/// Runs a database call on the blocking thread pool (calls may wait for an fsync).
async fn blocking<T, F>(f: F) -> Result<T, ApiError>
where
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f).await.map_err(|e| ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        code: "internal",
        message: e.to_string(),
    })?
}

/// Builds the router.
pub fn router(db: Database) -> Router {
    Router::new()
        .route("/health", get(health))
        .route(
            "/collections",
            get(list_collections).post(create_collection),
        )
        .route(
            "/collections/{name}",
            get(collection_info).delete(drop_collection),
        )
        .route("/collections/{name}/indexes", post(create_index))
        .route("/collections/{name}/points", put(upsert))
        .route("/collections/{name}/points/delete", post(delete_points))
        .route("/collections/{name}/points/{id}", get(get_point))
        .route("/collections/{name}/search", post(search))
        .route("/collections/{name}/recommend", post(recommend))
        .route("/checkpoint", post(checkpoint))
        .fallback(|| async { ApiError::not_found("no such endpoint") })
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(db)
}

// ------------------------------------------------------------------ helpers

/// A JSON id: a non-negative integer or a string.
fn parse_id(v: &Value) -> Result<PointId, ApiError> {
    match v {
        Value::Number(n) => n
            .as_u64()
            .map(PointId::Num)
            .ok_or_else(|| ApiError::bad_request("numeric ids must be non-negative integers")),
        Value::String(s) => Ok(PointId::Str(s.clone())),
        _ => Err(ApiError::bad_request("an id is a number or a string")),
    }
}

/// An id in a URL path: digits mean a numeric id, anything else a string id.
fn path_id(s: &str) -> PointId {
    s.parse::<u64>()
        .map_or_else(|_| PointId::Str(s.to_string()), PointId::Num)
}

fn id_json(id: &PointId) -> Value {
    match id {
        PointId::Num(n) => json!(n),
        PointId::Str(s) => json!(s),
    }
}

fn hit_json(h: &Hit) -> Value {
    let mut v = json!({"id": id_json(&h.id), "score": h.score});
    if let Some(p) = &h.payload {
        v["payload"] = p.clone();
    }
    if let Some(vec) = &h.vector {
        v["vector"] = json!(vec);
    }
    v
}

fn parse_filter(f: Option<&str>) -> Result<Option<Filter>, ApiError> {
    f.filter(|s| !s.trim().is_empty())
        .map(|s| Filter::parse(s).map_err(|e| ApiError::bad_request(format!("filter: {e}"))))
        .transpose()
}

// ----------------------------------------------------------------- handlers

async fn health() -> Json<Value> {
    Json(json!({"status": "ok", "version": vexa_engine::VERSION}))
}

async fn list_collections(State(db): State<Database>) -> ApiResult {
    blocking(move || Ok(Json(json!({"collections": db.list_collections()?})))).await
}

#[derive(Deserialize)]
struct CreateCollection {
    name: String,
    dim: usize,
    #[serde(default)]
    metric: Option<String>,
    #[serde(default)]
    ef_search: Option<usize>,
    #[serde(default)]
    m: Option<usize>,
    #[serde(default)]
    ef_construction: Option<usize>,
}

async fn create_collection(
    State(db): State<Database>,
    Json(body): Json<CreateCollection>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let metric: Metric = body
        .metric
        .as_deref()
        .unwrap_or("cosine")
        .parse()
        .map_err(|e| ApiError::bad_request(format!("metric: {e}")))?;
    let mut cfg = CollectionConfig::new(body.dim, metric);
    if let Some(ef) = body.ef_search {
        cfg.ef_search = ef;
    }
    if let Some(m) = body.m {
        cfg.hnsw.m = m;
        cfg.hnsw.m0 = 2 * m;
    }
    if let Some(efc) = body.ef_construction {
        cfg.hnsw.ef_construction = efc;
    }
    let name = body.name;
    blocking(move || {
        db.create_collection(&name, cfg)?;
        Ok((StatusCode::CREATED, Json(json!({"created": name}))))
    })
    .await
}

async fn collection_info(State(db): State<Database>, Path(name): Path<String>) -> ApiResult {
    blocking(move || {
        let i = db.collection_info(&name)?;
        let indexes: Vec<Value> = i
            .indexes
            .iter()
            .map(|(f, k)| json!({"field": f, "kind": k.as_str()}))
            .collect();
        Ok(Json(json!({
            "name": i.name,
            "dim": i.config.dim,
            "metric": i.config.metric.as_str(),
            "ef_search": i.config.ef_search,
            "points": i.points,
            "segments": i.segments,
            "growing_rows": i.growing_rows,
            "sealing_rows": i.sealing_rows,
            "deleted_rows": i.deleted_rows,
            "indexes": indexes,
        })))
    })
    .await
}

async fn drop_collection(State(db): State<Database>, Path(name): Path<String>) -> ApiResult {
    blocking(move || {
        db.drop_collection(&name)?;
        Ok(Json(json!({"dropped": name})))
    })
    .await
}

#[derive(Deserialize)]
struct CreateIndex {
    field: String,
    kind: String,
}

async fn create_index(
    State(db): State<Database>,
    Path(name): Path<String>,
    Json(body): Json<CreateIndex>,
) -> ApiResult {
    let kind: IndexKind = body
        .kind
        .parse()
        .map_err(|_| ApiError::bad_request("kind must be keyword, numeric or bool"))?;
    blocking(move || {
        db.create_index(&name, &body.field, kind)?;
        Ok(Json(json!({"indexed": body.field, "kind": kind.as_str()})))
    })
    .await
}

#[derive(Deserialize)]
struct PointIn {
    id: Value,
    vector: Vec<f32>,
    #[serde(default)]
    payload: Option<Value>,
}

#[derive(Deserialize)]
struct UpsertBody {
    points: Vec<PointIn>,
}

async fn upsert(
    State(db): State<Database>,
    Path(name): Path<String>,
    Json(body): Json<UpsertBody>,
) -> ApiResult {
    let points = body
        .points
        .into_iter()
        .map(|p| {
            Ok(Point {
                id: parse_id(&p.id)?,
                vector: p.vector,
                payload: p.payload,
            })
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    let n = points.len();
    blocking(move || {
        let seq = db.upsert(&name, points)?;
        Ok(Json(json!({"upserted": n, "seq": seq})))
    })
    .await
}

#[derive(Deserialize)]
struct DeleteBody {
    ids: Vec<Value>,
}

async fn delete_points(
    State(db): State<Database>,
    Path(name): Path<String>,
    Json(body): Json<DeleteBody>,
) -> ApiResult {
    let ids = body
        .ids
        .iter()
        .map(parse_id)
        .collect::<Result<Vec<_>, _>>()?;
    blocking(move || {
        let seq = db.delete(&name, ids)?;
        Ok(Json(json!({"seq": seq})))
    })
    .await
}

async fn get_point(
    State(db): State<Database>,
    Path((name, id)): Path<(String, String)>,
) -> ApiResult {
    let id = path_id(&id);
    blocking(move || match db.get(&name, &id)? {
        Some(r) => Ok(Json(json!({
            "id": id_json(&r.id),
            "vector": r.vector,
            "payload": r.payload,
        }))),
        None => Err(ApiError::not_found(format!("point {id} not found"))),
    })
    .await
}

fn default_k() -> usize {
    10
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct SearchBody {
    vector: Vec<f32>,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default)]
    ef: Option<usize>,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default = "yes")]
    with_payload: bool,
    #[serde(default)]
    with_vector: bool,
}

async fn search(
    State(db): State<Database>,
    Path(name): Path<String>,
    Json(body): Json<SearchBody>,
) -> ApiResult {
    let mut req = SearchRequest::new(body.vector, body.k);
    req.ef = body.ef;
    req.filter = parse_filter(body.filter.as_deref())?;
    req.with_payload = body.with_payload;
    req.with_vector = body.with_vector;
    blocking(move || {
        let hits = db.search(&name, &req)?;
        Ok(Json(
            json!({"hits": hits.iter().map(hit_json).collect::<Vec<_>>()}),
        ))
    })
    .await
}

#[derive(Deserialize)]
struct RecommendBody {
    id: Value,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default = "yes")]
    with_payload: bool,
}

/// "More like this": the nearest neighbours of a stored point, without the point itself.
async fn recommend(
    State(db): State<Database>,
    Path(name): Path<String>,
    Json(body): Json<RecommendBody>,
) -> ApiResult {
    let id = parse_id(&body.id)?;
    let filter = parse_filter(body.filter.as_deref())?;
    blocking(move || {
        let Some(rec) = db.get(&name, &id)? else {
            return Err(ApiError::not_found(format!("point {id} not found")));
        };
        let mut req = SearchRequest::new(rec.vector, body.k.saturating_add(1));
        req.filter = filter;
        req.with_payload = body.with_payload;
        let mut hits = db.search(&name, &req)?;
        hits.retain(|h| h.id != id);
        hits.truncate(body.k);
        Ok(Json(
            json!({"hits": hits.iter().map(hit_json).collect::<Vec<_>>()}),
        ))
    })
    .await
}

async fn checkpoint(State(db): State<Database>) -> ApiResult {
    blocking(move || {
        db.checkpoint()?;
        Ok(Json(json!({"checkpoint": "done"})))
    })
    .await
}
