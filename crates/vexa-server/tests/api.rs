//! Every endpoint, called through the router (no network), plus a reopen.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use vexa_engine::{Database, DbOptions};
use vexa_storage::RealFs;

fn open(dir: &std::path::Path) -> Database {
    Database::open(Arc::new(RealFs), dir, DbOptions::default()).unwrap()
}

async fn call(db: &Database, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
        .unwrap();
    let resp = vexa_server::router(db.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, v)
}

fn movies() -> Value {
    json!({"points": [
        {"id": 1, "vector": [1.0, 0.0, 0.0], "payload": {"title": "A", "year": 2010, "genre": "scifi"}},
        {"id": 2, "vector": [0.9, 0.1, 0.0], "payload": {"title": "B", "year": 1995, "genre": "scifi"}},
        {"id": 3, "vector": [0.0, 1.0, 0.0], "payload": {"title": "C", "year": 2020, "genre": "comedy"}},
        {"id": "x-4", "vector": [0.0, 0.0, 1.0], "payload": {"title": "D", "year": 2001, "genre": "drama"}}
    ]})
}

#[tokio::test]
async fn crud_search_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());

    let (s, v) = call(&db, "GET", "/health", None).await;
    assert_eq!((s, v["status"].as_str()), (StatusCode::OK, Some("ok")));

    let (s, _) = call(
        &db,
        "POST",
        "/collections",
        Some(json!({"name": "movies", "dim": 3})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    let (s, v) = call(
        &db,
        "POST",
        "/collections",
        Some(json!({"name": "movies", "dim": 3})),
    )
    .await;
    assert_eq!(
        (s, v["error"].as_str()),
        (StatusCode::CONFLICT, Some("already_exists"))
    );
    let (s, _) = call(
        &db,
        "POST",
        "/collections",
        Some(json!({"name": "bad", "dim": 3, "metric": "manhattan"})),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    let (s, v) = call(&db, "PUT", "/collections/movies/points", Some(movies())).await;
    assert_eq!((s, v["upserted"].as_u64()), (StatusCode::OK, Some(4)));
    // wrong dimension
    let (s, _) = call(
        &db,
        "PUT",
        "/collections/movies/points",
        Some(json!({"points": [{"id": 9, "vector": [1.0]}]})),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&db, "PUT", "/collections/nope/points", Some(movies())).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    let (s, v) = call(&db, "GET", "/collections/movies/points/x-4", None).await;
    assert_eq!(
        (s, v["payload"]["title"].as_str()),
        (StatusCode::OK, Some("D"))
    );
    let (s, _) = call(&db, "GET", "/collections/movies/points/77", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    let (s, v) = call(
        &db,
        "POST",
        "/collections/movies/search",
        Some(json!({"vector": [1.0, 0.05, 0.0], "k": 2})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let ids: Vec<&Value> = v["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| &h["id"])
        .collect();
    assert_eq!(ids, vec![&json!(1), &json!(2)]);
    assert_eq!(v["hits"][0]["payload"]["title"], "A");

    // filter, with and without an index
    let body =
        json!({"vector": [1.0, 0.0, 0.0], "k": 10, "filter": "year > 2000 AND genre != \"drama\""});
    let (_, v) = call(
        &db,
        "POST",
        "/collections/movies/search",
        Some(body.clone()),
    )
    .await;
    let ids: Vec<&Value> = v["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| &h["id"])
        .collect();
    assert_eq!(ids, vec![&json!(1), &json!(3)]);
    let (s, _) = call(
        &db,
        "POST",
        "/collections/movies/indexes",
        Some(json!({"field": "year", "kind": "numeric"})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (_, v2) = call(&db, "POST", "/collections/movies/search", Some(body)).await;
    assert_eq!(v, v2);
    let (s, v) = call(
        &db,
        "POST",
        "/collections/movies/search",
        Some(json!({"vector": [1.0, 0.0, 0.0], "filter": "year >"})),
    )
    .await;
    assert_eq!(
        (s, v["error"].as_str()),
        (StatusCode::BAD_REQUEST, Some("invalid_argument"))
    );

    // more like this: excludes the point itself
    let (_, v) = call(
        &db,
        "POST",
        "/collections/movies/recommend",
        Some(json!({"id": 1, "k": 1})),
    )
    .await;
    assert_eq!(v["hits"][0]["id"], json!(2));

    let (s, _) = call(
        &db,
        "POST",
        "/collections/movies/points/delete",
        Some(json!({"ids": [2, "x-4"]})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (_, v) = call(&db, "GET", "/collections/movies", None).await;
    assert_eq!(v["points"], 2);
    assert_eq!(v["indexes"][0]["field"], "year");

    let (s, _) = call(&db, "POST", "/checkpoint", None).await;
    assert_eq!(s, StatusCode::OK);
    let (s, v) = call(&db, "GET", "/nowhere", None).await;
    assert_eq!(
        (s, v["error"].as_str()),
        (StatusCode::NOT_FOUND, Some("not_found"))
    );

    // survives a restart
    drop(db);
    let db = open(dir.path());
    let (_, v) = call(&db, "GET", "/collections", None).await;
    assert_eq!(v["collections"], json!(["movies"]));
    let (_, v) = call(&db, "GET", "/collections/movies/points/3", None).await;
    assert_eq!(v["payload"]["genre"], "comedy");

    let (s, _) = call(&db, "DELETE", "/collections/movies", None).await;
    assert_eq!(s, StatusCode::OK);
    let (s, _) = call(&db, "GET", "/collections/movies", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}
