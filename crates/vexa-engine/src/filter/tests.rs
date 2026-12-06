use super::*;
use proptest::prelude::*;
use serde_json::json;

fn p(s: &str) -> Filter {
    Filter::parse(s).unwrap_or_else(|e| panic!("{s}: {e}"))
}

#[test]
fn parses_and_evaluates() {
    let doc = json!({
        "category": "books",
        "price": 12.5,
        "stock": 3,
        "tags": ["new", "sale"],
        "archived": false,
        "meta": {"lang": "en", "pages": 300},
        "nothing": null,
        "empty": []
    });
    let yes = [
        r#"category = "books""#,
        r#"category == "books" AND price < 20"#,
        "price >= 12.5 AND price <= 12.5",
        r#"tags = "sale""#,
        r#"tags IN ["x", "new"]"#,
        "archived = false",
        "archived != true",
        r#"meta.lang = "en" AND meta.pages > 299"#,
        r#"NOT category = "music""#,
        r#"missing != "x""#,
        "stock EXISTS AND NOT nothing EXISTS AND NOT empty EXISTS AND NOT missing EXISTS",
        r#"(category = "music" OR price < 13) and not (stock < 1)"#,
        r#"category > "a" AND category < "c""#,
        "stock IN [1, 2, 3.0]",
    ];
    for s in yes {
        assert!(p(s).matches(Some(&doc)), "{s}");
    }
    let no = [
        r#"category = "music""#,
        "price < 12.5",
        r#"price = "12.5""#,
        r#"tags = "old""#,
        "archived = true",
        "missing = 1",
        r#"meta.lang IN ["de"]"#,
        "missing EXISTS",
        "category > 5",
    ];
    for s in no {
        assert!(!p(s).matches(Some(&doc)), "{s}");
    }
    // no payload: only negations and != match
    assert!(p("a != 1").matches(None));
    assert!(p("NOT a EXISTS").matches(None));
    assert!(!p("a = 1").matches(None));
}

#[test]
fn precedence_and_structure() {
    assert_eq!(
        p("a = 1 OR b = 2 AND c = 3"),
        Filter::Or(vec![p("a = 1"), Filter::And(vec![p("b = 2"), p("c = 3")])])
    );
    assert_eq!(
        p("NOT NOT a EXISTS"),
        Filter::Not(Box::new(p("NOT a EXISTS")))
    );
    assert_eq!(p("a.b_c = -1e3").fields(), vec!["a.b_c"]);
    assert_eq!(
        p(r#"s = "q\"uo\\te\n""#),
        Filter::Cmp {
            field: "s".into(),
            op: CmpOp::Eq,
            value: Scalar::Str("q\"uo\\te\n".into())
        }
    );
}

#[test]
fn rejects_bad_input() {
    let bad = [
        "",
        "a",
        "a =",
        "= 1",
        "a = 1 AND",
        "(a = 1",
        "a = 1)",
        "a IN []",
        "a IN [1,]",
        r#"a = "open"#,
        "a < true",
        "a = 1e999",
        "1a = 2",
        "a..b = 1",
        "and = 1",
        "a = 1 b = 2",
        "a ! 1",
        "a = 'x'",
        r#"a = "\q""#,
    ];
    for s in bad {
        assert!(Filter::parse(s).is_err(), "{s:?} should not parse");
    }
    let deep = format!("{}a = 1{}", "(".repeat(40), ")".repeat(40));
    assert!(Filter::parse(&deep).is_err());
    let nots = format!("{}a = 1", "NOT ".repeat(40));
    assert!(Filter::parse(&nots).is_err());
    assert!(Filter::parse(&"x".repeat(MAX_FILTER_LEN + 1)).is_err());
}

pub(crate) fn arb_field() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("a".to_string()),
        Just("b".to_string()),
        Just("tags".to_string()),
        Just("m.x".to_string()),
    ]
}

pub(crate) fn arb_scalar() -> impl Strategy<Value = Scalar> {
    prop_oneof![
        prop_oneof![Just("x"), Just("y"), Just("z\"q")].prop_map(|s| Scalar::Str(s.into())),
        (-3i32..4).prop_map(|n| Scalar::Num(f64::from(n) / 2.0)),
        any::<bool>().prop_map(Scalar::Bool),
    ]
}

pub(crate) fn arb_filter() -> impl Strategy<Value = Filter> {
    let leaf = prop_oneof![
        (arb_field(), arb_scalar(), 0..6usize).prop_map(|(field, value, op)| {
            let op = [
                CmpOp::Eq,
                CmpOp::Ne,
                CmpOp::Lt,
                CmpOp::Le,
                CmpOp::Gt,
                CmpOp::Ge,
            ][op];
            let op = if matches!(value, Scalar::Bool(_)) && !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                CmpOp::Eq
            } else {
                op
            };
            Filter::Cmp { field, op, value }
        }),
        (arb_field(), prop::collection::vec(arb_scalar(), 1..4))
            .prop_map(|(field, values)| Filter::In { field, values }),
        arb_field().prop_map(|field| Filter::Exists { field }),
    ];
    leaf.prop_recursive(4, 24, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 2..4).prop_map(Filter::And),
            prop::collection::vec(inner.clone(), 2..4).prop_map(Filter::Or),
            inner.prop_map(|f| Filter::Not(Box::new(f))),
        ]
    })
}

pub(crate) fn arb_payload() -> impl Strategy<Value = Option<Value>> {
    let scalar = prop_oneof![
        prop_oneof![Just("x"), Just("y"), Just("z\"q")].prop_map(|s| json!(s)),
        (-3i32..4).prop_map(|n| json!(f64::from(n) / 2.0)),
        (-2i64..3).prop_map(|n| json!(n)),
        any::<bool>().prop_map(|b| json!(b)),
        Just(Value::Null),
    ];
    let value = prop_oneof![
        3 => scalar.clone(),
        1 => prop::collection::vec(scalar.clone(), 0..3).prop_map(Value::Array),
    ];
    prop::option::weighted(
        0.9,
        (
            prop::option::of(value.clone()),
            prop::option::of(value.clone()),
            prop::option::of(value.clone()),
            prop::option::of(value),
        )
            .prop_map(|(a, b, t, mx)| {
                let mut o = serde_json::Map::new();
                if let Some(a) = a {
                    o.insert("a".into(), a);
                }
                if let Some(b) = b {
                    o.insert("b".into(), b);
                }
                if let Some(t) = t {
                    o.insert("tags".into(), t);
                }
                if let Some(x) = mx {
                    o.insert("m".into(), json!({ "x": x }));
                }
                Value::Object(o)
            }),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn display_round_trips(f in arb_filter()) {
        let text = f.to_string();
        prop_assert_eq!(Filter::parse(&text).unwrap(), f);
    }

    #[test]
    fn not_and_ne_are_complements(f in arb_filter(), doc in arb_payload()) {
        prop_assert_eq!(
            Filter::Not(Box::new(f.clone())).matches(doc.as_ref()),
            !f.matches(doc.as_ref())
        );
        let bytes = doc.as_ref().map(|d| serde_json::to_vec(d).unwrap());
        prop_assert_eq!(f.matches_bytes(bytes.as_deref()), f.matches(doc.as_ref()));
    }

    #[test]
    fn parser_never_panics(s in "[ -~]{0,64}") {
        let _ = Filter::parse(&s);
    }
}
