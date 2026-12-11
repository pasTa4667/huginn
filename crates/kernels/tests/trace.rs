//! With feature `trace`, `matmul()` opens one `matmul` span per call carrying the variant
//! name and the dimensions. Run with `cargo test -p kernels --features trace`.
#![cfg(feature = "trace")]

use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use kernels::matmul::{Dims, VARIANTS, matmul};
use tracing::field::{Field, Visit};
use tracing::span::Attributes;
use tracing::{Id, Subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::registry::Registry;

/// A recorded span: its name and its fields as `name=value` strings.
type Recorded = (String, Vec<String>);

/// Records every new span's name and fields.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<Recorded>>>);

struct Fields(Vec<String>);

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.push(format!("{}={value}", field.name()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.0.push(format!("{}={value:?}", field.name()));
    }
}

impl<S: Subscriber> Layer<S> for Recorder {
    fn on_new_span(&self, attrs: &Attributes<'_>, _id: &Id, _ctx: Context<'_, S>) {
        let mut fields = Fields(Vec::new());
        attrs.record(&mut fields);
        let name = attrs.metadata().name().to_string();
        self.0.lock().unwrap().push((name, fields.0));
    }
}

#[test]
fn matmul_opens_one_span_per_call_with_variant_and_dims() {
    let recorder = Recorder::default();
    let subscriber = Registry::default().with(recorder.clone());
    let d = Dims { m: 2, k: 3, n: 4 };
    let (a, b) = (vec![1.0; 6], vec![1.0; 12]);
    let mut c = vec![0.0; 8];

    tracing::subscriber::with_default(subscriber, || {
        matmul(&a, &b, &mut c, d);
        matmul(&a, &b, &mut c, d);
    });

    let variant = VARIANTS.last().unwrap().name;
    let expected = (
        "matmul".to_string(),
        vec![
            format!("variant={variant}"),
            "m=2".into(),
            "k=3".into(),
            "n=4".into(),
        ],
    );
    assert_eq!(
        *recorder.0.lock().unwrap(),
        vec![expected.clone(), expected]
    );
    assert_eq!(c, vec![3.0; 8], "the span must not change the result");
}
