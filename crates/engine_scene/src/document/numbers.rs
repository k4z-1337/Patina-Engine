//! Exact decimal reads for the scene's JSON values. Enabling serde_json's
//! float_roundtrip for one crate also changes unrelated typed f32 readers.

use serde::de::Error;
use serde_json::{Number, Value, value::RawValue};
use std::collections::BTreeMap;

fn has_float(value: &Value) -> bool {
    match value {
        Value::Number(n) => n.is_f64(),
        Value::Array(items) => items.iter().any(has_float),
        Value::Object(fields) => fields.values().any(has_float),
        _ => false,
    }
}

/// The normal reader has already validated syntax, depth, integers and
/// schema version. Borrow the original tokens only on paths to floats.
/// In particular, never convert an integer ID through a double or interpret
/// a number inside a string. Leave the integer tile arrays alone.
pub(super) fn restore_floats(value: &mut Value, source: &str) -> serde_json::Result<()> {
    if !has_float(value) {
        return Ok(());
    }
    match value {
        Value::Number(n) => {
            let exact = source
                .trim()
                .parse::<f64>()
                .map_err(serde_json::Error::custom)?;
            *n = Number::from_f64(exact)
                .ok_or_else(|| serde_json::Error::custom("scene number out of range"))?;
        }
        Value::Array(items) => {
            let tokens: Vec<&RawValue> = serde_json::from_str(source)?;
            for (item, token) in items.iter_mut().zip(tokens) {
                restore_floats(item, token.get())?;
            }
        }
        Value::Object(fields) => {
            let tokens: BTreeMap<String, &RawValue> = serde_json::from_str(source)?;
            for (key, token) in tokens {
                if let Some(field) = fields.get_mut(&key) {
                    restore_floats(field, token.get())?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[test]
fn decimal_bits_survive_next_to_exact_ids_strings_and_extensions() {
    let text = r#"{"z":[18446744073709551615, -0.0, 217.60000610351562, 1e100],
        "a": {"x\u0079": [-2.1760000610351562e2, 5e-324], "note": "217.60000610351562"}}"#;
    let mut value: Value = serde_json::from_str(text).unwrap();
    restore_floats(&mut value, text).unwrap();
    assert_eq!(value["z"][0].as_u64(), Some(u64::MAX));
    assert_eq!(
        value["z"][1].as_f64().unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(value["z"][2].as_f64(), Some(f64::from(217.6_f32)));
    assert_eq!(value["z"][3].as_f64(), Some(1e100));
    assert_eq!(value["a"]["xy"][0].as_f64(), Some(-f64::from(217.6_f32)));
    assert_eq!(value["a"]["xy"][1].as_f64().unwrap().to_bits(), 1);
    assert_eq!(value["a"]["note"], "217.60000610351562");
}
