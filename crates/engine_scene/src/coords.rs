//! The coordinates an edit carries: `[x, y]` in a 2D scene, `[x, y, z]` in a 3D one.
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error as _, SeqAccess, Visitor},
};
use serde_json::{Map, Value, json};

use crate::{
    FieldKind, SceneSdkError,
    document::Space,
    registry::{FieldDetail, FieldRefusal},
};

/// The component that holds an entity's position.
pub(crate) const TRANSFORM: &str = "engine.transform";

/// The fields of `engine.transform` that hold a position in `space`.
pub(crate) const fn position_fields(space: Space) -> &'static [&'static str] {
    match space {
        Space::TwoD => &["xy"],
        Space::ThreeD => &["xy", "z"],
    }
}

/// How many numbers a position in `space` has.
pub(crate) const fn axes(space: Space) -> usize {
    match space {
        Space::TwoD => 2,
        Space::ThreeD => 3,
    }
}

/// A position or an offset, written as the two or three numbers it was given: `[x, y]` for a
/// 2D scene (its world units), `[x, y, z]` for a 3D one (metres). The scene it is applied to
/// decides which it takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Coords {
    Xy([f32; 2]),
    Xyz([f32; 3]),
}

impl Coords {
    /// Its numbers, in axis order.
    #[must_use]
    pub const fn as_slice(&self) -> &[f32] {
        match self {
            Self::Xy(xy) => xy,
            Self::Xyz(xyz) => xyz,
        }
    }

    /// The space whose positions have this many numbers.
    #[must_use]
    pub const fn space(&self) -> Space {
        match self {
            Self::Xy(_) => Space::TwoD,
            Self::Xyz(_) => Space::ThreeD,
        }
    }

    /// Whether every number is zero, so an offset by it moves nothing.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.as_slice().iter().all(|v| *v == 0.0)
    }

    /// Whether it has as many numbers as a position in `space`; `op` and `field` name it in the
    /// refusal.
    pub(crate) fn check_arity(
        &self,
        space: Space,
        op: &str,
        field: &str,
    ) -> Result<(), SceneSdkError> {
        if self.space() == space {
            return Ok(());
        }
        let (kind, count) = match space {
            Space::TwoD => (FieldKind::Vec2, 2),
            Space::ThreeD => (
                FieldKind::Vec3 {
                    min: None,
                    max: None,
                },
                3,
            ),
        };
        Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
            component: op.to_owned(),
            field: field.to_owned(),
            index: None,
            kind,
            detail: FieldDetail::PositionArity { space, count },
            got: json!(self),
            cause: None,
        })))
    }

    /// Writes it as an `engine.transform`'s position.
    pub(crate) fn write(&self, transform: &mut Map<String, Value>) {
        let (xy, z) = match *self {
            Self::Xy(xy) => (xy, None),
            Self::Xyz([x, y, z]) => ([x, y], Some(z)),
        };
        transform.insert("xy".to_owned(), json!(xy));
        if let Some(z) = z {
            transform.insert("z".to_owned(), json!(z));
        }
    }
}

impl From<[f32; 2]> for Coords {
    fn from(xy: [f32; 2]) -> Self {
        Self::Xy(xy)
    }
}

impl From<[f32; 3]> for Coords {
    fn from(xyz: [f32; 3]) -> Self {
        Self::Xyz(xyz)
    }
}

impl Serialize for Coords {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Coords {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Numbers;
        impl<'de> Visitor<'de> for Numbers {
            type Value = Coords;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("two numbers [x, y], or three [x, y, z] in a 3D scene")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Coords, A::Error> {
                let mut numbers = [0.0_f32; 3];
                let mut count = 0;
                while let Some(number) = seq.next_element::<f32>()? {
                    let Some(slot) = numbers.get_mut(count) else {
                        return Err(A::Error::invalid_length(count + 1, &self));
                    };
                    *slot = number;
                    count += 1;
                }
                let [x, y, z] = numbers;
                match count {
                    2 => Ok(Coords::Xy([x, y])),
                    3 => Ok(Coords::Xyz([x, y, z])),
                    _ => Err(A::Error::invalid_length(count, &self)),
                }
            }
        }
        deserializer.deserialize_seq(Numbers)
    }
}
