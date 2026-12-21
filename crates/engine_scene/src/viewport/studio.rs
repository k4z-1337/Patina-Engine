//! Typed, transient desktop settings. They have no effect on authored data or
//! the projection used by the game. The host supplies its actual state before
//! each command. History swaps only fields changed by the command.
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use super::layers::LayerSet;
use crate::ComponentRegistry;

// Deserializing through String also rejects {"brush":null}, which serde's
// externally tagged representation normally accepts for a unit variant.
macro_rules! choices {
    ($name:ident { $first:ident => $default:literal $(, $id:ident => $text:literal)* $(,)? }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(try_from = "String")]
        pub enum $name {
            #[default]
            #[serde(rename = $default)]
            $first,
            $( #[serde(rename = $text)] $id, )*
        }
        impl TryFrom<String> for $name {
            type Error = &'static str;
            fn try_from(value: String) -> Result<Self, Self::Error> {
                match value.as_str() {
                    $default => Ok(Self::$first),
                    $( $text => Ok(Self::$id), )*
                    _ => Err(concat!("expected ", $default, $( ", ", $text, )*)),
                }
            }
        }
        impl $name {
            fn schema() -> Value { json!({"enum": [$default, $($text),*]}) }
        }
    }
}

choices!(Theme { Dark => "dark", Light => "light" });
choices!(FileFocus { None => "none", Tree => "tree", Search => "search" });
choices!(Tool { Select => "select", Move => "move", Rotate => "rotate", Scale => "scale", Brush => "brush", Eraser => "eraser", Fill => "fill" });
choices!(GizmoSpace { Local => "local", World => "world" });
choices!(Context { Tiles => "tiles", Place => "place", Inspector => "inspector" });
choices!(Drawer { Closed => "closed", Problems => "problems", Console => "console", History => "undo_history", Comments => "comments", TilePalette => "tile_palette" });
choices!(Window { Normal => "normal", Maximized => "maximized", Minimized => "minimized" });
choices!(Zoom { Full => "100%", Overview => "50%", Double => "200%", Triple => "300%", Quad => "400%" });

pub(super) fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

// Register each field once for reads, strict writes, schema and inverse.
// Omitting a field preserves it. An explicit null is always an error.
macro_rules! controls {
    ($($name:ident: $ty:ty => $schema:expr),+ $(,)?) => {
        named_object! {
            #[derive(Default)]
            #[serde(deny_unknown_fields)]
            pub struct StudioControls {
                $(pub $name: $ty,)+
            }
        }

        named_object! {
            #[derive(Default)]
            #[serde(deny_unknown_fields)]
            pub struct StudioPatch {
                $(
                    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
                    pub $name: Option<$ty>,
                )+
            }
        }

        impl StudioPatch {
            pub fn is_empty(&self) -> bool { $(self.$name.is_none())&&+ }

            pub(super) fn overlay(&mut self, next: Self) {
                $(if next.$name.is_some() { self.$name = next.$name; })+
            }

            pub(super) fn remove_unchanged(&mut self, current: &StudioControls) {
                $(if self.$name == Some(current.$name) { self.$name = None; })+
            }

            pub(super) fn swap(&mut self, current: &mut StudioControls) {
                $(if let Some(field) = &mut self.$name { std::mem::swap(field, &mut current.$name); })+
            }
        }

        impl ComponentRegistry {
            /// The detailed schema travels on viewport reads. Keep tools/list bounded.
            pub fn studio_controls_schema() -> Value {
                let mut fields = serde_json::Map::new();
                $(fields.insert(stringify!($name).into(), $schema);)+
                json!({"type":"object","additionalProperties":false,"minProperties":1,"properties":fields})
            }
        }
    }
}

fn flag() -> Value {
    json!({"type":"boolean"})
}

controls! {
    theme: Theme => Theme::schema(),
    tool: Tool => Tool::schema(),
    context: Context => Context::schema(),
    drawer: Drawer => Drawer::schema(),
    project: bool => flag(),
    files_focus: FileFocus => FileFocus::schema(),
    properties: bool => flag(),
    compact_properties: bool => flag(),
    hierarchy: bool => flag(),
    focus: bool => flag(),
    mcp: bool => flag(),
    first_steps: bool => flag(),
    command_palette: bool => flag(),
    window: Window => Window::schema(),
    lighting_gizmos: bool => flag(),
    physics_gizmos: bool => flag(),
    rig_gizmos: bool => flag(),
    spline_gizmos: bool => flag(),
    gizmo_space: GizmoSpace => GizmoSpace::schema(),
    view_3d: bool => flag(),
    grid: bool => flag(),
    snap: bool => flag(),
    collision: bool => flag(),
    bounds: bool => flag(),
    camera_frame: bool => flag(),
    zoom: Zoom => Zoom::schema(),
    active_tab: bool => flag(),
    playing: bool => flag(),
    comment_paused: bool => flag(),
    hidden_layers: LayerSet => LayerSet::schema(),
    locked_layers: LayerSet => LayerSet::schema(),
}

impl StudioPatch {
    pub(super) const fn needs_execution(&self) -> bool {
        self.playing.is_some() || self.comment_paused.is_some()
    }

    /// Focusing the map's tab switches the active tab and is always a separate command.
    pub fn tab_only(&self) -> bool {
        self.active_tab.is_some()
            && Self {
                active_tab: None,
                ..*self
            }
            .is_empty()
    }

    pub(super) fn pause_only(&self) -> bool {
        self.comment_paused.is_some()
            && Self {
                comment_paused: None,
                ..*self
            }
            .is_empty()
    }

    /// Changes only layer eyes or locks.
    pub fn layers_only(&self) -> bool {
        (self.hidden_layers.is_some() || self.locked_layers.is_some())
            && Self {
                hidden_layers: None,
                locked_layers: None,
                ..*self
            }
            .is_empty()
    }

    /// Play starts or stops a live simulation and is always a separate command.
    pub fn play_only(&self) -> bool {
        self.playing.is_some()
            && Self {
                playing: None,
                ..*self
            }
            .is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registered_fields_are_strict_and_invert_without_touching_siblings() {
        let schema = ComponentRegistry::studio_controls_schema();
        let state = StudioControls::default();
        let values = serde_json::to_value(state).unwrap();
        assert_eq!(
            serde_json::from_value::<StudioControls>(values.clone()).unwrap(),
            state
        );
        assert!(serde_json::from_value::<StudioControls>(json!({"theme":"light"})).is_err());
        let fields = schema["properties"].as_object().unwrap();
        assert_eq!(fields.len(), values.as_object().unwrap().len());
        for field in ["hidden_layers", "locked_layers"] {
            assert_eq!(fields[field]["type"], "array", "{field}");
        }
        for (field, spec) in fields {
            assert!(serde_json::from_value::<StudioPatch>(json!({(field): null})).is_err());
            let choices = if spec["type"] == "array" {
                for bad in [
                    json!(null),
                    json!([256]),
                    json!([4_294_967_295_u32]),
                    json!([-1]),
                    json!([1, 1]),
                    json!(["0"]),
                    json!([1.5]),
                    json!({}),
                    json!(true),
                ] {
                    let wire = json!({(field): bad});
                    assert!(
                        serde_json::from_value::<StudioPatch>(wire.clone()).is_err(),
                        "{wire}"
                    );
                }
                vec![json!([]), json!([0]), json!([0, 255])]
            } else {
                spec["enum"]
                    .as_array()
                    .cloned()
                    .unwrap_or_else(|| vec![json!(true), json!(false)])
            };
            for choice in choices {
                let wire = json!({(field): choice});
                let mut edit: StudioPatch = serde_json::from_value(wire.clone()).unwrap();
                assert_eq!(serde_json::to_value(edit).unwrap(), wire);
                let mut next = state;
                edit.swap(&mut next);
                assert_eq!(serde_json::to_value(next).unwrap()[field], choice);
                edit.swap(&mut next);
                assert_eq!(next, state);
            }
        }
        for wire in [
            json!(null),
            json!([]),
            json!(["light"]),
            json!({"tool":{"brush":null}}),
            json!({"share":true}),
            json!({"theme":"ochre"}),
            json!({"zoom":62}),
        ] {
            assert!(serde_json::from_value::<StudioPatch>(wire).is_err());
        }
    }
}
