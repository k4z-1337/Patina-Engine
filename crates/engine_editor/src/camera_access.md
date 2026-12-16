The active camera is a read-only snapshot. Use `StudioState::set_camera_center`
for a logical world position and the viewport commands to change projection.
A cloned camera is detached from the map and its view history.

Direct assignment would bypass the map's projection history.

```compile_fail,E0616
use engine_editor::{GridProjection, StudioState};
fn bypass(studio: &mut StudioState) {
    studio.camera.projection = GridProjection::Isometric2to1;
}
```

Replacing the whole camera would bypass that history too.

```compile_fail,E0616
use engine_editor::{StudioState, ViewportCamera};
fn replace(studio: &mut StudioState, previous: ViewportCamera) {
    studio.camera = previous;
}
```
