//! Built-in document editors share the same routing and layout contract.
//! Register more providers in EDITORS before any less specific predicate.

use super::{
    CONTEXT, OpenTabKind, PanelSpec, StudioState, StudioUiInteraction, Ui, WorkspaceSurface,
    draw_central_workspace, tools,
};
use crate::ProjectItemKind;
use egui::TextureId;

type Tools = fn(&mut Ui, &mut StudioState, &mut StudioUiInteraction, bool);
type Provider = fn(&StudioState) -> Option<&'static Surface>;

pub(super) struct CanvasInput {
    pub(super) viewport: TextureId,
    pub(super) atlas: TextureId,
    pub(super) dt: f32,
}

pub(super) struct Surface {
    pub(super) id: &'static str,
    pub(super) tools: Option<Tools>,
    pub(super) context: Option<&'static PanelSpec>,
    pub(super) project_panel: bool,
    pub(super) supports_drawer: bool,
    pub(super) supports_split: bool,
    /// The canvas already places the compact performance readout.
    pub(super) summary_in_canvas: bool,
    pub(super) canvas: fn(&mut Ui, &mut StudioState, &mut StudioUiInteraction, CanvasInput),
}

impl Surface {
    pub(super) fn draw(
        &self,
        root: &mut Ui,
        s: &mut StudioState,
        state: &mut StudioUiInteraction,
        viewport: TextureId,
        atlas: TextureId,
        dt: f32,
    ) {
        state.drawn_surface = Some(self.id);
        state.visible_panels.push(self.id);
        (self.canvas)(
            root,
            s,
            state,
            CanvasInput {
                viewport,
                atlas,
                dt,
            },
        );
    }
}

const MAP: Surface = Surface {
    id: "map",
    tools: Some(tools::map_tools),
    context: Some(&CONTEXT),
    project_panel: true,
    supports_drawer: true,
    supports_split: true,
    summary_in_canvas: true,
    canvas: |root, s, state, input| {
        let ctx = root.ctx().clone();
        let compact = state.compact;
        draw_central_workspace(root, &ctx, s, state, input.viewport, compact);
    },
};

const SCRIPT: Surface = Surface {
    id: "script",
    tools: None,
    context: None,
    project_panel: false,
    supports_drawer: false,
    supports_split: false,
    summary_in_canvas: false,
    canvas: |root, s, state, input| {
        let ctx = root.ctx().clone();
        let compact = state.compact;
        crate::script_ui::draw_script_workspace(root, &ctx, s, state, input.atlas, compact);
    },
};

const ASSET: Surface = Surface {
    id: "asset",
    tools: None,
    context: None,
    project_panel: true,
    supports_drawer: true,
    supports_split: false,
    summary_in_canvas: false,
    canvas: draw_asset,
};

const EDITORS: &[Provider] = &[
    |s| (s.scripts.surface == WorkspaceSurface::Script).then_some(&SCRIPT),
    |s| {
        matches!(
            s.files.open_tabs.get(s.files.active_tab),
            Some(OpenTabKind::AssetPreview { .. })
        )
        .then_some(&ASSET)
    },
];

pub(super) fn active(s: &StudioState) -> &'static Surface {
    resolve(s, EDITORS)
}

fn resolve(s: &StudioState, editors: &[Provider]) -> &'static Surface {
    // Play owns the canvas even when a document tab stays selected.
    if s.pie.is_some() {
        return &MAP;
    }
    editors
        .iter()
        .find_map(|provider| provider(s))
        .unwrap_or(&MAP)
}

fn draw_asset(
    root: &mut Ui,
    s: &mut StudioState,
    state: &mut StudioUiInteraction,
    input: CanvasInput,
) {
    let Some(OpenTabKind::AssetPreview {
        rel_path,
        kind,
        is_missing,
    }) = s.files.open_tabs.get(s.files.active_tab).cloned()
    else {
        // Navigation closed this tab after layout. Never edit a stale path.
        root.ctx().request_repaint();
        return;
    };
    match (kind, is_missing) {
        (ProjectItemKind::Sprite | ProjectItemKind::Sound, false) => {
            state.media_preview.show(root, s, &rel_path, kind, input.dt)
        }
        (ProjectItemKind::Prefab, false) => {
            crate::prefab_editor::draw_tab(root, s, state, &rel_path)
        }
        (ProjectItemKind::Model3d, false) => {
            crate::glb_inspector::draw_tab(root, s, state, &rel_path)
        }
        _ => crate::files_ui::draw_asset_preview_tab_canvas(
            root,
            s,
            input.atlas,
            &rel_path,
            kind,
            is_missing,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourth_editor_supplies_tools_context_and_canvas_but_play_has_priority() {
        const EXTRA: Surface = Surface {
            id: "extra",
            tools: Some(|_, _, state, _| state.visible_panels.push("extra_tools")),
            context: Some(&PanelSpec {
                id: "extra_context",
                render: |_, _, state, _| state.visible_panels.push("extra_context"),
                ..CONTEXT
            }),
            canvas: |_, _, state, _| state.visible_panels.push("extra_canvas"),
            ..ASSET
        };
        let mut editors = EDITORS.to_vec();
        editors.push(|_| Some(&EXTRA));
        let mut s = StudioState::new_with_sample();
        assert_eq!(active(&s).id, "map");
        let surface = resolve(&s, &editors);
        assert_eq!(surface.id, "extra");
        let mut state = StudioUiInteraction::new();
        let texture = TextureId::default();
        let mut output = egui::Context::default().run_ui(Default::default(), |ui| {
            state.visible_panels.clear();
            tools::strip(ui, &mut s, &mut state, surface, false);
            (surface.context.unwrap().render)(ui, &mut s, &mut state, texture);
            surface.draw(ui, &mut s, &mut state, texture, texture, 0.);
        });
        output.textures_delta.clear();
        assert_eq!(
            state.visible_panels,
            ["extra_tools", "extra_context", "extra", "extra_canvas"]
        );

        s.open_project_file("behaviors/guide.pscript");
        assert_eq!(resolve(&s, &editors).id, "script");
        s.start_play().unwrap();
        assert_eq!(resolve(&s, &editors).id, "map");
        s.stop_play();
        s.activate_open_tab(0);
        s.files.open_or_focus_tab(OpenTabKind::AssetPreview {
            rel_path: "missing.png".into(),
            kind: ProjectItemKind::Sprite,
            is_missing: true,
        });
        assert_eq!(resolve(&s, &editors).id, "asset");
    }
}
