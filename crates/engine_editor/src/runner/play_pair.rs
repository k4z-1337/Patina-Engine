//! Native views of the same fixed-tick session driven by Studio and MCP.
//! Each window owns a surface and an egui context. Neither advances time on redraw.
use super::{
    ActiveEventLoop, DesktopGpuState, EventLoopProxy, Instant, LogicalSize, StudioEvent,
    StudioState, Window, WindowAttributes, WindowEvent, WindowId, accesskit_winit,
    configure_window, paint_window, surface_extent, window_ui,
};
use crate::theme::PATINA_DARK as THEME;
use egui::{Color32, RichText, Stroke, vec2};
use engine_scene::net::pair::{PairOp, PairStatus};
use std::{collections::BTreeSet, sync::Arc, time::Duration};
use winit::{
    dpi::LogicalPosition,
    keyboard::{KeyCode, PhysicalKey},
};

const CLIENTS: [u8; 2] = [1, 2];
const STEP: Duration = Duration::from_nanos(16_666_667);

#[derive(Default)]
pub(super) struct Windows {
    views: Option<[View; 2]>,
    origin: Option<u64>,
    revision: Option<u64>,
    focused: Option<usize>,
    held: BTreeSet<KeyCode>,
    next_tick: Option<Instant>,
    movement: Option<Movement>,
}

struct Movement {
    client: usize,
    axis: [i8; 2],
    previous: [i8; 2],
}

impl Windows {
    // Equal axes do not prove that a key still owns this input. Another writer
    // can set the same value, or replace the entire session between two frames.
    fn reconcile_keys(&mut self, status: &PairStatus) {
        let (Some(revision), Some(i)) = (self.revision, self.focused) else {
            return;
        };
        let mut seen = revision;
        for entry in status.audit.iter().filter(|a| a.revision > revision) {
            if seen.checked_add(1) != Some(entry.revision)
                || entry.ops.iter().any(|op| match op {
                    PairOp::Step { .. } => false,
                    PairOp::Input { client, .. } => *client == CLIENTS[i],
                    PairOp::Start | PairOp::Stop | PairOp::Undo | PairOp::Redo => true,
                })
            {
                break;
            }
            seen = entry.revision;
        }
        // A gap in the bounded audit trail also ends ownership. Require a
        // fresh physical key press before issuing more movement commands.
        if seen != status.revision {
            self.held.clear();
            self.next_tick = None;
            self.movement = None;
        }
    }

    pub(super) fn blur(&mut self, studio: &mut StudioState) {
        if self.movement.is_some() && self.origin == Some(studio.undo.origin()) {
            let status = studio.play_pair.status();
            self.reconcile_keys(&status);
            if let Some(old) = &self.movement
                && status.running
                && status.axes[old.client] == old.axis
                && old.axis != old.previous
            {
                studio.apply_pair(&[PairOp::Input {
                    client: CLIENTS[old.client],
                    axis: old.previous,
                }]);
            }
        }
        if let Some(i) = self.focused.take()
            && let Some(views) = &self.views
        {
            views[i].window.request_redraw();
        }
        self.held.clear();
        self.next_tick = None;
        self.movement = None;
    }

    fn index(&self, id: WindowId) -> Option<usize> {
        self.views
            .as_ref()?
            .iter()
            .position(|v| v.window.id() == id)
    }

    pub(super) fn access(&mut self, event: accesskit_winit::Event) {
        if let Some(i) = self.index(event.window_id)
            && let Some(views) = self.views.as_mut()
        {
            let v = &mut views[i];
            match event.window_event {
                accesskit_winit::WindowEvent::InitialTreeRequested => v.ctx.enable_accesskit(),
                accesskit_winit::WindowEvent::ActionRequested(req) => {
                    v.state.on_accesskit_action_request(req);
                }
                accesskit_winit::WindowEvent::AccessibilityDeactivated => v.ctx.disable_accesskit(),
            }
            v.window.request_redraw();
        }
    }

    fn stop(&mut self, studio: &mut StudioState, root: &DesktopGpuState) {
        self.blur(studio);
        self.views = None;
        self.movement = None;
        if studio.play_pair.running() {
            studio.apply_pair(&[PairOp::Stop]);
        }
        root.window.request_redraw();
    }

    pub(super) fn event(
        &mut self,
        id: WindowId,
        event: WindowEvent,
        studio: &mut StudioState,
        root: &DesktopGpuState,
    ) {
        if self.origin != Some(studio.undo.origin()) {
            return;
        }
        let Some(i) = self.index(id) else { return };
        let Some(views) = &mut self.views else { return };
        let view = &mut views[i];
        let _ = view.state.on_window_event(&view.window, &event);
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => self.stop(studio, root),
            WindowEvent::Occluded(false) => view.window.request_redraw(),
            WindowEvent::Focused(true) => {
                view.window.request_redraw();
                self.blur(studio);
                self.focused = Some(i);
            }
            WindowEvent::Focused(false) if self.focused == Some(i) => self.blur(studio),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } if self.focused == Some(i) => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                if !event.state.is_pressed() {
                    self.held.remove(&code);
                } else if !is_synthetic && !event.repeat {
                    if code == KeyCode::Escape {
                        self.stop(studio, root);
                        return;
                    }
                    self.held.insert(code);
                }
            }
            WindowEvent::Resized(size) => {
                if let Some((w, h)) =
                    surface_extent(size, root.device.limits().max_texture_dimension_2d)
                {
                    view.config.width = w;
                    view.config.height = h;
                    view.surface.configure(&root.device, &view.config);
                    view.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                let status = studio.play_pair.status();
                if status.running
                    && let Err(error) = view.draw(root, &status, i, self.focused == Some(i))
                {
                    self.stop(studio, root);
                    studio.last_error_banner = Some(error);
                }
            }
            _ => {}
        }
    }

    fn axis(&self) -> [i8; 2] {
        use KeyCode::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp, KeyA, KeyD, KeyS, KeyW};
        let down = |a, b| i8::from(self.held.contains(&a) || self.held.contains(&b));
        [
            127 * (down(KeyD, ArrowRight) - down(KeyA, ArrowLeft)),
            127 * (down(KeyS, ArrowDown) - down(KeyW, ArrowUp)),
        ]
    }

    /// Reconcile lifecycle and revisions even when the agent changed a session
    /// while both views were idle. Schedule a wakeup only while moving.
    pub(super) fn sync(
        &mut self,
        event_loop: &ActiveEventLoop,
        proxy: &EventLoopProxy<StudioEvent>,
        studio: &mut StudioState,
        root: &DesktopGpuState,
        now: Instant,
    ) -> Option<Instant> {
        let origin = studio.undo.origin();
        if self.origin != Some(origin) {
            *self = Self {
                origin: Some(origin),
                ..Self::default()
            };
        }
        if !studio.play_pair.running() {
            self.blur(studio);
            self.views = None;
            self.movement = None;
            return None;
        }
        if self.views.is_none() {
            match open(event_loop, proxy, root) {
                Ok(views) => self.views = Some(views),
                Err(error) => {
                    self.stop(studio, root);
                    studio.last_error_banner =
                        Some(format!("Could not open Play x2 windows. {error}"));
                    return None;
                }
            }
        }
        let status = studio.play_pair.status();
        self.reconcile_keys(&status);
        let axis = self.axis();
        let moving = self.focused.filter(|_| axis != [0, 0]);
        let mut ops = Vec::new();
        if let Some(old) = &self.movement
            && moving != Some(old.client)
        {
            if status.axes[old.client] == old.axis && old.axis != old.previous {
                ops.push(PairOp::Input {
                    client: CLIENTS[old.client],
                    axis: old.previous,
                });
            }
            self.movement = None;
        }
        if let Some(i) = moving {
            let movement = self.movement.get_or_insert(Movement {
                client: i,
                axis,
                previous: status.axes[i],
            });
            if status.axes[i] != movement.axis {
                movement.previous = status.axes[i];
            }
            movement.axis = axis;
            if status.axes[i] != axis {
                ops.push(PairOp::Input {
                    client: CLIENTS[i],
                    axis,
                });
            }
            let next = self.next_tick.get_or_insert(now);
            if *next <= now {
                // Coalesce elapsed fixed ticks in one undoable operation. Limit
                // catch-up after a long window drag or scheduler suspension.
                let mut ticks = 0;
                while *next <= now && ticks < 6 {
                    ticks += 1;
                    *next += STEP;
                }
                if *next <= now {
                    *next = now + STEP;
                }
                ops.push(PairOp::Step { ticks });
            }
        } else {
            self.next_tick = None;
        }
        if !ops.is_empty() {
            if !studio.apply_pair(&ops) {
                self.blur(studio);
                self.movement = None;
            }
            root.window.request_redraw();
            self.revision = None;
        }
        if self.revision != Some(status.revision)
            && let Some(views) = &self.views
        {
            self.revision = Some(studio.play_pair.revision());
            for view in views {
                view.window.request_redraw();
            }
        }
        self.next_tick
    }
}

struct View {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    ctx: egui::Context,
    state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
}

fn open(
    event_loop: &ActiveEventLoop,
    proxy: &EventLoopProxy<StudioEvent>,
    root: &DesktopGpuState,
) -> Result<[View; 2], String> {
    let (origin, width) =
        root.window
            .current_monitor()
            .map_or((LogicalPosition::new(0.0, 0.0), 1200.0), |m| {
                let scale = m.scale_factor();
                (
                    m.position().to_logical::<f64>(scale),
                    m.size().to_logical::<f64>(scale).width,
                )
            });
    let w = (width * 0.5 - 32.0).clamp(320.0, 560.0);
    let create = |client: u8| -> Result<View, String> {
        let x = origin.x + width * 0.5 + if client == 1 { -w - 12.0 } else { 12.0 };
        let attrs = WindowAttributes::default()
            .with_title(format!("Patina Play x2 - Client {client}"))
            .with_position(LogicalPosition::new(x, origin.y + 96.0))
            .with_inner_size(LogicalSize::new(w, 380.0))
            .with_min_inner_size(LogicalSize::new(320.0, 250.0))
            .with_visible(false);
        let attrs = crate::studio_icon::apply(attrs);
        let window = Arc::new(event_loop.create_window(attrs).map_err(|e| e.to_string())?);
        let surface = root
            .instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| e.to_string())?;
        let config = configure_window(&window, &surface, &root.adapter, &root.device)?;
        let (ctx, state, renderer) = window_ui(
            event_loop,
            &window,
            proxy.clone(),
            &root.device,
            config.format,
            None,
        );
        Ok(View {
            window,
            surface,
            config,
            ctx,
            state,
            renderer,
        })
    };
    let views = [create(1)?, create(2)?];
    for view in &views {
        view.window.set_visible(true);
        view.window.request_redraw();
    }
    Ok(views)
}

impl View {
    fn draw(
        &mut self,
        root: &DesktopGpuState,
        status: &PairStatus,
        client: usize,
        focused: bool,
    ) -> Result<(), String> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        // Acquire before running egui. A skipped frame must not lose texture deltas.
        let (frame, reconfigure) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Lost => {
                self.surface = root
                    .instance
                    .create_surface(Arc::clone(&self.window))
                    .map_err(|e| format!("Play x2 surface lost. {e}"))?;
                self.surface.configure(&root.device, &self.config);
                self.window.request_redraw();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&root.device, &self.config);
                self.window.request_redraw();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                self.window.request_redraw();
                return Ok(());
            }
            _ => return Ok(()),
        };
        let raw = self.state.take_egui_input(&self.window);
        let mut output = self
            .ctx
            .run_ui(raw, |ui| draw_client(ui, status, client, focused));
        self.state
            .handle_platform_output(&self.window, output.platform_output);
        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in &deltas {
                self.renderer
                    .update_texture(&root.device, &root.queue, id, delta);
            }
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: output.pixels_per_point,
        };
        let jobs = self.ctx.tessellate(output.shapes, screen.pixels_per_point);
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = root
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("patina_play_pair"),
            });
        let mut buffers =
            self.renderer
                .update_buffers(&root.device, &root.queue, &mut encoder, &jobs, &screen);
        paint_window(&mut encoder, &view, &self.renderer, &jobs, &screen, None);
        buffers.push(encoder.finish());
        root.queue.submit(buffers);
        root.queue.present(frame);
        for id in output.textures_delta.free.drain() {
            self.renderer.free_texture(&id);
        }
        if reconfigure {
            self.surface.configure(&root.device, &self.config);
        }
        Ok(())
    }
}

fn draw_client(ui: &mut egui::Ui, status: &PairStatus, client: usize, focused: bool) {
    let colors = [THEME.accent_text, THEME.copper_text];
    let here = colors[client];
    let positions = status.views[client];
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(THEME.bg_app).inner_margin(16))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Client {}", CLIENTS[client]))
                        .size(20.0)
                        .strong()
                        .color(here),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("TICK  {}", status.tick))
                            .monospace()
                            .color(THEME.text_secondary),
                    );
                });
            });
            ui.add_space(8.0);
            let available = ui.available_size();
            let (field, _) = ui.allocate_exact_size(
                vec2(available.x, (available.y - 60.0).max(64.0)),
                egui::Sense::hover(),
            );
            let p = ui.painter().with_clip_rect(field);
            p.rect_filled(field, 10, THEME.bg_canvas);
            let center = field.center();
            // Fixed camera at the spawn midpoint until a player reaches the
            // padding. Zoom out equally on both axes to keep both players visible.
            let offset = positions.map(|[x, y]| {
                // Replication positions are bounded by +/-131072 q64, exact in f32.
                vec2(x as f32 / 64.0 - 12.0, y as f32 / 64.0)
            });
            let room = (field.size() * 0.5 - vec2(30.0, 34.0)).max(vec2(1.0, 1.0));
            let span = offset[0].abs().max(offset[1].abs()).max(vec2(1.0, 1.0));
            let scale = 2.0_f32.min(room.x / span.x).min(room.y / span.y);
            let grid = Stroke::new(1.0, Color32::from_rgb(29, 38, 40));
            for side in [-1.0, 1.0] {
                let mut d = 32.0;
                while d < field.width().max(field.height()) * 0.5 {
                    p.vline(center.x + d * side, field.y_range(), grid);
                    p.hline(field.x_range(), center.y + d * side, grid);
                    d += 32.0;
                }
            }
            p.vline(
                center.x,
                field.y_range(),
                Stroke::new(1.0, THEME.border_default),
            );
            p.hline(
                field.x_range(),
                center.y,
                Stroke::new(1.0, THEME.border_default),
            );
            let edge = if focused {
                THEME.focus
            } else {
                THEME.border_default
            };
            p.rect_stroke(field, 10, Stroke::new(1.5, edge), egui::StrokeKind::Inside);

            for i in [1 - client, client] {
                let at = center + offset[i] * scale;
                let color = colors[i];
                let local = i == client;
                p.circle_filled(at + vec2(0.0, 3.0), 15.0, Color32::from_black_alpha(140));
                if local {
                    p.circle_stroke(at, 18.0, Stroke::new(2.0, color));
                }
                p.circle_filled(at, 13.0, color);
                p.text(
                    at,
                    egui::Align2::CENTER_CENTER,
                    CLIENTS[i].to_string(),
                    egui::FontId::monospace(16.0),
                    THEME.bg_app,
                );
            }
            ui.add_space(7.0);
            ui.horizontal(|ui| {
                for (i, [x, y]) in positions.into_iter().enumerate() {
                    let name = if client == i { "You" } else { "Peer" };
                    ui.label(
                        RichText::new(format!("{name}  {}, {}", x / 64, y / 64))
                            .monospace()
                            .color(colors[i]),
                    );
                }
            });
            let hint = if focused {
                "WASD or arrows to move    ·    Esc to stop"
            } else {
                "Focus this window to move your player"
            };
            ui.label(RichText::new(hint).color(THEME.text_secondary));
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    const RIGHT: PairOp = PairOp::Input {
        client: 1,
        axis: [127, 0],
    };

    fn moving() -> (StudioState, Windows) {
        let mut studio = StudioState::new_with_sample();
        assert!(studio.apply_pair(&[PairOp::Start, RIGHT, PairOp::Step { ticks: 1 }]));
        let windows = Windows {
            origin: Some(studio.undo.origin()),
            revision: Some(studio.play_pair.revision()),
            focused: Some(0),
            held: BTreeSet::from([KeyCode::ArrowRight]),
            next_tick: Some(Instant::now()),
            movement: Some(Movement {
                client: 0,
                axis: [127, 0],
                previous: [0, 0],
            }),
            ..Default::default()
        };
        (studio, windows)
    }

    fn agent(studio: &mut StudioState, ops: &[PairOp]) -> PairStatus {
        studio
            .play_pair
            .execute(
                ops,
                studio.play_pair.revision(),
                false,
                "agent",
                &studio.registry,
                &studio.prefabs,
            )
            .unwrap()
    }

    #[test]
    fn blur_preserves_a_new_owner_even_if_the_axis_is_identical() {
        let (mut studio, mut windows) = moving();
        let theirs = agent(&mut studio, &[RIGHT]);
        windows.blur(&mut studio);
        assert_eq!(studio.play_pair.status(), theirs);

        let (mut studio, mut windows) = moving();
        let peer = agent(
            &mut studio,
            &[
                PairOp::Input {
                    client: 2,
                    axis: [0, 127],
                },
                PairOp::Step { ticks: 1 },
            ],
        );
        windows.reconcile_keys(&peer);
        assert_eq!(windows.axis(), [127, 0]);
        windows.blur(&mut studio);
        assert_eq!(studio.play_pair.status().axes, [[0, 0], [0, 127]]);
    }

    #[test]
    fn replacement_history_and_audit_gaps_cancel_held_keys() {
        for case in 0..3 {
            let (mut studio, mut windows) = moving();
            match case {
                0 => {
                    agent(&mut studio, &[PairOp::Stop, PairOp::Start, RIGHT]);
                }
                1 => {
                    agent(&mut studio, &[PairOp::Undo]);
                    agent(&mut studio, &[PairOp::Redo]);
                }
                _ => {
                    for _ in 0..17 {
                        agent(&mut studio, &[PairOp::Step { ticks: 1 }]);
                    }
                }
            }
            let theirs = studio.play_pair.status();
            windows.reconcile_keys(&theirs);
            assert_eq!(windows.axis(), [0, 0]);
            assert!(windows.next_tick.is_none() && windows.movement.is_none());
            windows.blur(&mut studio);
            assert_eq!(studio.play_pair.status(), theirs);
        }
    }
}
