//! Publish explicit desktop copies without reading clipboard contents. The
//! egui-winit clipboard also buffers text for paste inside the editor.
use egui::OutputCommand;
use winit::window::Window;

#[derive(Default)]
pub(super) struct TextClipboard {
    // X owns no copy of the text. Keep the selection owner alive between frames.
    #[cfg(target_os = "linux")]
    x11: Option<x11_clipboard::Clipboard>,
}

fn requested_text(commands: &[OutputCommand]) -> Option<&str> {
    commands.iter().rev().find_map(|command| match command {
        OutputCommand::CopyText(text) => Some(text.as_str()),
        _ => None,
    })
}

impl TextClipboard {
    pub(super) fn publish(
        &mut self,
        window: &Window,
        commands: &[OutputCommand],
    ) -> Result<bool, String> {
        let Some(text) = requested_text(commands) else {
            return Ok(false);
        };
        self.store(window, text)?;
        Ok(true)
    }

    #[cfg(target_os = "linux")]
    fn store(&mut self, window: &Window, text: &str) -> Result<(), String> {
        use winit::raw_window_handle::{HasDisplayHandle, RawDisplayHandle};
        let display = window.display_handle().map_err(|e| e.to_string())?;
        match display.as_raw() {
            // egui-winit already sends these commands to smithay on Wayland.
            RawDisplayHandle::Wayland(_) => Ok(()),
            RawDisplayHandle::Xlib(_) | RawDisplayHandle::Xcb(_) => {
                let owner = match &mut self.x11 {
                    Some(owner) => owner,
                    None => self
                        .x11
                        .insert(x11_clipboard::Clipboard::new().map_err(|e| e.to_string())?),
                };
                let atoms = &owner.setter.atoms;
                owner
                    .store(atoms.clipboard, atoms.utf8_string, text.as_bytes())
                    .map_err(|e| e.to_string())
            }
            _ => Err("unsupported display".into()),
        }
    }

    #[cfg(windows)]
    fn store(&mut self, _window: &Window, text: &str) -> Result<(), String> {
        use windows::{
            ApplicationModel::DataTransfer::{Clipboard, DataPackage},
            core::HSTRING,
        };
        let data = DataPackage::new().map_err(|e| e.to_string())?;
        data.SetText(&HSTRING::from(text))
            .map_err(|e| e.to_string())?;
        Clipboard::SetContent(&data)
            .and_then(|()| Clipboard::Flush())
            .map_err(|e| e.to_string())
    }

    #[cfg(target_os = "macos")]
    fn store(&mut self, _window: &Window, text: &str) -> Result<(), String> {
        use objc2_app_kit::NSPasteboard;
        use objc2_foundation::NSString;
        let board = NSPasteboard::generalPasteboard();
        let _ = board.clearContents();
        if board.setString_forType(
            &NSString::from_str(text),
            &NSString::from_str("public.utf8-plain-text"),
        ) {
            Ok(())
        } else {
            Err("pasteboard rejected text".into())
        }
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    fn store(&mut self, _window: &Window, _text: &str) -> Result<(), String> {
        Err("unsupported desktop".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_uses_last_explicit_text_and_ignores_primary_selection() {
        let selected = OutputCommand::TextSelectionSettled("highlight".into());
        assert_eq!(requested_text(std::slice::from_ref(&selected)), None);
        assert_eq!(
            requested_text(&[
                OutputCommand::CopyText("old".into()),
                OutputCommand::CopyText("Game/雨".into()),
                selected,
            ]),
            Some("Game/雨")
        );
    }
}
