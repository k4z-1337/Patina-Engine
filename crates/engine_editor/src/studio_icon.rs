//! One copy of the Studio mark for the native window and the painted title bar.

use std::io::Cursor;
use winit::window::{Icon, WindowAttributes};

const PNG: &[u8] = include_bytes!("../assets/patina.png");
const SIDE: u16 = 256;

fn rgba() -> Result<Vec<u8>, String> {
    let mut reader = png::Decoder::new(Cursor::new(PNG))
        .read_info()
        .map_err(|error| error.to_string())?;
    let info = reader.info();
    if (info.width, info.height) != (u32::from(SIDE), u32::from(SIDE))
        || info.color_type != png::ColorType::Rgba
        || info.bit_depth != png::BitDepth::Eight
    {
        return Err(format!("Expected a {SIDE} by {SIDE} RGBA8 Studio icon"));
    }
    let mut pixels = vec![0; usize::from(SIDE).pow(2) * 4];
    let frame = reader
        .next_frame(&mut pixels)
        .map_err(|error| error.to_string())?;
    if frame.buffer_size() != pixels.len() {
        return Err("Incomplete Studio icon frame".into());
    }
    Ok(pixels)
}

pub(crate) fn image() -> Result<egui::ColorImage, String> {
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [usize::from(SIDE); 2],
        &rgba()?,
    ))
}

pub(crate) fn apply(attrs: WindowAttributes) -> WindowAttributes {
    let side = u32::from(SIDE);
    let icon =
        rgba().and_then(|pixels| Icon::from_rgba(pixels, side, side).map_err(|e| e.to_string()));
    let icon = match icon {
        Ok(icon) => icon,
        Err(error) => {
            log::warn!("Could not load the Studio window icon. {error}");
            return attrs;
        }
    };
    // Windows selects the large icon separately from the small title icon.
    #[cfg(windows)]
    let attrs = {
        use winit::platform::windows::WindowAttributesExtWindows;
        attrs.with_taskbar_icon(Some(icon.clone()))
    };
    attrs.with_window_icon(Some(icon))
}

#[test]
fn window_title_and_largest_explorer_icon_share_the_same_mark() {
    assert!(include_bytes!("../assets/patina.ico").ends_with(PNG));
    assert_eq!(image().unwrap().size, [256, 256]);
    assert!(apply(WindowAttributes::default()).window_icon.is_some());
}
