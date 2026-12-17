//! A read from the shared map's renderer, after the usual protocol and binding checks.
use super::{Session, ToolResult};
use crate::embed::{GAME_FRAME_SIZE, Lender, MAX_GAME_FRAME_PNG_BYTES, game_frame_unavailable};
use base64::Engine;
use serde_json::{Value, json};

impl Session {
    pub(super) fn game_frame(&self, args: Value, lender: Option<&mut dyn Lender>) -> ToolResult {
        if !args.as_object().is_some_and(serde_json::Map::is_empty) {
            return Err(json!({
                "code":"invalid_arguments", "path":"arguments",
                "message":"game_frame takes no arguments.",
                "expected":{}, "got":args, "hint":"Call game_frame with {}."
            }));
        }
        if !self.is_lent() {
            return Err(game_frame_unavailable("standalone"));
        }
        let Some(host) = lender.filter(|host| self.holds_display_map(*host)) else {
            return Err(game_frame_unavailable("no shared display"));
        };
        let Some(gpu) = &self.host_gpu else {
            return Err(game_frame_unavailable("host without a GPU"));
        };
        // The detached session history is a placeholder while Studio holds its map.
        let revision = host.history().revision();
        let png = host.game_frame()?;
        check_size(u64::try_from(png.len()).ok())?;
        let [width, height] = GAME_FRAME_SIZE;
        Ok(json!({
            "revision":revision.to_string(), "width":width, "height":height,
            "backend":gpu.backend, "adapter":gpu.adapter,
            "image":{"type":"image", "mimeType":"image/png",
                "data":base64::engine::general_purpose::STANDARD.encode(png)}
        }))
    }
}

fn check_size(bytes: Option<u64>) -> Result<(), Value> {
    if bytes.is_some_and(|n| n <= MAX_GAME_FRAME_PNG_BYTES) {
        return Ok(());
    }
    Err(json!({
        "code":"game_frame_too_large", "path":"game_frame.image",
        "message":"The game frame PNG exceeds the capture limit.",
        "expected":format!("at most {MAX_GAME_FRAME_PNG_BYTES} bytes"),
        "got":bytes.map_or_else(|| "more than u64::MAX bytes".to_owned(), |n| n.to_string()),
        "hint":"Capture the game frame locally with Studio's --screenshot-game-frame."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_frame_limits_png_before_base64() {
        let cap = MAX_GAME_FRAME_PNG_BYTES;
        check_size(Some(cap)).unwrap();
        for bytes in [Some(cap + 1), Some(1 << 32), Some(u64::MAX), None] {
            assert_eq!(
                check_size(bytes).unwrap_err()["code"],
                "game_frame_too_large"
            );
        }
    }
}
