//! A read from the shared map's renderer, after the usual protocol and binding checks.
//! Journey captures use the same pixel coordinates, PNG and metadata limits.
use super::{Session, ToolResult, decimal};
use crate::embed::{
    GAME_FRAME_SIZE, GameFrame, GameFrameRequest, HostGpu, Lender, MAX_GAME_FRAME_METADATA_BYTES,
    MAX_GAME_FRAME_PNG_BYTES, MAX_GAME_FRAME_SAMPLES, game_frame_unavailable,
};
use base64::Engine;
use serde_json::{Value, json};

fn invalid(path: &str, expected: &str, got: &str) -> Value {
    json!({
        "code":"invalid_arguments", "path":path, "mutated":false,
        "message":"Invalid game frame request.", "expected":expected, "got":got,
        "hint":"Send {} for the full PNG, or request state, a crop in display pixels and a decimal entity ID."
    })
}

impl GameFrameRequest {
    /// Validate before allocating a texture or opening a headless device.
    pub fn checked(
        crop: Option<[u32; 4]>,
        state: bool,
        entity: Option<u64>,
    ) -> Result<Self, Value> {
        let crop = crop.unwrap_or_else(|| Self::default().crop);
        let [x, y, w, h] = crop;
        let [width, height] = GAME_FRAME_SIZE;
        if w == 0
            || h == 0
            || x.checked_add(w).is_none_or(|n| n > width)
            || y.checked_add(h).is_none_or(|n| n > height)
        {
            return Err(invalid(
                "crop",
                "a nonempty [x,y,width,height] inside 640x360",
                &format!("{crop:?}"),
            ));
        }
        if !state && entity.is_some() {
            return Err(invalid("state", "true when requesting an entity", "false"));
        }
        Ok(Self {
            crop,
            state,
            entity,
        })
    }

    fn parse(args: Value) -> Result<Self, Value> {
        let Some(fields) = args.as_object().filter(|fields| {
            fields
                .keys()
                .all(|k| matches!(k.as_str(), "crop" | "state" | "entity"))
        }) else {
            return Err(invalid(
                "arguments",
                "an object with optional state, crop and entity",
                "unexpected arguments",
            ));
        };
        let entity = fields
            .get("entity")
            .map(|id| {
                id.as_str()
                    .and_then(|id| decimal(id, "entity").ok())
                    .ok_or_else(|| {
                        invalid(
                            "entity",
                            "a canonical decimal scene entity ID",
                            "invalid ID",
                        )
                    })
            })
            .transpose()?;
        let state = match fields.get("state") {
            Some(Value::Bool(wanted)) => *wanted,
            None => entity.is_some(),
            _ => return Err(invalid("state", "a boolean", "invalid type")),
        };
        let crop = fields
            .get("crop")
            .map(|raw| {
                <[u32; 4] as serde::Deserialize>::deserialize(raw).map_err(|_| {
                    invalid(
                        "crop",
                        "[x,y,width,height] in display pixels",
                        "expected four unsigned integers",
                    )
                })
            })
            .transpose()?;
        Self::checked(crop, state, entity)
    }
}

impl GameFrame {
    /// Bound metadata and PNG separately. Only the MCP image block carries the base64.
    pub fn into_content(self, gpu: &HostGpu, revision: Option<u64>) -> Result<Value, Value> {
        check_size(u64::try_from(self.png.len()).ok())?;
        let [width, height] = self.size;
        let mut data = json!({
            "width":width, "height":height, "backend":gpu.backend, "adapter":gpu.adapter
        });
        if let Some(revision) = revision {
            data["revision"] = json!(revision.to_string());
        }
        if !self.frames.is_empty() {
            if !u32::try_from(self.frames.len()).is_ok_and(|n| n <= MAX_GAME_FRAME_SAMPLES) {
                return Err(invalid("frames", "one to four samples", "too many samples"));
            }
            data["frames"] = Value::Array(self.frames);
        }
        let bytes = serde_json::to_vec(&data)
            .ok()
            .and_then(|v| u64::try_from(v.len()).ok());
        if !bytes.is_some_and(|n| n <= MAX_GAME_FRAME_METADATA_BYTES) {
            return Err(json!({
                "code":"game_frame_too_large","path":"game_frame.frames","mutated":false,
                "message":"Game frame metadata exceeds the response limit.",
                "expected":format!("at most {MAX_GAME_FRAME_METADATA_BYTES} bytes"),
                "got":bytes.map(|n|n.to_string()), "hint":"Request fewer checkpoints or focus on one entity."
            }));
        }
        data["image"] = json!({"type":"image", "mimeType":"image/png",
            "data":base64::engine::general_purpose::STANDARD.encode(self.png)});
        Ok(data)
    }
}

impl Session {
    pub(super) fn game_frame(&self, args: Value, lender: Option<&mut dyn Lender>) -> ToolResult {
        let request = GameFrameRequest::parse(args)?;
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
        let frame = host.observe_game_frame(request)?;
        let [_, _, width, height] = request.crop;
        if frame.size != [width, height] || frame.frames.len() != usize::from(request.state) {
            return Err(game_frame_unavailable("host returned incomplete evidence"));
        }
        frame.into_content(gpu, Some(revision))
    }
}

fn check_size(bytes: Option<u64>) -> Result<(), Value> {
    if bytes.is_some_and(|n| n <= MAX_GAME_FRAME_PNG_BYTES) {
        return Ok(());
    }
    Err(json!({
        "code":"game_frame_too_large", "path":"game_frame.image", "mutated":false,
        "message":"The game frame PNG exceeds the capture limit.",
        "expected":format!("at most {MAX_GAME_FRAME_PNG_BYTES} bytes"),
        "got":bytes.map_or_else(|| "more than u64::MAX bytes".to_owned(), |n| n.to_string()),
        "hint":"Request fewer checkpoints or a smaller crop."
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

    #[test]
    fn game_frame_requires_checked_rectangles_and_subjects() {
        assert_eq!(
            GameFrameRequest::parse(json!({})).unwrap(),
            GameFrameRequest::default()
        );
        let r =
            GameFrameRequest::parse(json!({"entity":u64::MAX.to_string(),"crop":[639,359,1,1]}))
                .unwrap();
        assert!(r.state);
        assert_eq!(r.entity, Some(u64::MAX));
        for args in [
            json!({"state":null}),
            json!({"entity":"01"}),
            json!({"entity":1}),
            json!({"state":false,"entity":"1"}),
            json!({"tick":1}),
            json!({"crop":null}),
            json!({"crop":[0,0,0,1]}),
            json!({"crop":[0,0,640,361]}),
            json!({"crop":[1,0,640,1]}),
            json!({"crop":[u32::MAX,0,2,1]}),
            json!({"crop":[0,u32::MAX,1,1]}),
            json!({"crop":[0,0,1,1_u64<<32]}),
            json!({"crop":[-1,2,3,4]}),
        ] {
            let error = GameFrameRequest::parse(args).unwrap_err();
            assert_eq!(error["code"], "invalid_arguments");
            assert_eq!(error["mutated"], false);
        }
    }

    #[test]
    fn game_frame_checks_combined_metadata_including_escaped_strings() {
        let gpu = HostGpu {
            backend: "test".into(),
            adapter: "test".into(),
        };
        let frame = |data| GameFrame {
            size: [4, 1],
            png: vec![1],
            frames: vec![data; 4],
        };
        frame(json!("ok"))
            .into_content(&gpu, Some(u64::MAX))
            .unwrap();
        let error = frame(json!("\n".repeat(8192)))
            .into_content(&gpu, None)
            .unwrap_err();
        assert_eq!(error["path"], "game_frame.frames");
    }
}
