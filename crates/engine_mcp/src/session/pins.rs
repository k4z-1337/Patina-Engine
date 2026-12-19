//! `debug_pins` with `source: "studio_play"`: the paused Studio Play moment the person sees,
//! pinned between lends through the program's own pin function ([`Lender::live_pin`]).
use super::{Session, ToolResult, failure};
use crate::{
    debugger::{PinArgs, PinSource},
    embed::{Lender, LivePinCall, studio_play_unavailable},
};
use engine_scene::tier::Tier;

impl Session {
    pub(super) fn live_pin(
        &mut self,
        args: serde_json::Value,
        host: &mut dyn Lender,
    ) -> ToolResult {
        let pin = PinArgs::parse(args)?;
        let Some(live) = pin.live()? else {
            return Err(failure(
                "internal_error",
                "Only a Studio Play pin is answered between lends",
                "source",
                "Call again.",
            ));
        };
        debug_assert_eq!(pin.source, Some(PinSource::StudioPlay));
        if !self.is_lent() {
            return Err(studio_play_unavailable("standalone"));
        }
        if !self.holds_display_map(host) {
            return Err(studio_play_unavailable("no shared display"));
        }
        if !live.dry_run && !self.writable() {
            return Err(crate::debugger::pin_permission_denied());
        }
        let call = LivePinCall {
            actor: &self.actor,
            ..live
        };
        let receipt = host.live_pin(call)?;
        if !call.dry_run {
            let label = format!(
                "Pinned Studio Play at tick {} ({})",
                receipt["tick"],
                receipt["id"].as_str().unwrap_or("unnamed")
            );
            self.record_at(host.history().revision(), "debug_pins", &label, Tier::Write);
            if let Some(entry) = self.audit.back_mut() {
                entry["command"] = serde_json::json!("debug_pin.create_live");
                entry["id"] = receipt["id"].clone();
                entry["pins_revision"] = receipt["pins_revision"].clone();
            }
        }
        Ok(receipt)
    }
}
