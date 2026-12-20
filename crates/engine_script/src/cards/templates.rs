/// Built-in starter behavior templates offered by `+ Add behavior` in the Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BehaviorTemplateKind {
    /// Greets visitors once, then shares a repeat hint (`TALKING_CHARACTER_TEMPLATE`).
    TalkingCharacter,
    /// Gated 3v3 steward trial with 5 guard rules & safe loss retry (`STEWARD_TRIAL_TEMPLATE`).
    StewardTrial,
    /// Seen-based 4-zone milestone ledger (`MILESTONE_LEDGER_TEMPLATE`).
    MilestoneLedger,
    /// Seen-gated approach road tease with Ledger-complete priority (`APPROACH_ANCHOR_TEMPLATE`).
    ApproachAnchor,
    /// 3-click looping turn-back signpost (`APPROACH_SIGNPOST_TEMPLATE`).
    ApproachSignpost,
    /// Coin-checked solo/bundle supply counter (`SUPPLY_COUNTER_TEMPLATE`).
    SupplyCounter,
    /// Free, ungated rest waystation (`REST_WAYSTATION_TEMPLATE`).
    RestWaystation,
    /// Safe-hub party / roster gate with 8 creator fields & 3 beats (`ROSTER_GATE_TEMPLATE`).
    RosterGate,
    /// Reusable "While You Were Away" 5-section reconnect digest (`RECONNECT_DIGEST_TEMPLATE`).
    ReconnectDigest,
    /// Reusable game-agnostic "Errand / Notice Board" recipe (`ERRAND_NOTICE_BOARD_TEMPLATE`).
    ErrandNoticeBoard,
    /// Reusable game-agnostic "Practice Trial / Tactical Challenge" recipe (`PRACTICE_TRIAL_TEMPLATE`).
    PracticeTrial,
    /// Toggles an interactive sign/waystone on and off (`TOGGLE_MARKER_TEMPLATE`).
    ToggleMarker,
    /// Minimal valid `object` skeleton (`EMPTY_SCRIPT_TEMPLATE`).
    EmptyScript,
}

impl BehaviorTemplateKind {
    /// Ordered list of all built-in starter behavior templates.
    pub const ALL: [Self; 13] = [
        Self::TalkingCharacter,
        Self::StewardTrial,
        Self::MilestoneLedger,
        Self::ApproachAnchor,
        Self::ApproachSignpost,
        Self::SupplyCounter,
        Self::RestWaystation,
        Self::RosterGate,
        Self::ReconnectDigest,
        Self::ErrandNoticeBoard,
        Self::PracticeTrial,
        Self::ToggleMarker,
        Self::EmptyScript,
    ];

    /// Stable name agents and files use for this template (`"talking_character"`).
    pub const fn slug(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "talking_character",
            Self::StewardTrial => "steward_trial",
            Self::MilestoneLedger => "milestone_ledger",
            Self::ApproachAnchor => "approach_anchor",
            Self::ApproachSignpost => "approach_signpost",
            Self::SupplyCounter => "supply_counter",
            Self::RestWaystation => "rest_waystation",
            Self::RosterGate => "roster_gate",
            Self::ReconnectDigest => "reconnect_digest",
            Self::ErrandNoticeBoard => "errand_notice_board",
            Self::PracticeTrial => "practice_trial",
            Self::ToggleMarker => "toggle_marker",
            Self::EmptyScript => "empty_script",
        }
    }

    /// The template named `slug`, if there is one.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.slug() == slug)
    }

    /// Human-friendly picker title.
    pub const fn label(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "Talking character",
            Self::StewardTrial => "Gated 3v3 trial",
            Self::MilestoneLedger => "Milestone ledger",
            Self::ApproachAnchor => "Approach anchor",
            Self::ApproachSignpost => "Approach signpost",
            Self::SupplyCounter => "Supply counter",
            Self::RestWaystation => "Rest waystation",
            Self::RosterGate => "Party / Roster gate",
            Self::ReconnectDigest => "Reconnect digest",
            Self::ErrandNoticeBoard => "Errand / Notice Board",
            Self::PracticeTrial => "Practice Trial / Tactical Challenge",
            Self::ToggleMarker => "Toggle a marker",
            Self::EmptyScript => "Empty script",
        }
    }

    /// Short description shown in the `+ Add behavior` menu.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "Says a welcome line once, then a repeat hint.",
            Self::StewardTrial => "3v3 challenge gated on chain + free roam, 1x first-win reward.",
            Self::MilestoneLedger => "Stamps seen zone milestones up to completion.",
            Self::ApproachAnchor => "Seen-gated road tease with Ledger priority & 0 grants.",
            Self::ApproachSignpost => "3-line signpost cycle (back, rest, unopened notice).",
            Self::SupplyCounter => "Stock + coin check before spend; all-or-nothing bundle.",
            Self::RestWaystation => "Free rest point with zero coin gate and zero quest flags.",
            Self::RosterGate => "Two-pane squad & page swap gate with read-only inspect.",
            Self::ReconnectDigest => "Fixed 5-section While You Were Away panel & resume button.",
            Self::ErrandNoticeBoard => {
                "Board object with offer, accept, return states & read-only log line."
            }
            Self::PracticeTrial => {
                "Prep check, staged practice bouts, safe exit & read-only log line."
            }
            Self::ToggleMarker => "Switches a sign or waystone on and off when inspected.",
            Self::EmptyScript => "Blank object ready for custom state and events.",
        }
    }

    /// Default project-relative `.pscript` path for this template.
    pub const fn default_asset_path(self) -> &'static str {
        match self {
            Self::TalkingCharacter => "behaviors/guide.pscript",
            Self::StewardTrial => "behaviors/steward_trial.pscript",
            Self::MilestoneLedger => "behaviors/milestone_ledger.pscript",
            Self::ApproachAnchor => "behaviors/approach_anchor.pscript",
            Self::ApproachSignpost => "behaviors/approach_signpost.pscript",
            Self::SupplyCounter => "behaviors/supply_counter.pscript",
            Self::RestWaystation => "behaviors/rest_waystation.pscript",
            Self::RosterGate => "behaviors/roster_gate.pscript",
            Self::ReconnectDigest => "behaviors/reconnect_digest.pscript",
            Self::ErrandNoticeBoard => "behaviors/errand_notice_board.pscript",
            Self::PracticeTrial => "behaviors/practice_trial.pscript",
            Self::ToggleMarker => "behaviors/toggle_marker.pscript",
            Self::EmptyScript => "behaviors/custom_behavior.pscript",
        }
    }

    /// Starter `.pscript` source text.
    pub const fn template_source(self) -> &'static str {
        match self {
            Self::TalkingCharacter => super::TALKING_CHARACTER_TEMPLATE,
            Self::StewardTrial => super::STEWARD_TRIAL_TEMPLATE,
            Self::MilestoneLedger => super::MILESTONE_LEDGER_TEMPLATE,
            Self::ApproachAnchor => super::APPROACH_ANCHOR_TEMPLATE,
            Self::ApproachSignpost => super::APPROACH_SIGNPOST_TEMPLATE,
            Self::SupplyCounter => super::SUPPLY_COUNTER_TEMPLATE,
            Self::RestWaystation => super::REST_WAYSTATION_TEMPLATE,
            Self::RosterGate => super::ROSTER_GATE_TEMPLATE,
            Self::ReconnectDigest => super::RECONNECT_DIGEST_TEMPLATE,
            Self::ErrandNoticeBoard => super::ERRAND_NOTICE_BOARD_TEMPLATE,
            Self::PracticeTrial => super::PRACTICE_TRIAL_TEMPLATE,
            Self::ToggleMarker => super::TOGGLE_MARKER_TEMPLATE,
            Self::EmptyScript => super::EMPTY_SCRIPT_TEMPLATE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BehaviorTemplateKind;

    /// Agents name templates by slug (MCP `project_file_edit` `create`'s `template`): each is
    /// its own, and names its template back.
    #[test]
    fn every_template_has_its_own_slug() {
        let mut seen = std::collections::BTreeSet::new();
        for kind in BehaviorTemplateKind::ALL {
            assert!(seen.insert(kind.slug()), "{}", kind.slug());
            assert_eq!(BehaviorTemplateKind::from_slug(kind.slug()), Some(kind));
        }
        assert_eq!(BehaviorTemplateKind::from_slug("Talking character"), None);
    }
}
