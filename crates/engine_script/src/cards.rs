//! Shared **Cards** / **Text** view projection and minimal-span source splicer
//! (`SCRIPTING_DESIGN.md` §Authoring contract & `docs/design/studio-script-editor.md` §One script, two views).
//!
//! Both Cards and Text operate on one `.pscript` UTF-8 string. Editing a card replaces only the
//! targeted AST expression's `Span`, preserving `# comments`, blank lines, and surrounding formatting.

use crate::ast::{BinOp, Expr, ExprKind, MemberDecl, ScriptFile, Stmt, StmtKind, UnaryOp};
use crate::parser::{literal_token_span, parse_pscript};
use crate::types::{BehaviorRegistry, Span};
use serde::{Deserialize, Serialize};

mod templates;
pub use templates::BehaviorTemplateKind;

/// Built-in starter script for **Add behavior -> Talking character** (`SCRIPTING_DESIGN.md` §The first five minutes).
pub const TALKING_CHARACTER_TEMPLATE: &str = r#"# Greets visitors once, then shares a helpful hint on repeat visits.
object Guide
  state greeted: Bool = false

  on interact(player)
    if not greeted
      say "Welcome to Meadowbrook! The old bridge is east of here." to player
      set greeted = true
    else
      say "Take care near the tall grass north of the path!" to player
    end
  end
end
"#;

/// Built-in starter script for **Add behavior -> Toggle a marker** (`studio-script-editor.md` §From a scene to a running script).
pub const TOGGLE_MARKER_TEMPLATE: &str = r#"# Switches an interactive sign or beacon on and off when inspected.
object ToggleMarker
  state active: Bool = false

  on interact(player)
    if not active
      set active = true
      say "The waystone hums to life." to player
    else
      set active = false
      say "The waystone grows quiet again." to player
    end
  end
end
"#;

/// Reusable gated 3v3 trial recipe (`T-78` creator template: 5 guard rules, strict ASCII <= 85 chars).
pub const STEWARD_TRIAL_TEMPLATE: &str = r#"# Reusable gated 3v3 trial recipe (copy and replace [brackets] for your project):
# - Steward NPC: [name], at [place], after [chain] + free roam are both set.
# - Slot 1: [species] Lv [n], signature [technique] - the opener.
# - Slot 2: [species] Lv [n+1], signature [technique] - pressure.
# - Slot 3: [species] Lv [n+2], signature [technique] - the anchor (optional 1x cure).
# - Exclusion rule: keep one rare species OUT of the fixed 3-slot trial roster.
# - First-win reward: 1x [existing item id] checked AFTER won-flag guard; losses safe.
object StewardTrial
  param chain_done: Bool = true
  param free_roam_open: Bool = true
  param party_size: Int = 3
  param accept_offer: Bool = true
  param simulate_win: Bool = true
  state offer_shown: Bool = false
  state trial_won: Bool = false

  proc resolve_trial_outcome(challenger: Entity)
    if not simulate_win
      say "Trial lost. Nothing taken. Try again any time." to challenger
    else
      if not trial_won
        set trial_won = true
        say "Trial won. One Steward Draught, steward-issued." to challenger
      else
        say "Practice win. No reward - honour only." to challenger
      end
    end
  end

  on interact(player)
    if not chain_done or not free_roam_open
      say "Complete the local chain and open free roam first." to player
    else
      if party_size < 3
        say "A trial takes three. Bring three." to player
      else
        if not offer_shown
          set offer_shown = true
          say "Three of mine, three of yours. Begin?" to player
        else
          set offer_shown = false
          if not accept_offer
            say "No hurry. The trial stands when you are ready." to player
          else
            call resolve_trial_outcome(challenger: player)
          end
        end
      end
    end
  end
end
"#;

/// Reusable seen-based milestone ledger recipe (`T-78` creator template: strict ASCII <= 85 chars).
pub const MILESTONE_LEDGER_TEMPLATE: &str = r#"# Reusable seen-based milestone ledger recipe (replace [1..4] and [ledger place]):
# - Logs one SEEN entry per zone after free roam opens; no payout required by template.
object MilestoneLedger
  param free_roam_open: Bool = true
  param zones_total: Int = 4
  state zones_seen: Int = 0
  state ledger_complete: Bool = false

  on interact(player)
    if not free_roam_open
      say "Open free roam before stamping zone milestones." to player
    else
      if ledger_complete
        say "Ledger complete: every zone witnessed." to player
      else
        set zones_seen = zones_seen + 1
        if zones_seen >= zones_total
          set ledger_complete = true
          say "Ledger complete: every zone witnessed." to player
        else
          say "Ledger stamped: zone witnessed." to player
        end
      end
    end
  end
end
"#;

/// Reusable tease-and-return approach road anchor recipe (`T-83` creator template: strict ASCII <= 85 chars).
pub const APPROACH_ANCHOR_TEMPLATE: &str = r#"# Fill-in template (copy and replace [brackets]):
# - Anchor NPC: [name], at [home place], owns the tease.
# - Rest NPC: [name], at [rest place], the only rest point.
# - Approach: [start] to [mid landmark] to [turn-back].
# - Turn-back sign: "[future area]: beyond, unopened."
# - Signpost cycle: 3 lines - back, rest, unopened notice.
# - Seen gate: tease and flavour fire only after [seen flag] (never item/coin).
# - Exclusion rule: keep one unrevealed species OUT of every line, sign, banner.
# - Return rule: walk back reuses rest point; 0 rewards, flags, or stamps.
object ApproachAnchor
  param seen_gate: Bool = true
  param ledger_complete: Bool = false
  param approach_walked: Bool = false
  state talk_turn: Int = 0

  on interact(player)
    if not seen_gate
      say "Finish the local chapter before walking the ridge road." to player
    else
      if ledger_complete
        say "All field notes logged. The upper road keeps its quiet." to player
      else
        if approach_walked
          say "Ridge road walked and back safe. Rest at the waystation." to player
        else
          if talk_turn == 0
            set talk_turn = 1
            say "The ridge path is open walking, and no farther yet." to player
          else
            set talk_turn = 0
            say "Walk to the milestone, read the sign, and turn back." to player
          end
        end
      end
    end
  end
end
"#;

/// Reusable 3-line approach signpost cycle recipe (`T-83` creator template: strict ASCII <= 85 chars).
pub const APPROACH_SIGNPOST_TEMPLATE: &str = r#"# Reusable 3-line approach signpost cycle (replace [places] and [future area]):
# - Signpost cycle: 3 lines - back, rest, unopened notice, then loop to 1.
# - Turn-back sign shape: "[future area]: beyond, unopened." (0 rewards/flags).
object ApproachSignpost
  param seen_gate: Bool = true
  state click_step: Int = 0

  on interact(player)
    if not seen_gate
      say "Trail notice: stay on the marked road until ready." to player
    else
      if click_step == 0
        set click_step = 1
        say "Trailhead: village behind, ridge ahead." to player
      else
        if click_step == 1
          set click_step = 2
          say "Ridge road: rest at the waystation before any climb." to player
        else
          set click_step = 0
          say "Upper ridge: beyond, unopened." to player
        end
      end
    end
  end
end
"#;

/// Reusable coin-checked supply counter recipe (`T-88` creator template: strict ASCII <= 85 chars).
pub const SUPPLY_COUNTER_TEMPLATE: &str = r#"# Fill-in template (copy and replace [brackets]):
# - Counter NPC: [name], at [place], sells [goods].
# - Currency state: [balance], Int owned by host game HUD (never invented here).
# - Solo good: [good], price [n], 1 x [good] granted by host [grant action].
# - Bundle: [bundle], [good] x [a] plus [good 2] x [b], price [bundle price]
#   below solo sum. One check, one spend, all contents or nothing.
# - Sold-out rule: if [stock] is 0, refuse before coin check; spend and grant 0.
# - Guard order: 1. stock first, 2. coin check, 3. spend and grant together.
object SupplyCounter
  param solo_price: Int = 40
  param bundle_price: Int = 90
  param bundle_doses: Int = 3
  param stock_count: Int = 2
  param buyer_balance: Int = 40
  param choose_bundle: Bool = false
  param browse_only: Bool = false
  state greeted: Bool = false
  state coins_spent: Int = 0
  state doses_granted: Int = 0
  state stock_sold: Int = 0

  on interact(player)
    if browse_only
      if not greeted
        say "Counter open. Solo or bundle, coin checked first." to player
        set greeted = true
      else
        say "Back again? Coin checked before any spend." to player
      end
    else
      if stock_count < 1 or stock_sold == stock_count
        say "Out of stock. Nothing spent today." to player
      else
        if choose_bundle
          if buyer_balance - coins_spent < bundle_price
            say "Coin short. Nothing spent, nothing sold." to player
          else
            set coins_spent = coins_spent + bundle_price
            set doses_granted = doses_granted + bundle_doses
            set stock_sold = stock_sold + 1
            say "Bundle sold. Coin tallied, all in one go." to player
          end
        else
          if buyer_balance - coins_spent < solo_price
            say "Coin short. Nothing spent, nothing sold." to player
          else
            set coins_spent = coins_spent + solo_price
            set doses_granted = doses_granted + 1
            set stock_sold = stock_sold + 1
            say "Sold. One pack item, coin tallied true." to player
          end
        end
      end
    end
  end
end
"#;

/// Reusable no-cost rest waystation recipe (`T-88` creator template: strict ASCII <= 85 chars).
pub const REST_WAYSTATION_TEMPLATE: &str = r#"# Fill-in template (copy and replace [brackets]):
# - Keeper NPC: [name], at [place], the only keeper.
# - Rest action: [rest action], host game full-rest action (called once per rest).
# - Cost: none. Never coin-gated, item-gated, or flag-gated; 0 quest flags set.
# - Local state: rested_here (Bool talk state only, never a quest flag).
object RestWaystation
  param decline_rest: Bool = false
  state rested_here: Bool = false

  on interact(player)
    if decline_rest
      say "No rest taken. The bench keeps your place." to player
    else
      if not rested_here
        say "Rest here. No coin, no tally, just rest." to player
        set rested_here = true
      else
        say "Rested and ready. The road is yours again." to player
      end
    end
  end
end
"#;

/// Reusable Party / Roster Gate recipe (`T-93` creator template: 8 creator fields, 3 beats,
/// strict ASCII <= 85 chars, 0 Raw fallback, 0 game-specific terms).
pub const ROSTER_GATE_TEMPLATE: &str = r#"# Fill-in template (Party / Roster Gate - edit defaults in Inspector):
# - Cast: one stationary host or fixture (ledger or bunk board) in a hub room.
# - Creator fields: gate_name, party_name, storage_name, page_name,
#   party_limit, open_key, inspect_key, lead_rule_line.
# - Beat 1 (first open): title, subtitle, two panes (party, pages), close hint.
# - Beat 2 (swap): one confirm, atomic 1-way or 2-way; full-party and last-unit
#   refusals are 0-side-effect and teach the limit in one line.
# - Beat 3 (inspect): name + level, health n/max, status only when present,
#   one known skill line, one origin line. Read-only always.
# - Rules: storage never heals (healing lives at the host service); no release
#   action; recruitment overflow goes to first page with room in one line;
#   opening never starts an encounter and never sets a story flag.
object RosterGate
  param gate_name: Text = "Roster Ledger"
  param party_name: Text = "Active Squad"
  param storage_name: Text = "Reserve Bunks"
  param page_name: Text = "Page"
  param party_limit: Int = 6
  param open_key: Text = "R"
  param inspect_key: Text = "E"
  param lead_rule_line: Text = "Too spent to lead. Rest at the host first."
  param beat_mode: Int = 1
  param swap_action: Int = 1
  param active_count: Int = 3
  param reserve_count: Int = 2
  param unit_spent: Bool = false
  param promote_lead: Bool = false
  param has_status: Bool = false
  param skill_unlocked: Bool = true
  param inspect_slot: Int = 1
  state opened_once: Bool = false
  state moved_to_storage: Int = 0
  state moved_to_party: Int = 0
  state swaps_completed: Int = 0
  state overflow_paged: Int = 0
  state lead_swapped: Bool = false

  on interact(player)
    if beat_mode == 1
      if not opened_once
        set opened_once = true
        say gate_name to player
        say "Reserve pages hold who rests. Active squad walks." to player
        say "Left pane: active squad. Right pane: reserve pages." to player
        say "Press open key or Esc to close. Nothing moves." to player
      else
        say "Gate open. Active squad left, reserve pages right." to player
        if reserve_count + moved_to_storage - moved_to_party + overflow_paged < 1
          say "This reserve page is empty. Room to wait." to player
        end
      end
    else
      if beat_mode == 2
        if swap_action == 1
          if active_count - moved_to_storage + moved_to_party < 2
            say "Your last unit stays with you: one must walk beside you." to player
          else
            set moved_to_storage = moved_to_storage + 1
            if unit_spent
              say "Unit stored on page 1, still spent. Heal at the host." to player
            else
              say "Confirmed: unit moved to reserve page 1." to player
            end
          end
        else
          if swap_action == 2
            if active_count - moved_to_storage + moved_to_party == party_limit
              say "Squad is at the party limit. Store one unit first." to player
            else
              if promote_lead and unit_spent
                say lead_rule_line to player
              else
                set moved_to_party = moved_to_party + 1
                if unit_spent
                  say "Unit joins squad spent. Rest at the host first." to player
                else
                  if promote_lead
                    set lead_swapped = true
                    say "Confirmed: unit joins and takes the lead." to player
                  else
                    say "Confirmed: unit joins the active squad." to player
                  end
                end
              end
            end
          else
            if swap_action == 3
              if promote_lead and unit_spent
                say lead_rule_line to player
              else
                set swaps_completed = swaps_completed + 1
                say "Confirmed: swapped one unit each way." to player
              end
            else
              set overflow_paged = overflow_paged + 1
              say "Squad full: recruit sent to first page with room." to player
            end
          end
        end
      else
        say "Scout - Lv 5" to player
        if unit_spent
          say "Health 0/24" to player
        else
          say "Health 24/24" to player
        end
        if has_status
          say "Status: Tired" to player
        end
        if skill_unlocked
          say "Known skill: Quick Step." to player
        else
          say "No new skill unlocked yet." to player
        end
        if inspect_slot == 1
          say "Origin: leads the squad on foot." to player
        else
          if inspect_slot == 2
            say "Origin: walks in the active squad." to player
          else
            say "Origin: rests on reserve page 1." to player
          end
        end
      end
    end
  end
end
"#;

/// Reusable "While You Were Away" Reconnect Digest recipe (`T-103` creator template:
/// fixed 5-section order, same-board queue lifecycle, byte-for-byte section 5 copy,
/// section 6 creator knobs, strict ASCII <= 85 chars).
pub const RECONNECT_DIGEST_TEMPLATE: &str = r#"# Fill-in template (Reconnect Digest - edit section 6 knobs in Inspector):
# - Fixed order: 1. Needs You, 2. Mentions, 3. Progress, 4. World, 5. Resume.
# - Single-board queue: item_101_open and item_102_open persist across open,
#   close, and checkpoint restart; act and dismiss with reason clear 1 item.
# - Search & trail: exact-ID only; trail view never moves digest_cursor.
# - Guardrails: 0 persistent flags, 0 rewards, 0 unlocks; World capped at 5.
object ReconnectDigest
  param project_name: Text = "Meadowbrook"
  param world_greeting: Text = "Welcome back to the village square."
  param world_source_1: Text = "East bridge timber repaired."
  param world_source_2: Text = "Mill wheel turning steady."
  param world_source_3: Text = "South orchard path swept."
  param world_source_4: Text = "Creek ford stones marked."
  param world_source_5: Text = "Square notice board updated."
  param resume_target: Text = "Village Square Bench"
  param accent_color_token: Text = "copper"
  state item_101_open: Bool = true
  state item_102_open: Bool = true
  state panel_open: Bool = false
  state digest_cursor: Int = 3
  state sync_ready: Bool = true
  state resumed_once: Bool = false

  on interact(player)
    set panel_open = true
    if not sync_ready
      set sync_ready = true
      say "Still catching up - showing what we have." to player
    else
      say "While You Were Away" to player
      say world_greeting to player
      say "1. Needs You" to player
      if not item_101_open and not item_102_open
        say "Nothing needs you right now." to player
      else
        if item_101_open
          say "Needs You #101: Oldest request waiting." to player
        end
        if item_102_open
          say "Needs You #102: Second request waiting." to player
        end
      end
      say "2. Mentions" to player
      say "Mentions: Direct reply on thread #101." to player
      say "3. Progress" to player
      say "Progress: Bridge repair delivery finished." to player
      say "4. World" to player
      say world_source_5 to player
      say world_source_4 to player
      say world_source_3 to player
      say world_source_2 to player
      say world_source_1 to player
      say "5. Resume" to player
      say "Back to where I left off" to player
    end
  end

  on ui_action(player, verb, arg)
    if verb == "close"
      set panel_open = false
      say "Digest closed." to player
    else
      if verb == "act"
        if arg == "101" and item_101_open
          set item_101_open = false
          say "Acted on Needs You #101." to player
        else
          if arg == "102" and item_102_open
            set item_102_open = false
            say "Acted on Needs You #102." to player
          else
            if arg == "" and item_101_open
              set item_101_open = false
              say "Acted on Needs You #101." to player
            else
              if arg == "" and item_102_open
                set item_102_open = false
                say "Acted on Needs You #102." to player
              else
                say "Nothing needs you right now." to player
              end
            end
          end
        end
      else
        if verb == "dismiss"
          if arg == ""
            say "Dismiss this? A reason helps the team." to player
          else
            if item_101_open
              set item_101_open = false
              say "Dismissed Needs You #101 with reason." to player
            else
              if item_102_open
                set item_102_open = false
                say "Dismissed Needs You #102 with reason." to player
              else
                say "Nothing needs you right now." to player
              end
            end
          end
        else
          if verb == "broadcast"
            say "Plain broadcast routed to World only." to player
          else
            if verb == "search"
              if arg == "101"
                say "Match #101: Oldest request waiting." to player
              else
                if arg == "102"
                  say "Match #102: Second request waiting." to player
                else
                  say "No match for that ID. Check and retry." to player
                end
              end
            else
              if verb == "trail"
                say "Trail #101-1: Timber order posted." to player
                say "Trail #101-2: Direct reply on thread #101." to player
              else
                if verb == "partial_sync"
                  set sync_ready = false
                  say "Still catching up - showing what we have." to player
                else
                  if verb == "resume"
                    if not resumed_once
                      set resumed_once = true
                      say "Back to where I left off" to player
                      say resume_target to player
                    else
                      say "Already at last safe moment." to player
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end
"#;

/// Reusable game-agnostic "Errand / Notice Board" recipe (`T-111` starter recipe:
/// board object, offer/accept/return states, read-only log line out, done flag
/// checked first for 1x completion, strict ASCII <= 85 chars).
pub const ERRAND_NOTICE_BOARD_TEMPLATE: &str = r#"# Fill-in recipe (Errand / Notice Board - edit Inspector knobs):
# - Shape: board object, offer/accept/return states, log line out.
# - Reading the board or log sets 0 flags, 0 rewards, and 0 timers.
# - Accepting an errand is the only board action that sets a flag.
# - Done flag is checked first on every action; repeat turn-in is a no-op.
object ErrandNoticeBoard
  param board_title: Text = "Village Notice Board"
  param board_subtitle: Text = "Small jobs posted by neighbours."
  param empty_line: Text = "Nothing pinned today. The square is quiet."
  param all_done_line: Text = "All caught up. The board thanks you."
  param errand_title: Text = "Timber Count"
  param offer_line: Text = "OFFERED: Count three bridge timbers and report."
  param accepted_line: Text = "ACCEPTED: Check the creek bridge, then return."
  param ready_line: Text = "READY: Timbers counted. Return to turn in."
  param turn_in_line: Text = "Timber count logged. One-time reward granted."
  param repeat_done_line: Text = "Already completed. Nothing owed on repeat."
  param log_empty_line: Text = "No entries yet. Board work will fill this."
  param log_active_line: Text = "ACTIVE  Timber Count - check creek timbers."
  param log_done_line: Text = "DONE    Timber Count - three timbers logged."
  param has_offer: Bool = true
  state errand_accepted: Bool = false
  state errand_ready: Bool = false
  state errand_done: Bool = false
  state reward_claimed: Bool = false

  on interact(player)
    say board_title to player
    say board_subtitle to player
    if errand_done
      say all_done_line to player
      say log_done_line to player
    else
      if not has_offer
        say empty_line to player
      else
        if errand_ready
          say ready_line to player
          say log_active_line to player
        else
          if errand_accepted
            say accepted_line to player
            say log_active_line to player
          else
            say offer_line to player
            say log_empty_line to player
          end
        end
      end
    end
  end

  on ui_action(player, verb, arg)
    if verb == "read_log"
      if errand_done
        say log_done_line to player
      else
        if errand_accepted
          say log_active_line to player
        else
          say log_empty_line to player
        end
      end
    else
      if verb == "accept"
        if errand_done
          say repeat_done_line to player
        else
          if not has_offer
            say empty_line to player
          else
            if errand_accepted
              say accepted_line to player
            else
              set errand_accepted = true
              say accepted_line to player
              say log_active_line to player
            end
          end
        end
      else
        if verb == "field_step"
          if errand_done
            say repeat_done_line to player
          else
            if errand_accepted and not errand_ready
              set errand_ready = true
              say ready_line to player
            else
              if errand_ready
                say ready_line to player
              else
                say offer_line to player
              end
            end
          end
        else
          if verb == "turn_in"
            if errand_done
              say repeat_done_line to player
            else
              if errand_accepted and errand_ready
                set errand_done = true
                set reward_claimed = true
                say turn_in_line to player
                say log_done_line to player
              else
                if errand_accepted
                  say accepted_line to player
                else
                  say offer_line to player
                end
              end
            end
          end
        end
      end
    end
  end
end
"#;

/// Reusable game-agnostic "Practice Trial / Tactical Challenge" recipe (`T-115`:
/// prep check, two staged bouts, safe exit with full restore and 0 wager/penalty,
/// daily-once bonus without permanent lockout, read-only log line out, ASCII <= 85).
pub const PRACTICE_TRIAL_TEMPLATE: &str = r#"# Fill-in recipe (Practice Trial / Tactical Challenge - edit knobs):
# - Shape: prep check, staged bouts, safe exit, and log line out.
# - Reading the ring or log sets 0 flags, 0 rewards, and 0 timers.
# - Safety: 0 wager, 0 penalty, squad restored on win, loss, or exit.
# - Anti-farm: 1x bonus per cycle; repeat clears stay open at 0 payout.
object PracticeTrial
  param trial_title: Text = "Village Practice Ring"
  param trial_subtitle: Text = "Two staged bouts. Zero wager, safe exit."
  param prep_line: Text = "Prep first: ready squad and pack first."
  param invite_line: Text = "Practice costs nothing but focus. Begin?"
  param bout_1_line: Text = "BOUT 1 of 2: Opening stance engaged."
  param bout_2_line: Text = "BOUT 2 of 2: Final bout engaged."
  param clear_line: Text = "Trial cleared! Restored and bonus logged."
  param repeat_line: Text = "Repeat clear! Restored, 0 extra payout."
  param safe_exit_line: Text = "Safe exit: 0 penalty, squad restored."
  param log_empty_line: Text = "No trial logged yet. Practice anytime."
  param log_clear_line: Text = "LOGGED  Practice Trial - two bouts cleared."
  param prep_ready: Bool = true
  state bout_stage: Int = 0
  state daily_clear: Bool = false
  state bonus_claimed: Bool = false

  on interact(player)
    say trial_title to player
    say trial_subtitle to player
    if not prep_ready
      say prep_line to player
    else
      if bout_stage == 1
        say bout_1_line to player
      else
        if bout_stage == 2
          say bout_2_line to player
        else
          say invite_line to player
          if daily_clear
            say log_clear_line to player
          else
            say log_empty_line to player
          end
        end
      end
    end
  end

  on ui_action(player, verb, arg)
    if verb == "read_log"
      if daily_clear
        say log_clear_line to player
      else
        say log_empty_line to player
      end
    else
      if verb == "start"
        if not prep_ready
          say prep_line to player
        else
          if bout_stage == 0
            set bout_stage = 1
            say bout_1_line to player
          else
            if bout_stage == 1
              say bout_1_line to player
            else
              say bout_2_line to player
            end
          end
        end
      else
        if verb == "advance_bout"
          if bout_stage == 1
            set bout_stage = 2
            say bout_2_line to player
          else
            if bout_stage == 2
              set bout_stage = 0
              if not daily_clear
                set daily_clear = true
                set bonus_claimed = true
                say clear_line to player
                say log_clear_line to player
              else
                say repeat_line to player
                say log_clear_line to player
              end
            else
              if not prep_ready
                say prep_line to player
              else
                say invite_line to player
              end
            end
          end
        else
          if verb == "safe_exit"
            set bout_stage = 0
            say safe_exit_line to player
          else
            if verb == "new_day"
              set bout_stage = 0
              set daily_clear = false
              set bonus_claimed = false
              say invite_line to player
            end
          end
        end
      end
    end
  end
end
"#;

/// Minimal empty `.pscript` template.
pub const EMPTY_SCRIPT_TEMPLATE: &str = r#"object CustomBehavior
  on interact(player)
    say "Hello!" to player
  end
end
"#;

/// Top-level event card group rendered in **Cards** view (`When someone interacts (player)`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventCardGroup {
    /// Display title (`"When someone interacts"`).
    pub title: String,
    /// Raw trigger name (`"interact"`).
    pub trigger: String,
    /// Bound parameter list (`["player"]`).
    pub params: Vec<String>,
    /// Full handler span (`on ... end`).
    pub span: Span,
    /// Ordered child cards inside this event.
    pub cards: Vec<ScriptCard>,
}

/// Visual card node synchronized bidirectionally with `.pscript` source spans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptCard {
    /// Statement span in `.pscript` (selecting this card highlights `span` in Text view!).
    pub span: Span,
    /// Card payload.
    pub kind: ScriptCardKind,
}

/// Visual card variants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptCardKind {
    /// Editable `say "..." to <recipient>` card (`literal_span` is `Some` when the line is a direct string literal).
    Say {
        /// Current text (unquoted literal or expression preview).
        text: String,
        /// Exact span of the `"..."` literal for lossless in-place card editing (`None` when computed expression).
        literal_span: Option<Span>,
        /// Recipient expression text (`"player"`).
        recipient: String,
    },
    /// `set <state_name> = <value>` card.
    SetState {
        /// State variable name.
        name: String,
        /// New value expression summary (`"true"`).
        value_summary: String,
        /// Span of the value expression for quick toggling when boolean.
        value_span: Span,
        /// Current boolean literal if `true` / `false`.
        bool_literal: Option<bool>,
    },
    /// `if <condition> ... else ... end` card with nested `then_cards` and `else_cards`.
    If {
        /// Human-friendly condition summary (e.g. `"not greeted"`).
        condition: String,
        /// Condition span.
        cond_span: Span,
        /// Cards executed when true.
        then_cards: Vec<ScriptCard>,
        /// Cards executed when false (`Otherwise`).
        else_cards: Vec<ScriptCard>,
    },
    /// `do ns.action(...)` or `call proc(...)` card.
    ActionCall {
        /// Action or procedure target (`"patina.show_dialogue"`).
        target: String,
        /// Formatted named arguments.
        args_summary: String,
        /// `true` for `do target(...)` (an action), `false` for `call target(...)` (a
        /// procedure). Recorded when the card is built, so the card keeps it while the Cards
        /// view is stale.
        #[serde(default)]
        is_do: bool,
    },
    /// `after <delay> ticks emit <trigger>(...)` card.
    AfterTicks {
        /// Delay summary.
        delay_summary: String,
        /// Emitted signal/trigger.
        trigger: String,
    },
    /// Valid `.pscript` statement without a dedicated form widget; clicking opens its exact span in Text view.
    SourceBacked {
        /// Summary snippet.
        summary: String,
    },
}

/// Projects a parsed `ScriptFile` into visual `EventCardGroup`s for **Cards** view.
pub fn build_cards_from_ast(file: &ScriptFile, source: &str) -> Vec<EventCardGroup> {
    let mut groups = Vec::new();
    for member in &file.object.members {
        if let MemberDecl::Handler(h) = member {
            let title = if h.trigger == "interact" || h.trigger == "patina.interact" {
                "When someone interacts".to_owned()
            } else if h.trigger == "ui_action" || h.trigger == "patina.ui_action" {
                "When panel action runs".to_owned()
            } else {
                format!("When `{}` fires", h.trigger)
            };
            groups.push(EventCardGroup {
                title,
                trigger: h.trigger.clone(),
                params: h.params.iter().map(|(n, _)| n.clone()).collect(),
                span: h.span,
                cards: h.body.iter().map(|s| stmt_to_card(s, source)).collect(),
            });
        }
    }
    groups
}

fn stmt_to_card(stmt: &Stmt, source: &str) -> ScriptCard {
    let kind = match &stmt.kind {
        StmtKind::Say { text, recipient } => {
            let (txt, lit_sp) = match &text.kind {
                ExprKind::Text(s) => (s.clone(), literal_token_span(source, text)),
                _ => (expr_summary(text, source), None),
            };
            ScriptCardKind::Say {
                text: txt,
                literal_span: lit_sp,
                recipient: expr_summary(recipient, source),
            }
        }
        StmtKind::Set { name, value, .. } => {
            let bool_lit = match value.kind {
                ExprKind::Bool(b) => Some(b),
                _ => None,
            };
            ScriptCardKind::SetState {
                name: name.clone(),
                value_summary: expr_summary(value, source),
                value_span: if bool_lit.is_some() {
                    literal_token_span(source, value).unwrap_or(value.span)
                } else {
                    value.span
                },
                bool_literal: bool_lit,
            }
        }
        StmtKind::If {
            cond,
            then_branch,
            else_branch,
        } => ScriptCardKind::If {
            condition: expr_summary(cond, source),
            cond_span: cond.span,
            then_cards: then_branch
                .iter()
                .map(|s| stmt_to_card(s, source))
                .collect(),
            else_cards: else_branch
                .iter()
                .map(|s| stmt_to_card(s, source))
                .collect(),
        },
        StmtKind::Do { target, args, .. } | StmtKind::Call { target, args, .. } => {
            let parts: Vec<String> = args
                .iter()
                .map(|a| format!("{}: {}", a.name, expr_summary(&a.value, source)))
                .collect();
            ScriptCardKind::ActionCall {
                target: target.clone(),
                args_summary: parts.join(", "),
                is_do: matches!(stmt.kind, StmtKind::Do { .. }),
            }
        }
        StmtKind::AfterTicksEmit { delay, trigger, .. } => ScriptCardKind::AfterTicks {
            delay_summary: expr_summary(delay, source),
            trigger: trigger.clone(),
        },
        _ => ScriptCardKind::SourceBacked {
            summary: slice_span(source, stmt.span).trim().to_owned(),
        },
    };
    ScriptCard {
        span: stmt.span,
        kind,
    }
}

fn expr_summary(expr: &Expr, source: &str) -> String {
    match &expr.kind {
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Text(s) => format!("\"{}\"", escape_pscript_string(s)),
        ExprKind::SelfEntity => "self".to_owned(),
        ExprKind::Ident(s) => s.clone(),
        ExprKind::Unary {
            op: UnaryOp::Not,
            expr: inner,
        } => format!("not {}", expr_summary(inner, source)),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => format!("-{}", expr_summary(inner, source)),
        ExprKind::Binary { op, lhs, rhs } => {
            let sym = match op {
                BinOp::Or => "or",
                BinOp::And => "and",
                BinOp::Eq => "==",
                BinOp::Ne => "!=",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Rem => "%",
            };
            format!(
                "{} {sym} {}",
                expr_summary(lhs, source),
                expr_summary(rhs, source)
            )
        }
        _ => slice_span(source, expr.span).to_owned(),
    }
}

/// Caption of a [`ScriptCardKind::ActionCall`] card in Studio's Cards view, or `None` for any
/// other card.
///
/// A `do` of an action registered in `registry` shows the action's Studio label
/// ([`crate::ActionDescriptor::label`]) and its arguments, for example
/// `Shake the camera · to: player, preset: "tremor"`. A procedure `call` (procs and actions have
/// separate namespaces), or an action the registry does not know, keeps the generic
/// `Action · target(args)`. The caption comes from the card alone (its `is_do` is recorded when
/// the cards are built), so a stale card, shown while the draft does not parse, keeps it. The
/// card stays display-only: this changes its text, not what it can edit.
pub fn action_card_caption(registry: &BehaviorRegistry, card: &ScriptCard) -> Option<String> {
    let ScriptCardKind::ActionCall {
        target,
        args_summary,
        is_do,
    } = &card.kind
    else {
        return None;
    };
    Some(match registry.action(target) {
        Some(action) if *is_do && args_summary.is_empty() => action.label.clone(),
        Some(action) if *is_do => format!("{} · {args_summary}", action.label),
        _ => format!("Action · {target}({args_summary})"),
    })
}

fn slice_span(source: &str, span: Span) -> &str {
    source.get(span.range()).unwrap_or_default()
}

/// Escapes raw UTF-8 text into a `.pscript` string body (without outer quotes).
pub fn escape_pscript_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Applies a targeted **Say** card text edit directly onto `literal_span` in `source`,
/// preserving 100% of `# comments`, indentation, and unrelated statements!
pub fn apply_card_say_edit(source: &str, literal_span: Span, new_unquoted_text: &str) -> String {
    if source.get(literal_span.range()).is_none() {
        return source.to_owned();
    }
    let quoted = format!("\"{}\"", escape_pscript_string(new_unquoted_text));
    let mut out = String::with_capacity(source.len() + quoted.len());
    out.push_str(&source[..crate::types::offset(literal_span.start)]);
    out.push_str(&quoted);
    out.push_str(&source[crate::types::offset(literal_span.end)..]);
    out
}

/// Applies a targeted boolean toggle (`true` <-> `false`) on a `SetState` card's `value_span`.
pub fn apply_card_bool_toggle(source: &str, value_span: Span, new_val: bool) -> String {
    if source.get(value_span.range()).is_none() {
        return source.to_owned();
    }
    let rep = if new_val { "true" } else { "false" };
    let mut out = String::with_capacity(source.len() + 5);
    out.push_str(&source[..crate::types::offset(value_span.start)]);
    out.push_str(rep);
    out.push_str(&source[crate::types::offset(value_span.end)..]);
    out
}

fn indentation_at(source: &str, pos: usize) -> &str {
    let line = source[..pos].rsplit('\n').next().unwrap_or_default();
    // The first line after a leading byte order mark, which is not part of the script.
    let line = if line.len() == pos {
        line.strip_prefix('\u{feff}').unwrap_or(line)
    } else {
        line
    };
    &line[..line.len() - line.trim_start_matches([' ', '\t']).len()]
}

/// Appends a Say statement using the interaction's bound recipient and the handler's layout.
pub fn append_say_card_to_handler(source: &str, handler_span: Span, line_text: &str) -> String {
    let (Some(file), _) = parse_pscript(source) else {
        return source.to_owned();
    };
    let Some(handler) = file.object.members.iter().find_map(|member| match member {
        MemberDecl::Handler(h)
            if h.span.start == handler_span.start && h.span.end == handler_span.end =>
        {
            Some(h)
        }
        _ => None,
    }) else {
        return source.to_owned();
    };
    let Some(before_end) = source
        .get(..crate::types::offset(handler.span.end))
        .and_then(|text| text.strip_suffix("end"))
    else {
        return source.to_owned();
    };
    let line_start = before_end.rfind('\n').map_or(0, |at| at + 1);
    if !before_end[line_start..]
        .trim_matches([' ', '\t'])
        .is_empty()
    {
        return source.to_owned();
    }

    let recipient = match handler.trigger.as_str() {
        "interact" | "patina.interact" | "enter_zone" | "patina.enter_zone" => {
            let Some((name, _)) = handler.params.first() else {
                return source.to_owned();
            };
            name.as_str()
        }
        _ => "player",
    };
    let indent = if let Some(stmt) = handler.body.first() {
        indentation_at(source, crate::types::offset(stmt.span.start)).to_owned()
    } else {
        let header_indent = indentation_at(source, crate::types::offset(handler.span.start));
        let object_indent = indentation_at(source, crate::types::offset(file.object.span.start));
        let unit = header_indent
            .strip_prefix(object_indent)
            .filter(|s| !s.is_empty())
            .unwrap_or("  ");
        format!("{header_indent}{unit}")
    };
    let newline = if source[..line_start].ends_with("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let statement = format!(
        "{indent}say \"{}\" to {recipient}{newline}",
        escape_pscript_string(line_text)
    );
    let mut out = source.to_owned();
    out.insert_str(line_start, &statement);
    out
}
