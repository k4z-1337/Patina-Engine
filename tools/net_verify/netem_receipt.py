"""Validate captured net_soak JSON records without reading the host or running commands."""
from bisect import bisect_right


BOTS = 12
ROUNDS = 3
DEADLINE_MS = 10_000
GROUP = "X25519MLKEM768"
WELCOME = "soak_welcome"
STATE = "soak_first_state"
TRANSPORT = "soak_transport"


def unsigned(value):
    return type(value) is int and 0 <= value < 2**64


def check_totals(summary, errors):
    overall = summary.get("overall")
    counts = overall.get("quic") if isinstance(overall, dict) else None
    roster = dict(duration_secs=10_800, quic_bots=BOTS, ws_bots=0, bots_welcomed_at_end=BOTS)
    # Failed attempts during the blackout can add disconnects. Count successful
    # admissions and explicit rejections independently of those retries.
    admissions = dict(welcomes=BOTS * (ROUNDS + 1), resumed_same_player=BOTS * ROUNDS,
                      resumed_new_player=0, rejects=0)
    for record, expected in ((summary, roster), (counts, admissions)):
        for key, value in expected.items():
            actual = record.get(key) if isinstance(record, dict) else None
            if not unsigned(actual) or actual != value:
                errors.append(f"soak_summary {key} expected {value}, got {actual!r}")


def summarize(events, outages):
    """Measure recovery from the first restore command to supervisor observation.

    The bot clock has a different origin. Use it only for ordering and identifying
    connection attempts. A transport report may precede or follow first state.
    """
    errors = []
    result = dict(ok=False, errors=errors, initial=[], outages=[], deadline_ms=DEADLINE_MS)
    if len(outages) != ROUNDS:
        errors.append(f"expected {ROUNDS} outage windows, got {len(outages)}")
        return result
    starts = []
    previous_end = 0
    for index, outage in enumerate(outages, 1):
        if not isinstance(outage, dict) or not all(
            unsigned(outage.get(k)) for k in ("start_ms", "restore_start_ms", "restore_end_ms")
        ):
            errors.append(f"outage {index} missing or invalid supervisor times")
            return result
        start, restore, end = (outage[k] for k in ("start_ms", "restore_start_ms", "restore_end_ms"))
        if not previous_end < start <= restore <= end:
            errors.append(f"outage {index} unordered or overlapping supervisor times")
            return result
        if restore - start < 14_900:
            errors.append(f"outage {index} too short ({restore - start} ms)")
        starts.append(start)
        previous_end = end
        result["outages"].append(dict(start_ms=start, restore_start_ms=restore,
                                      restore_end_ms=end, bots=[]))

    # Bucket by actual cuts. A missing welcome cannot shift the next round
    # forward or allow a second connection to supply its missing state.
    matches = {}
    previous_observed = previous_now = 0
    summary = None
    for n, event in enumerate(events, 1):
        if not isinstance(event, dict):
            errors.append(f"record {n} is not an object")
            continue
        if summary is not None:
            errors.append(f"record {n} follows soak_summary")
        name = event.get("event")
        if name == "soak_summary":
            summary = event
            continue
        if name == "soak_interval":
            continue
        if name not in (WELCOME, STATE, TRANSPORT):
            errors.append(f"record {n} unexpected event {name!r}")
            continue
        bot = event.get("bot")
        observed = event.get("observed_ms")
        if not unsigned(bot) or not 1 <= bot <= BOTS or not unsigned(observed):
            errors.append(f"record {n} invalid bot or observed_ms")
            continue
        epoch = bisect_right(starts, observed)
        where = f"epoch {epoch} bot {bot} {name}"
        if observed < previous_observed:
            errors.append(f"{where} supervisor clock went backwards")
        previous_observed = observed
        if epoch and observed < outages[epoch - 1]["restore_start_ms"]:
            errors.append(f"{where} observed before restoration")
        now, started, elapsed = (event.get(k) for k in
                                 ("now_ms", "connect_started_ms", "since_connect_ms"))
        if not all(map(unsigned, (now, started, elapsed))) or now - started != elapsed:
            errors.append(f"{where} invalid connection timing")
        elif now < previous_now:
            errors.append(f"{where} bot clock went backwards")
        else:
            previous_now = now
        if event.get("transport") != "quic":
            errors.append(f"{where} expected quic")
        group = event.get("negotiated_group")
        if (name == TRANSPORT or group is not None) and group != GROUP:
            errors.append(f"{where} expected {GROUP}, got {group!r}")
        bundle = matches.setdefault((epoch, bot), {})
        if name in bundle:
            errors.append(f"{where} duplicate")
        else:
            bundle[name] = event
    if summary is None:
        errors.append("missing soak_summary")
    else:
        check_totals(summary, errors)

    players = set()
    for bot in range(1, BOTS + 1):
        player = None
        last_tick = last_connect = -1
        for epoch in range(ROUNDS + 1):
            where = f"epoch {epoch} bot {bot}"
            bundle = matches.get((epoch, bot), {})
            for name in (WELCOME, STATE, TRANSPORT):
                if name not in bundle:
                    errors.append(f"{where} missing {name}")
            if bundle and next(iter(bundle)) != WELCOME:
                errors.append(f"{where} evidence before welcome")
            welcome = bundle.get(WELCOME, {})
            state = bundle.get(STATE, {})
            proof = bundle.get(TRANSPORT, {})
            if epoch == 0:
                player = welcome.get("player")
                if not unsigned(player) or player in players:
                    errors.append(f"{where} missing or duplicate initial player")
                else:
                    players.add(player)
            if welcome and welcome.get("resumed") is not (epoch != 0):
                errors.append(f"{where} wrong resume flag")
            started = welcome.get("connect_started_ms")
            if unsigned(started):
                if started <= last_connect:
                    errors.append(f"{where} reused connection")
                last_connect = started
            for name, record in bundle.items():
                if not unsigned(record.get("player")) or record["player"] != player:
                    errors.append(f"{where} {name} changed player")
                if record.get("connect_started_ms") != started:
                    errors.append(f"{where} {name} belongs to another connection")
            tick = state.get("tick")
            if state:
                if not unsigned(tick) or tick <= last_tick:
                    errors.append(f"{where} first state tick did not advance")
                else:
                    last_tick = tick
            for key in ("datagrams_sent", "datagrams_received"):
                if proof and (not unsigned(proof.get(key)) or proof[key] == 0):
                    errors.append(f"{where} missing positive {key}")

            row = dict(bot=bot, player=welcome.get("player"), tick=tick, connect_started_ms=started,
                       negotiated_group=proof.get("negotiated_group"),
                       datagrams_sent=proof.get("datagrams_sent"),
                       datagrams_received=proof.get("datagrams_received"))
            origin = outages[epoch - 1]["restore_start_ms"] if epoch else 0
            for key, record in (("welcome_ms", welcome), ("state_ms", state)):
                delay = record["observed_ms"] - origin if record else None
                row[key] = delay
                if epoch and delay is not None and delay > DEADLINE_MS:
                    errors.append(f"{where} {key} {delay} exceeds {DEADLINE_MS} ms")
            rows = result["outages"][epoch - 1]["bots"] if epoch else result["initial"]
            rows.append(row)
    result["ok"] = not errors
    return result
