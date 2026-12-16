"""Run a test command, preserving its status and annotating the failing test."""
import argparse
import codecs
import collections
import io
import os
import re
import selectors
import signal
import subprocess
import sys
import time

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Every failing test is named ahead of the detail lines, up to this many; beyond it the
# annotation counts the rest so a run with many failures still says how many there were.
MAX_NAMES = 60
# GitHub shows at most ten error annotations per step: the summary, then this many failing
# tests' own output (the `---- name stdout ----` block libtest prints), each cut to a few lines.
MAX_BLOCKS = 9
BLOCK_LINES = 12
STDOUT_BLOCK = re.compile(r"^---- (.+) stdout ----$")
TIMEOUT_LINE_CHARS = 400
# Python retries interrupted system calls. Check for cancellation even when
# there are no bytes to read or the child has closed its output and is exiting.
CANCEL_POLL_SECONDS = 0.2


def annotate(title, message):
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    title = title.replace("%", "%25").replace(",", "%2C").replace(":", "%3A")
    print(f"::error title={title}::{escaped}", flush=True)


class TestTimeout(Exception):
    pass


def timed_lines(child, limits, cancelled):
    # A buffered readline can block forever on a partial line. Count every byte
    # as progress, retaining the normal text stream's UTF-8 and newline handling.
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), True)
    start = last = time.monotonic()
    partial = io.StringIO()
    with selectors.DefaultSelector() as selector:
        selector.register(child.stdout, selectors.EVENT_READ)
        while True:
            if cancelled():
                return
            deadline, reason = min(
                (last + limits.idle_seconds, f"idle for {limits.idle_seconds}s"),
                (start + limits.total_seconds, f"total runtime reached {limits.total_seconds}s"),
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if partial.tell():
                    # Don't assemble a potentially huge unfinished line at timeout.
                    partial.seek(max(0, partial.tell() - TIMEOUT_LINE_CHARS))
                    yield partial.read() + "\n"
                raise TestTimeout(reason)
            if not selector.select(min(remaining, CANCEL_POLL_SECONDS)):
                continue
            data = os.read(child.stdout.fileno(), 65536)
            last = time.monotonic()
            # Avoid copying the entire unfinished line on every read.
            lines = decoder.decode(data, final=not data).split("\n")
            for line in lines[:-1]:
                yield partial.getvalue() + line + "\n"
                partial.seek(0)
                partial.truncate()
            partial.write(lines[-1])
            if not data:
                break
    if partial.tell():
        yield partial.getvalue()
    # EOF can precede exit. Conversely, a descendant can hold the pipe open
    # after cargo exits, so don't reap the group leader until we see EOF.
    # Give a process that closed its output just before the deadline one
    # extra second to report its real exit status. Never reset this on a poll.
    exit_deadline = deadline + 1
    while not cancelled():
        remaining = exit_deadline - time.monotonic()
        try:
            child.wait(timeout=max(0, min(remaining, CANCEL_POLL_SECONDS)))
            return
        except subprocess.TimeoutExpired:
            if time.monotonic() >= exit_deadline:
                if partial.tell():
                    print()
                raise TestTimeout(reason) from None


def stop_group(child):
    # Keep the leader unreaped through the grace period. Descendants may
    # ignore TERM even when cargo exits immediately.
    try:
        os.killpg(child.pid, signal.SIGTERM)
        time.sleep(1)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print("Test process did not exit after SIGKILL", file=sys.stderr)


def run(argv, limits=None, cancelled=None):
    tail = collections.deque(maxlen=10)
    slow = collections.deque(maxlen=10)
    binary = ""
    failures = collections.deque(maxlen=12)
    names, failed = [], 0
    detail = 0
    blocks, block = [], None
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace",
                             start_new_session=limits is not None)
    try:
        output = timed_lines(child, limits, cancelled) if limits else child.stdout
        for line in output:
            print(line, end="", flush=True)
            clean = ANSI.sub("", line).strip()
            if not clean:
                continue
            tail.append(clean)
            if limits:
                if clean.startswith("Running "):
                    binary = clean
                    slow.clear()
                if "running for over 60 seconds" in clean:
                    slow.append(clean)
            start = STDOUT_BLOCK.match(clean)
            if start:
                block = [start.group(1)] if len(blocks) < MAX_BLOCKS else None
                if block is not None:
                    blocks.append(block)
            elif clean == "failures:" or clean.startswith("test result:"):
                block = None
            elif block is not None and len(block) <= BLOCK_LINES:
                block.append(clean)
            if "panicked at" in clean or clean.startswith(("error:", "error[", "fatal error")):
                detail = 4
            if clean.endswith(" ... FAILED"):
                failed += 1
                if len(names) < MAX_NAMES:
                    names.append(clean)
            if detail or clean.endswith(" ... FAILED"):
                failures.append(clean)
                detail = max(0, detail - 1)
        status = child.returncode if limits else child.wait()
    except TestTimeout as error:
        context = [line for line in (binary, *slow) if line and line not in tail]
        message = [str(error), *context, *tail]
        annotate("Rust tests timed out", "\n".join(line[:TIMEOUT_LINE_CHARS] for line in message))
        return 124
    finally:
        if limits and child.returncode is None:
            stop_group(child)
        child.stdout.close()
    if status and os.environ.get("GITHUB_ACTIONS") == "true":
        if failed > len(names):
            names.append(f"... and {failed - len(names)} more failing tests")
        message = "\n".join(names + ["\n".join(failures or tail)[:3000]])
        annotate("Rust tests failed", message)
        for name, *lines in blocks:
            annotate(f"Failed: {name}", "\n".join(lines)[:2000])
    return status


def run_timed(limits):
    # Raising inside Popen, wait or stop_group can strand the isolated process
    # group. Record the first signal and let run's finally block clean up.
    received = None

    def cancel(signum, _frame):
        nonlocal received
        if received is None:
            received = signum

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        status = run(limits.command, limits, lambda: received is not None)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 128 + received if received is not None else status


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] in ("--idle-seconds", "--total-seconds"):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--idle-seconds", type=int, required=True)
        parser.add_argument("--total-seconds", type=int, required=True)
        parser.add_argument("command", nargs=argparse.REMAINDER)
        args = parser.parse_args()
        if os.name != "posix" or not args.command or min(args.idle_seconds, args.total_seconds) < 1:
            parser.error("timeouts require POSIX, positive limits and a command")
        sys.exit(run_timed(args))
    sys.exit(run(sys.argv[1:]))
