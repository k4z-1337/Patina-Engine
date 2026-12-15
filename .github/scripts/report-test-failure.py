"""Run a test command, preserving its status and annotating the failing test."""
import collections
import os
import re
import subprocess
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Every failing test is named ahead of the detail lines, up to this many; beyond it the
# annotation counts the rest so a run with many failures still says how many there were.
MAX_NAMES = 60


def run(argv):
    tail = collections.deque(maxlen=10)
    failures = collections.deque(maxlen=12)
    names, failed = [], 0
    detail = 0
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            clean = ANSI.sub("", line).strip()
            if not clean:
                continue
            tail.append(clean)
            if "panicked at" in clean or clean.startswith(("error:", "error[", "fatal error")):
                detail = 4
            if clean.endswith(" ... FAILED"):
                failed += 1
                if len(names) < MAX_NAMES:
                    names.append(clean)
            if detail or clean.endswith(" ... FAILED"):
                failures.append(clean)
                detail = max(0, detail - 1)
        status = child.wait()
    if status and os.environ.get("GITHUB_ACTIONS") == "true":
        if failed > len(names):
            names.append(f"... and {failed - len(names)} more failing tests")
        message = "\n".join(names + ["\n".join(failures or tail)[:3000]])
        escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title=Rust tests failed::{escaped}", flush=True)
    return status


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(run(sys.argv[1:]))
