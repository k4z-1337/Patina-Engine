"""Drive the running Linux Harbor game as a separate AT-SPI client."""

import json
import os
import re
import subprocess
import sys
import threading
import time

import dbus

BUS = "org.a11y.Bus"
ACCESS = "org.a11y.atspi.Accessible"
ACTION = "org.a11y.atspi.Action"
REGISTRY = ("org.a11y.atspi.Registry", "/org/a11y/atspi/accessible/root")
PROPS = "org.freedesktop.DBus.Properties"
# AT-SPI Role enum in the wire protocol.
BUTTON, STATUS, TEXT, ENTRY = 43, 54, 61, 79
# engine_render logs each device's adapter: `engine_render adapter: NAME (BACKEND, TYPE)`
# (crates/engine_render/src/gpu.rs). NAME can hold parentheses itself.
ADAPTER = re.compile(r"engine_render adapter: (?P<name>.*) \((?P<backend>\w+), (?P<kind>\w+)\)\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def tee_adapters(stream, adapters):
    """Copy the game's stderr to ours unchanged and keep every renderer adapter it logs."""
    for line in stream:
        sys.stderr.write(line)
        sys.stderr.flush()
        if found := ADAPTER.search(ANSI.sub("", line)):
            adapters.append(found.groupdict())


def check_adapter(adapters):
    """Fail closed when CI asks for a GPU: Harbor must have logged an adapter on that backend."""
    raw = os.environ.get("PATINA_EXPECT_GPU_BACKEND")
    expected = (raw or "").strip()
    if raw is not None and not expected:
        # A set variable always names a backend; a blank one would pass on any driver.
        raise RuntimeError(
            f"PATINA_EXPECT_GPU_BACKEND is set but blank ({raw!r}); name vulkan or gl, or unset it")
    gpu_tests = os.environ.get("ENGINE_GPU_TESTS", "")
    required = bool(expected) or gpu_tests == "1" or gpu_tests.lower() == "true"
    if not adapters:
        if required:
            raise RuntimeError(
                "Harbor logged no 'engine_render adapter:' line, but "
                f"PATINA_EXPECT_GPU_BACKEND={expected!r} ENGINE_GPU_TESTS={gpu_tests!r} require a GPU; "
                "check that a Vulkan ICD (VK_ICD_FILENAMES) is installed and the renderer started")
        print("skipped: no GPU adapter", file=sys.stderr, flush=True)
        return
    for adapter in adapters:
        if expected and adapter["backend"].lower() != expected.lower():
            raise RuntimeError(
                f"PATINA_EXPECT_GPU_BACKEND={expected!r} but Harbor's renderer chose "
                f"{adapter['backend']} ({adapter['name']}, {adapter['kind']}); "
                f"set WGPU_BACKEND={expected}"
                + (" and point VK_ICD_FILENAMES at lavapipe" if expected.lower() == "vulkan" else ""))


def game_env():
    """The inherited environment; a quieter RUST_LOG still keeps the adapter line."""
    env = dict(os.environ)
    if "RUST_LOG" in env:
        # An empty filter means error-only to env_logger, which would hide the adapter line.
        env["RUST_LOG"] = ",".join(filter(None, [env["RUST_LOG"], "engine_render::gpu=info"]))
    return env


def press(obj, name):
    # Not `assert`: `python3 -O` would drop the action itself.
    if not obj.DoAction(0, dbus_interface=ACTION):
        raise RuntimeError(f"AT-SPI DoAction(0) on {name!r} returned false")


def walk(bus):
    found = {}
    todo = [REGISTRY]
    seen = set()
    while todo:
        ref = tuple(map(str, todo.pop()))
        if ref in seen or not ref[0]:
            continue
        seen.add(ref)
        obj = bus.get_object(*ref, introspect=False)
        try:
            props = dbus.Interface(obj, PROPS)
            name = str(props.Get(ACCESS, "Name"))
            role = int(obj.GetRole(dbus_interface=ACCESS))
            if name:
                found[(name, role)] = obj
            todo.extend(obj.GetChildren(dbus_interface=ACCESS))
        except dbus.DBusException:
            # Objects can disappear when the retained menu installs its next page.
            continue
    return found


def run(executable):
    session = dbus.SessionBus()
    service = session.get_object(BUS, "/org/a11y/bus")
    service.Set("org.a11y.Status", "IsEnabled", dbus.Boolean(True), dbus_interface=PROPS)
    service.Set("org.a11y.Status", "ScreenReaderEnabled", dbus.Boolean(True), dbus_interface=PROPS)
    address = str(service.GetAddress(dbus_interface=BUS))
    bus = dbus.bus.BusConnection(address)
    adapters = []
    with subprocess.Popen([executable], stderr=subprocess.PIPE, text=True, errors="replace", env=game_env()) as game:
        reader = threading.Thread(target=tee_adapters, args=(game.stderr, adapters), daemon=True)
        reader.start()
        try:
            def wait_for(name, roles):
                deadline = time.monotonic() + 25
                while time.monotonic() < deadline:
                    if game.poll() is not None:
                        raise RuntimeError(f"Harbor exited with {game.returncode}")
                    tree = walk(bus)
                    for role in roles:
                        if obj := tree.get((name, role)):
                            return role, obj
                    time.sleep(0.1)
                raise RuntimeError(f"Missing {name!r} in the native tree {sorted(tree)}")

            field_role, _ = wait_for("Sailor name", [ENTRY, TEXT])
            button_role, button = wait_for("Speak to the ferryman", [BUTTON])
            press(button, "Speak to the ferryman")
            _, back = wait_for("Return to office", [BUTTON])
            captions = ["Harbor bell: Two bells ring.", "Ferryman: The tide is turning."]
            for name in captions:
                wait_for(name, [STATUS])
            press(back, "Return to office")
            wait_for("Sailor name", [ENTRY, TEXT])
            result = {"textbox": field_role, "button": button_role, "captions": captions}
        finally:
            game.terminate()
            try:
                game.wait(timeout=3)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()
            # Harbor has exited, so its stderr is at EOF: drain it before Popen closes the pipe.
            reader.join(timeout=5)
    check_adapter(adapters)
    print(json.dumps(result))


if __name__ == "__main__":
    run(sys.argv[1])
