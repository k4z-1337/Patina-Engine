"""Small synchronous MCP client for the authoring examples. Uses only the public stdio protocol."""
import base64
import itertools
import json
from pathlib import Path
import struct
import subprocess


class CheckError(RuntimeError):
    """A failed example or an unexpected reply, even with Python assertions disabled."""


def require(condition, message):
    if not condition:
        raise CheckError(message)


class Studio:
    def __init__(self, executable, project):
        self.project = Path(project).resolve()
        self.command = [str(Path(executable).resolve()), "--stdio", "--project",
                        str(self.project), "--write", "--execute"]
        self.ids = itertools.count(1)

    def __enter__(self):
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", cwd=self.project.parent)
        try:
            hello = self.rpc("initialize", {
                "protocolVersion": "2025-11-25",
                "clientInfo": {"name": "patina-authoring-checks", "version": "1"},
                "capabilities": {},
            })
            self.build = hello["capabilities"]["experimental"]["patina"]["build"]
            self.send({"method": "notifications/initialized"})
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            self.proc.stdin.close()
            rc = self.proc.wait(timeout=10)
            require(rc == 0, f"patina-mcp exited with status {rc}")
        finally:
            self.proc.stdout.close()

    def __exit__(self, *exc):
        self.close()

    def send(self, message):
        print(json.dumps({"jsonrpc": "2.0", **message}, separators=(",", ":"), allow_nan=False),
              file=self.proc.stdin, flush=True)

    def rpc(self, method, params):
        serial = next(self.ids)
        self.send({"id": serial, "method": method, "params": params})
        while True:
            line = self.proc.stdout.readline()
            require(line, f"patina-mcp closed during {method}")
            reply = json.loads(line)
            if "id" not in reply and reply.get("method") == "notifications/tools/list_changed":
                continue
            require(reply.get("id") == serial, f"unexpected reply to {method}")
            require("error" not in reply, f"{method} refused: {reply.get('error')}")
            return reply["result"]

    def tools(self):
        page = self.rpc("tools/list", {})
        require("nextCursor" not in page, "workflow catalogue exceeded one page")
        return [tool["name"] for tool in page["tools"]]

    def call(self, name, args=None, *, failure=None, png=None):
        reply = self.rpc("tools/call", {"name": name, "arguments": args or {}})
        data = reply["structuredContent"]
        if reply["isError"] != (failure is not None) or (failure and data["code"] != failure):
            raise CheckError(f"{name} expected {failure or 'success'}, got {str(data)[:1500]}")
        if png is not None:
            block, image = reply["content"]
            require(json.loads(block["text"]) == data, f"{name} inconsistent image metadata")
            require((image["type"], image["mimeType"]) == ("image", "image/png"), name)
            pixels = base64.b64decode(image["data"], validate=True)
            require(pixels[:8] == b"\x89PNG\r\n\x1a\n" and len(pixels) <= 1024*1024,
                    f"{name} returned an invalid or oversized image")
            dims = ([data["width"], data["height"]] if "width" in data else
                    data["art_review"]["contact_sheet"]["size"])
            require(list(struct.unpack_from(">II", pixels, 16)) == dims, "PNG size disagrees")
            png.write_bytes(pixels)
        return data

    def revision(self):
        return self.call("session_info")["revision"]

    def preview_apply(self, name, args):
        preview = self.call(name, {**args, "dry_run": True})
        result = self.call(name, {**args, "dry_run": False})
        return preview, result

    def discover(self):
        names = self.tools()
        require(len(names) == 10 and "tool_search" in names, f"unexpected workflow page {names}")
        for name in ("script_edit", "scene_export", "undo", "sprite_import_stage"):
            tools = self.call("tool_search", {"name": name})["matches"]
            require(len(tools) == 1 and tools[0]["name"] == name, f"missing specialist {name}")
        help_page = self.call("docs_search", {"query": "transaction_apply",
                                              "expected_build": self.build})
        require(help_page["matches"], "the matching manual has no transaction help")

    def create(self, project):
        require("project_create" in self.tools(), "expected a new, empty project directory")
        preview, draft = self.preview_apply("project_create",
                                            {"project": project, "expected_revision": "0"})
        require(preview["dry_run"], "creation preview")
        saved = self.call("project_history", {"operation": "persist",
                                               "expected_revision": draft["revision"]})
        require(saved["scene"] == "scenes/main.scene.json", "unexpected first map")
        self.discover()

    def script(self, path, source):
        _, created = self.preview_apply("project_file_edit", {
            "op": "create", "path": path, "expected_revision": self.revision(),
        })
        require(created["path"] == path, f"unexpected script path {created}")
        before = self.call("script_read", {"path": path})
        _, written = self.preview_apply("script_edit", {
            "path": path, "op": "text", "text": source,
            "expected_revision": before["draft"]["revision"],
        })
        self.preview_apply("script_edit", {"path": path, "op": "save",
                                           "expected_revision": written["revision"]})
        require(self.call("script_read", {"path": path})["text"] == source, f"script save {path}")

    def transaction(self, tx):
        # A flood fill can paint an entire map, larger than the bounded per-cell diff.
        diff = all(edit["op"] != "tile.fill" for edit in tx["edits"])
        args = {**tx, "expected_revision": self.revision(),
                "review": {"diff": diff, "require_valid": True}}
        plan, result = self.preview_apply("transaction_apply", args)
        require(plan["revision"] == args["expected_revision"], "preview published an edit")
        if diff:
            require(plan["review"]["diff"] == result["review"]["diff"], "review did not match")
        return result

    def save(self):
        return self.call("scene_save", {"expected_revision": self.revision()})
