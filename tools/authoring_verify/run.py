"""List recipes or build playable projects and check each ending through a real MCP process."""
import argparse
import json
import os
import sys
from pathlib import Path

from art import compare_art, place_and_check, stage
from client import Studio, require
from play import break_and_repair, export_game, play, record, same_result

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "tools/distribution/recipes"


def catalog():
    games = {}
    for file in sorted(RECIPES.glob("*/recipe.json")):
        game = json.loads(file.read_text(encoding="utf-8"))
        require(game["id"] == file.parent.name, f"wrong directory for {file}")
        games[game["id"]] = game
    return games


def build(args, recipe):
    name = recipe["id"]
    folder = RECIPES / name
    project = args.out / name
    evidence = args.out / "proof" / name
    evidence.mkdir(parents=True, exist_ok=False)
    print(f"Creating {recipe['title']} in {project}", flush=True)
    with Studio(args.mcp, project) as client:
        client.create(recipe["project"])
        docs = client.call("docs_search", {"query": "recipe_" + name, "kind": "skill",
                                           "expected_build": client.build})
        entry, = docs["matches"]
        require(entry["title"] == recipe["title"] and entry["systems"] == recipe["systems"],
                "SDK and MCP example catalogues differ")
        token = stage(client, evidence) if name == "inventory" else None
        for script in recipe["scripts"]:
            client.script(script, (folder / script).read_text(encoding="utf-8"))
        if "map_builder" in recipe:
            # Use the SDK's map commands, never copy an already built project.
            require(recipe["map_builder"] == "tools/export_verify/crossing.py#map_transactions",
                    f"Unknown map builder for {name}. Check the recipe against this SDK.")
            sys.path.insert(0, str(ROOT / "tools"))
            try:
                from export_verify.crossing import map_transactions
            finally:
                sys.path.pop(0)
            for tx in map_transactions():
                client.transaction(tx)
        for tx in recipe["transactions"]:
            client.transaction(tx)
        client.save()
        if token:
            anchor = place_and_check(client, recipe["journeys"][0], token, args.backend, evidence)
        runs = [play(client, goal, args.backend, evidence, args.limit_us)
                for goal in recipe["journeys"]]
        if token:
            compare_art(evidence, anchor, recipe["journeys"][0]["id"] + ".png")
            break_and_repair(client, recipe["journeys"][0], runs[0], evidence, args.backend)

    with Studio(args.mcp, project) as reopened:
        proof = {}
        for goal, first in zip(recipe["journeys"], runs, strict=True):
            replay = reopened.call("playtest_bot_run", {"journey": goal["journey"],
                                                        "expected_revision": reopened.revision()})
            same_result(first, replay)
            proof[goal["id"]] = replay["prefix_digest"]
        record(evidence / "reopened.json", proof)
        if args.export:
            steps = recipe["journeys"][0]["journey"]["steps"]
            first_line = next(s["dialogue"] for s in steps if "dialogue" in s)
            export_game(reopened, evidence, name, first_line)
    print("  Reopened and reproduced all checkpoints. " + recipe["controls"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List matching recipes without launching Studio")
    parser.add_argument("--system", help="Show recipes for one system")
    parser.add_argument("--recipe", help="Choose one recipe by ID")
    parser.add_argument("--mcp", type=Path, help="Path to patina-mcp beside a matching patina-studio")
    parser.add_argument("--out", type=Path, help="New directory for projects and proof")
    parser.add_argument("--backend", choices=["vulkan", "gl", "dx12", "metal"], help="Required GPU backend")
    parser.add_argument("--limit-us", type=int, default=16667, help="Maximum CPU time per Play step")
    parser.add_argument("--export", action="store_true", help="Verify web and native exports too")
    args = parser.parse_args()
    games = [g for g in catalog().values()
             if (not args.recipe or g["id"] == args.recipe)
             and (not args.system or args.system in g["systems"])]
    if not games:
        parser.error("No matching recipes. Run with --list.")
    if args.list:
        for game in games:
            print(game["id"], game["title"], ", ".join(game["systems"]), sep=" | ")
        return
    if not (args.out and args.backend and args.mcp and args.mcp.is_file()):
        parser.error("For a run, supply --out, --backend and an existing --mcp executable")
    if args.out.exists():
        parser.error("--out must be a new directory")
    os.environ["WGPU_BACKEND"] = args.backend
    args.out = args.out.resolve()
    for game in games:
        build(args, game)


if __name__ == "__main__":
    main()
