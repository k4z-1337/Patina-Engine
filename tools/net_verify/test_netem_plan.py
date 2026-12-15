"""Unprivileged checks for the netem planner. All network state is synthetic."""
from contextlib import ExitStack
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch


LINKS = [
    ["patina-a", "pa0", "10.99.0.1/24"],
    ["patina-b", "pb0", "10.99.0.2/24"],
]
OUTAGE = "sudo -n tc -n patina-a qdisc replace dev pa0 root netem limit 10000 loss 100%".split()


def guarded_cli():
    """Enter the real CLI in an isolated Python process with side effects blocked."""
    blocked = (
        "subprocess.run", "subprocess.Popen", "os.system", "os.popen", "shutil.which",
        "socket.socket", "socket.getaddrinfo", "time.sleep", "os.geteuid",
        "builtins.open", "io.open", "os.open", "os.mkdir", "os.unlink", "os.replace",
        "os.listdir", "os.scandir", "pathlib.Path.exists",
    )
    with ExitStack() as stack:
        guards = [
            stack.enter_context(patch(name, side_effect=AssertionError(name), create=True))
            for name in blocked
        ]
        try:
            runpy.run_path("netem_plan.py", run_name="__main__")
        finally:
            # A caught probe error must fail the test too.
            for guard in guards:
                guard.assert_not_called()


class DryRun(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-c", "from test_netem_plan import guarded_cli; guarded_cli()",
             *args],
            cwd=Path(__file__).parent, capture_output=True, text=True, timeout=10, check=False,
        )

    def test_default_and_explicit_dry_run_are_identical_and_side_effect_free(self):
        plans = []
        for args in ((), ("--dry-run",)):
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            plans.append(json.loads(result.stdout))
        self.assertEqual(plans[0], plans[1])
        plan = plans[0]
        self.assertIs(plan["execute"], False)
        self.assertEqual(plan["links"], LINKS)
        self.assertEqual(plan["rounds"], 3)
        self.assertEqual(plan["duration_secs"], 10_800)
        profiles = plan["profiles"]
        self.assertEqual(len(profiles), 7)
        self.assertEqual([p["name"] for p in profiles[:6]],
                         ["clean", "broadband", "wifi", "mobile", "bad", "outage"])
        self.assertIn("recovery", profiles[6]["name"])
        self.assertEqual([p["seconds"] for p in profiles], [600] * 5 + [15, 585])
        self.assertEqual(profiles[0]["netem"], [])
        self.assertEqual(profiles[5]["netem"], ["loss", "100%"])
        self.assertEqual(profiles[6]["netem"], ["delay", "40ms", "20ms", "loss", "1%"])
        for profile in profiles:
            self.assertIsInstance(profile["netem"], list)
            for word in profile["netem"]:
                self.assertEqual(word.split(), [word])
        for namespace, device, _ in LINKS:
            outage = OUTAGE.copy()
            outage[4], outage[8] = namespace, device
            recovery = outage[:-2] + profiles[6]["netem"]
            phases = [argv for argv in plan["commands"] if argv in (outage, recovery)]
            self.assertEqual(phases, [outage, recovery] * 3)
        for argv in plan["commands"]:
            self.assertIsInstance(argv, list)
            self.assertTrue(argv)
            self.assertTrue(all(isinstance(word, str) and word for word in argv))

    def test_refuses_extra_arguments(self):
        for args in (("--dry-run", "eth0"), ("--device", "eth0"), ("--dry-run", "--unknown")):
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __package__:
            from . import netem_plan
        else:
            import netem_plan
        cls.plan = netem_plan

    def test_links_are_fixed_pairs(self):
        self.plan.validate_links(LINKS)
        for links in (
            LINKS[:1], [LINKS[0], LINKS[0]],
            [["host", "pa0", "10.99.0.1/24"], LINKS[1]],
            [["patina-a", "eth0", "10.99.0.1/24"], LINKS[1]],
            [["patina-a", "pb0", "10.99.0.1/24"], LINKS[1]],
            [["patina-a", "pa0", "10.99.0.1/16"], LINKS[1]],
        ):
            with self.subTest(links=links), self.assertRaises(ValueError):
                self.plan.validate_links(links)

    def test_commands_cannot_escape_or_cross_namespaces(self):
        self.plan.validate_command(OUTAGE)
        for argv in (
            OUTAGE[2:], OUTAGE[:3] + OUTAGE[5:],
            OUTAGE[:4] + ["host"] + OUTAGE[5:],
            OUTAGE[:8] + ["eth0"] + OUTAGE[9:],
            OUTAGE[:8] + ["pb0"] + OUTAGE[9:],
            OUTAGE + [";", "true"],
            "sudo -n ip link set pa0 up".split(),
            "sudo -n ip -n patina-a link set eth0 up".split(),
            "sudo -n ip netns del unrelated".split(),
        ):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.plan.validate_command(argv)

    def test_preflight_refuses_collisions_on_either_end_or_any_subnet_address(self):
        self.plan.preflight(["unrelated"], ["lo", "eth0"], ["192.0.2.1/24"])
        for namespace, device, address in LINKS:
            for state in (([namespace], [], []), ([], [device], []), ([], [], [address])):
                with self.subTest(state=state), self.assertRaises(ValueError):
                    self.plan.preflight(*state)
        with self.assertRaises(ValueError):
            self.plan.preflight([], [], ["10.99.0.42/24"])
        with self.assertRaises(ValueError):
            self.plan.preflight([], [], ["10.99.1.1/16"])


if __name__ == "__main__":
    unittest.main()
