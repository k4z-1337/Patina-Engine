"""Closed, offline-by-default Patina QUIC soak plan. See docs/netem-soak.md."""
import ipaddress
import json
import os
import sys

LINKS = (("patina-a", "pa0", "10.99.0.1/24"), ("patina-b", "pb0", "10.99.0.2/24"))
ROUNDS = 3
PROFILES = (
    ("clean", 600, ""),
    ("broadband", 600, "delay 20ms 5ms distribution normal loss 0.1%"),
    ("wifi", 600, "delay 40ms 20ms distribution normal loss 1% duplicate 0.5% reorder 2% 50%"),
    ("mobile", 600, "delay 80ms 30ms distribution normal loss 3% reorder 5% 50% rate 4mbit"),
    ("bad", 600, "delay 150ms 50ms distribution normal loss 8% duplicate 1% corrupt 0.1% reorder 5% 50%"),
    ("outage", 15, "loss 100%"),
    ("recovery", 585, "delay 40ms 20ms loss 1%"),
)
SECONDS = ROUNDS * sum(seconds for _, seconds, _ in PROFILES)
SERVER = ("--bind", "10.99.0.1:4433", "--preset", "fps", "--dev-loopback-cert",
          "--export-replay", "replay.json")
CLIENT = ("--ready-file", "ready.json", "--server-addr", "10.99.0.1:4433",
          "--bots", "12", "--ws-bots", "0", "--duration-secs", str(SECONDS),
          "--report-every-secs", "10", "--profile-file", "profile",
          "--join-events", "--transport-events")


def validate_links(links):
    if tuple(map(tuple, links)) != LINKS:
        raise ValueError("only the two fixed Patina endpoints are permitted")


def preflight(namespaces, interfaces, addresses):
    for ns, dev, _ in LINKS:
        if ns in namespaces or dev in interfaces:
            raise ValueError(f"reserved namespace or link already present: {ns}/{dev}")
    subnet = ipaddress.ip_network("10.99.0.0/24")
    for address in addresses:
        network = ipaddress.ip_interface(address).network
        if network.version == 4 and network.overlaps(subnet):
            raise ValueError("Patina subnet overlaps an existing host address")


MODULES = ("sudo -n modprobe sch_netem", "sudo -n modprobe veth")
CREATE = tuple(f"sudo -n ip netns add {ns}" for ns, _, _ in LINKS)
DELETE = tuple(f"sudo -n ip netns del {ns}" for ns, _, _ in reversed(LINKS))
SETUP = ("sudo -n ip -n patina-a link add pa0 type veth peer name pb0 netns patina-b",) + tuple(
    cmd for ns, dev, addr in LINKS for cmd in (
        f"sudo -n ip -n {ns} addr add {addr} dev {dev}",
        f"sudo -n ip -n {ns} link set {dev} up",
    )
)


def shape(profile):
    """A zero-loss netem is clean. Never remove an unknown root qdisc."""
    impairment = dict((name, args) for name, _, args in PROFILES)[profile] or "loss 0%"
    return tuple(
        f"sudo -n tc -n {ns} qdisc replace dev {dev} root netem limit 10000 {impairment}"
        for ns, dev, _ in LINKS
    )


def inspection(ns, dev):
    return ("sudo", "-n", "tc", "-n", ns, "-j", "qdisc", "show", "dev", dev)


# The child runs in the private receipt directory. Keep the launcher one
# argument and check the privilege drop before writing a PID or running code.
LAUNCH = ("import os,sys;"
          "os.getuid()==os.geteuid()!=0 or sys.exit('expected unprivileged child');"
          "open(sys.argv[1],'x').write(str(os.getpid()));"
          "os.execv(sys.argv[2],sys.argv[2:])")
WORKLOADS = {
    True: ("patina-a", "patina-net-server", SERVER),
    False: ("patina-b", "net_soak", CLIENT),
}


def workload_argv(server):
    ns, exe, args = WORKLOADS[server]
    return ("sudo", "-n", "ip", "netns", "exec", ns, "sudo", "-n", "-u",
            f"#{os.getuid()}", "--", sys.executable, "-I", "-c", LAUNCH,
            exe + ".pid", "./" + exe, *args)


def commands():
    for command in MODULES + CREATE + SETUP:
        yield tuple(command.split())
    for index, (name, _, _) in enumerate(PROFILES * ROUNDS):
        for ns, dev, _ in LINKS:
            yield inspection(ns, dev)
        for command in shape(name):
            yield tuple(command.split())
        if index == 0:
            yield workload_argv(True)
            yield workload_argv(False)
    for command in DELETE:
        yield tuple(command.split())


QUERIES = {ns: inspection(ns, dev) for ns, dev, _ in LINKS}
LAUNCHES = {server: workload_argv(server) for server in WORKLOADS}
ALLOWED = frozenset(commands())
MUTATIONS = ALLOWED.difference(QUERIES.values(), LAUNCHES.values())


def validate_command(argv, allowed=ALLOWED):
    if tuple(argv) not in ALLOWED or tuple(argv) not in allowed:
        raise ValueError("command outside the fixed Patina soak plan")


def plan():
    validate_links(LINKS)
    return dict(execute=False, links=LINKS, rounds=ROUNDS, duration_secs=SECONDS,
                profiles=[dict(name=n, seconds=s, netem=a.split()) for n, s, a in PROFILES],
                commands=[list(argv) for argv in commands()],
                workload_cwd="private receipt directory under target",
                workloads=[[ns, exe, *args] for ns, exe, args in WORKLOADS.values()],
                records=["before", "after_setup", "each profile", "after_teardown"],
                gates=["fresh namespaces, links and subnet", "host and service identity unchanged",
                       "12 original players, hybrid TLS and two-way DATAGRAM in all four sessions",
                       "fresh state by 10 s after each restoration", "retained replay verifies"])


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["--dry-run"]):
        print(json.dumps(plan(), indent=2))
    elif sys.argv[1:] == ["--execute"]:
        from netem_execution import run
        run()
    else:
        sys.exit("Usage: netem_plan.py [--dry-run | --execute]")
