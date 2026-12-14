"""Run a local two-player movement race for the contested Q3DM1 armor pickup.

Run `python scripts/pickup/match.py --students 3 --out build/one-race`.
Omit --students for the bearing-only reference controllers. Pass --no-video for
telemetry alone. This uses the local demo and engine described in live_quake.py.
The two independent clients and the native server bind only to loopback.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic as clock

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.live_quake import POSE, engine_paths
from scripts.pickup.capture import HEIGHT, WIDTH, build, encode, get_ffmpeg

GOAL = (668, -80)
OBJECT = "item_armor_body"
KEYS = ("forward", "left", "right", "back")
OPTIONS = ("Walk forward", "Turn left", "Turn right", "Walk backward")
POST_ROLL = 0.20


def port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(cond, label, timeout=12):
    start = clock()
    while not cond():
        if clock() - start > timeout:
            raise TimeoutError(label)
        time.sleep(0.004)


class Peer:
    """An isolated game home, native process and console reader for one client or server."""

    def __init__(self, home, slot, server_port, plugin):
        binary, data = engine_paths()
        self.slot = slot
        self.home = home
        self.home.mkdir()
        self.lock = threading.Lock()
        self.ready = self.closed = False
        self.joined = set()
        self.poses = []
        self.events = []
        self.acks = {}
        self.held = None
        self.lines: list[str] = []
        server = slot < 0
        p = server_port if server else port()
        settings = dict(
            com_standalone=1,
            com_basegame="demoq3",
            fs_basepath=data,
            fs_homepath=home,
            vm_ui=0,
            vm_cgame=0,
            vm_game=0,
            sv_pure=0,
            ttycon=0,
            net_port=p,
            net_ip="127.0.0.1",
            net_enabled=1,
        )
        exe = binary
        if server:
            settings.update(
                dedicated=1,
                sv_fps=50,
                sv_maxclients=2,
                g_log="match.log",
                g_logSync=1,
                bot_enable=0,
                pmove_fixed=1,
                pmove_msec=8,
                sv_floodProtect=0,
                sv_master1="",
                r_fullscreen=0,
                r_mode=0,
                s_initsound=0,
                cl_renderer="opengl1",
            )
        else:
            settings.update(
                r_fullscreen=0,
                r_mode=-1,
                r_customwidth=WIDTH,
                r_customheight=HEIGHT,
                r_picmip=0,
                com_maxfps=100,
                com_maxfpsUnfocused=100,
                s_initsound=0,
                in_mouse=0,
                com_introplayed=1,
                cl_renderer="record" if plugin else "opengl1",
                cl_run=1,
                cl_yawspeed=110,
                cl_maxpackets=100,
                snaps=50,
                name=f"Runner{slot}",
                model=("visor/default", "sarge/default")[slot],
            )
            if plugin:
                for f in (plugin, binary):
                    shutil.copy2(f, home / f.name)
                exe = home / binary.name
        args = [str(exe)]
        for k, v in settings.items():
            args += ["+set", k, str(v)]
        args += ["+devmap", "q3dm1"] if server else ["+connect", f"127.0.0.1:{server_port}"]
        self.proc = subprocess.Popen(
            args,
            cwd=home,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env={
                **os.environ,
                "SDL_VIDEODRIVER": "offscreen",
                "SDL_AUDIODRIVER": "dummy",
                "LIBGL_ALWAYS_SOFTWARE": "1",
                "LP_NUM_THREADS": "3",
                "LOOP_RENDERER": str(binary.with_name("renderer_opengl1_x86_64.so")),
            },
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.input = self.proc.stdin
        self.output = self.proc.stdout
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def send(self, command):
        with self.lock:
            if self.closed:
                return
            self.input.write(command + "\n")
            self.input.flush()

    def read(self):
        for raw_line in self.output:
            t = clock()
            line = raw_line.strip()
            if self.closed:
                continue
            if self.slot < 0:
                if line.startswith("InitGame:"):
                    self.ready = True
                elif m := re.match(r"ClientBegin: (\d+)", line):
                    self.joined.add(int(m[1]))
                elif m := re.match(r"Item: (\d+) (\S+)", line):
                    self.events.append((t, int(m[1]), m[2], line))
            elif f"Runner{self.slot}^7 entered the game" in line:
                self.ready = True
            elif m := POSE.match(line):
                self.poses.append([t, int(m[1]), int(m[2]), int(m[4]) % 360, int(m[3])])
                self.send("viewpos")
                continue
            elif line.startswith("RACE_OK "):
                self.acks[int(line.split()[1])] = t
                continue
            self.lines.append(line[:280])

    def check(self) -> None:
        if self.proc.poll() is not None or not self.reader.is_alive():
            raise RuntimeError(f"Peer {self.slot} exited unexpectedly. Last lines: {self.lines[-8:]}")

    def close(self):
        with self.lock:
            self.closed = True
            with contextlib.suppress(OSError):
                self.input.write("quit\n")
                self.input.flush()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(1)
        self.input.close()
        self.output.close()

    def key(self, index, seq=None):
        cmds = []
        if index != self.held:
            if self.held is not None:
                cmds.append("-" + KEYS[self.held])
            if index is not None:
                cmds.append("+" + KEYS[index])
            self.held = index
        if seq is not None:
            cmds.append(f"echo RACE_OK {seq}")
        if cmds:
            self.send("; ".join(cmds))


def init(root, stack, plugin, turn, approach):
    sp = port()

    def launch(slot):
        peer = Peer(root / f"peer{slot}", slot, sp, plugin)
        stack.callback(peer.close)
        try:
            until(lambda: peer.ready, f"Waiting for peer {slot}")
        except Exception:
            print(peer.lines[-16:])
            raise
        return peer

    server = launch(-1)
    clients = [launch(i) for i in range(2)]
    until(lambda: server.joined == {0, 1}, "Both clients joined")
    time.sleep(0.15)
    # The engine adds momentum after setviewpos. Wait for both clients to settle before starting.
    sy, sz, expected_y = (886, -6, 738) if approach == "long" else (360, 48, 227)
    for i, c in enumerate(clients):
        c.send(
            f"cg_drawGun 0; cg_draw2D 0; con_notifytime 0; cg_drawCrosshair 0; setviewpos {632 + i * 72} {sy} {sz} 270"
        )
    time.sleep(0.23)
    for c in clients:
        c.send("viewpos")
    time.sleep(0.74)
    for i, c in enumerate(clients):
        if (
            not c.poses
            or c.poses[-1][1] != 632 + i * 72
            or abs(c.poses[-1][2] - expected_y) > 8
            or c.poses[-1][3] != 270
        ):
            raise ValueError(f"Unexpected initial pose {c.poses[-1:]}")
        if plugin:
            (c.home / "record").touch()
    if turn:
        for i, c in enumerate(clients):
            c.key(2 - i)
        until(
            lambda: all(abs(c.poses[-1][3] - 270) >= turn for c in clients),
            "Outward turn",
        )
        for c in clients:
            c.key(None)
    time.sleep(0.25)
    if any(e[2] == OBJECT for e in server.events):
        raise ValueError(f"An item was collected before the start {server.events}")
    return server, clients


def observe(c, other, t0):
    stamp, x, y, yaw, z = c.poses[-1]
    _, ox, oy, _, _ = other.poses[-1]
    dx, dy = GOAL[0] - x, GOAL[1] - y
    dist = math.hypot(dx, dy)
    bearing = (math.degrees(math.atan2(dy, dx)) - yaw + 180) % 360 - 180
    side = "left" if bearing > 0 else "right"
    prompt = f"You are racing another player to the central armor pickup in Quake III. It is {dist:.0f} units away, {abs(bearing):.0f} degrees to your {side}. Which movement do you choose?\n"
    return dict(
        x=x,
        y=y,
        z=z,
        yaw=yaw,
        bearing=bearing,
        distance=dist,
        elapsed_s=stamp - t0,
        opponent_distance=math.dist((ox, oy), GOAL),
        prompt=prompt,
        options=list(OPTIONS),
    )


def drive(server, clients, policies, seconds, hz):
    stop = threading.Event()
    traces = [[], []]
    barrier = threading.Barrier(3)
    # Both controllers use the same monotonic time base and start signal.
    t0 = clock() + 0.06

    def loop(i):
        c = clients[i]
        barrier.wait()
        for seq in range(math.ceil(seconds * hz)):
            now = clock()
            stop.wait(max(0, t0 + seq / hz - now))
            if stop.is_set() or clock() >= t0 + seconds:
                break
            obs = observe(c, clients[1 - i], t0)
            at = clock()
            action = policies[i](obs)
            meta = {}
            if isinstance(action, tuple):
                action, meta = action
            action = int(action)
            if action not in range(4):
                raise ValueError(action)
            ready = clock()
            sent = None
            if not stop.is_set() and ready < t0 + seconds:
                sent = clock()
                c.key(action, seq)
            traces[i].append(
                dict(
                    seq=seq,
                    observed_s=obs["elapsed_s"],
                    started_s=at - t0,
                    ready_s=ready - t0,
                    sent_s=None if sent is None else sent - t0,
                    action=action,
                    meta=meta,
                    **{
                        k: obs[k]
                        for k in (
                            "x",
                            "y",
                            "z",
                            "yaw",
                            "bearing",
                            "distance",
                            "opponent_distance",
                        )
                    },
                )
            )

    with ThreadPoolExecutor(2) as pool:
        fs = [pool.submit(loop, i) for i in range(2)]
        barrier.wait()
        try:
            while clock() < t0 + seconds:
                for peer in (server, *clients):
                    peer.check()
                if any(e[2] == OBJECT for e in server.events):
                    break
                if any(f.done() and f.exception() for f in fs):
                    break
                time.sleep(0.001)
        finally:
            stop.set()
            for c in clients:
                with contextlib.suppress(BrokenPipeError):
                    c.key(None)
        for f in fs:
            f.result()
    event = next(
        (e for e in server.events if e[2] == OBJECT and t0 <= e[0] <= t0 + seconds),
        None,
    )
    if any(e[2] == OBJECT for e in server.events) and not event:
        raise RuntimeError(f"Unexpected server item {server.events}")
    duration = event[0] - t0 if event else seconds
    # Let the pickup event reach both camera feeds after scoring stops.
    time.sleep(POST_ROLL + 0.10)
    for c in clients:
        (c.home / "stop").touch()
    time.sleep(0.07)
    for c, steps in zip(clients, traces, strict=True):
        for row in steps:
            ack = c.acks.get(row["seq"])
            row["ack_s"] = None if ack is None else ack - t0
    return t0, duration, traces, event


def race(
    policies,
    *,
    out,
    names=("A", "B"),
    swap=False,
    seconds=8.0,
    hz=12.0,
    turn=32,
    video=True,
    approach="near",
):
    """Run two callback policies. Each receives a pose dict and returns a zero-based move.

    A policy may also return (move, JSON-serializable metadata). The returned winner
    indexes names and players. swap exchanges the clients assigned to these indices.
    """
    if len(policies) != 2 or len(names) != 2:
        raise ValueError("A shared race needs exactly two policies and two labels")
    if approach not in ("near", "long") or not 0 <= turn <= 80:
        raise ValueError("Use a near or long start and an outward turn of 0 to 80 degrees")
    if not 0 < hz <= 100 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Choose a positive trial duration and a target rate up to 100 Hz")
    engine_paths()
    if video:
        get_ffmpeg()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    order = [1, 0] if swap else [0, 1]
    with tempfile.TemporaryDirectory(prefix="loopwork-race-") as d:
        temp = Path(d)
        plugin = build(temp) if video else None
        with contextlib.ExitStack() as stack:
            server, clients = init(temp, stack, plugin, turn, approach)
            print(out.name, "start", [c.poses[-1][1:] for c in clients], flush=True)
            t0, duration, traces, event = drive(server, clients, [policies[i] for i in order], seconds, hz)
        shutil.copy2(server.home / "demoq3/match.log", out / "server.log")
        logs = (out / "server.log").read_text()
        winner = order[event[1]] if event else None
        pickup = dict(elapsed_s=duration, slot=event[1], message=event[3]) if event else None
        recorded = re.findall(r"Item: (\d+) " + re.escape(OBJECT) + r"\b", logs)
        if recorded != ([str(event[1])] if event else []):
            raise RuntimeError("Missing server pickup record")
        for i in range(2):
            if f"ClientUserinfoChanged: {i} n\\Runner{i}\\" not in logs:
                raise RuntimeError("Wrong client slot")
        players: list[dict] = [{}, {}]
        results = dict(
            task="Q3DM1 neutral pickup race",
            goal=list(GOAL),
            object=OBJECT,
            names=list(names),
            winner=winner,
            pickup=pickup,
            duration_s=duration,
            approach=approach,
            post_roll_s=POST_ROLL,
            video_duration_s=duration + POST_ROLL,
            seconds=seconds,
            hz=hz,
            turn=turn,
            swap=swap,
            players=players,
        )
        with ThreadPoolExecutor(2) as pool:
            pending = {}
            for slot, c in enumerate(clients):
                i = order[slot]
                before = [p for p in c.poses if p[0] <= t0]
                poses = [[0.0, *before[-1][1:]]] + [[p[0] - t0, *p[1:]] for p in c.poses if t0 < p[0] <= t0 + duration]
                players[i] = dict(
                    name=names[i],
                    slot=slot,
                    poses=poses,
                    decisions=traces[slot],
                    initial_age_s=t0 - before[-1][0],
                    post_poses=[[p[0] - t0, *p[1:]] for p in c.poses if duration < p[0] - t0 <= duration + POST_ROLL],
                )
                if video:
                    pending[i] = pool.submit(encode, c.home, out / f"player{i}.mp4", t0, duration + POST_ROLL)
            for i, f in pending.items():
                players[i]["video"] = f.result()
        (out / "match.json").write_text(json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n")
        print(
            out.name,
            "winner",
            None if winner is None else names[winner],
            round(duration, 3),
            len(traces[0]),
            len(traces[1]),
            flush=True,
        )
        return results


def steer(obs):
    return 0 if abs(obs["bearing"]) < 10 else (1 if obs["bearing"] > 0 else 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--approach", choices=("near", "long"), default="near")
    parser.add_argument("--hz", type=float, default=12)
    parser.add_argument("--turn", type=float, default=32)
    parser.add_argument("--students", type=int, choices=(2, 3))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    policies = [steer, steer]
    names = ["steer-A", "steer-B"]
    if args.students:
        from scripts.steering_student import policy

        names = ["elastic", "base" if args.students == 3 else "decision"]
        policies = [policy(name, args.students) for name in names]
        names = [f"{name}-{args.students}" for name in names]
    race(
        policies,
        out=args.out,
        names=names,
        swap=args.swap,
        hz=args.hz,
        turn=args.turn,
        video=not args.no_video,
        approach=args.approach,
    )
