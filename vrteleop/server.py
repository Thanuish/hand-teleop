"""MuJoCo dual-UR5e teleoperation server: the simulator one candidate's browser talks to (the
screening lobby starts one per candidate: TEST_TELEOP.worker --task screen --http ...).

    python -m vrteleop.server                # pick-and-place blocks into a bin, HTTPS on :8443
    python -m vrteleop.server --cameras      # also record camera images
    python -m vrteleop.server --http         # plain HTTP on :8080 (use with `adb reverse`)

Open the printed URL in a browser (a Quest headset: press "Enter VR").
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import ssl
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from aiohttp import WSMsgType, web

from . import scene as S
from .arms import DualArms
from .pipeline import Session
from .recorder import EpisodeRecorder
from .webscene import export_scene

WEB_DIR = Path(__file__).resolve().parent / "web"
GRIPPER_JOINT_MAX = 0.8     # 2F-85 driver joint range [0, 0.8] rad
PROTOCOL_VERSION = 5        # bump when server <-> web client messages change
# Games that run a task (phases, scoring), registered by other packages, e.g. TEST_TELEOP:
# task name -> class(sim) with reset(), update(dt), status() -> dict
TASK_GAMES: dict = {}


def register_game(task: str, cls):
    TASK_GAMES[task] = cls


def _plain(o):
    """numpy numbers in a status (a game's metrics) -> plain Python: one odd value must never stop
    the simulator (json.dumps raises on them)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class TeleopSim:
    def __init__(self, args):
        self.args = args
        self.latest_input: dict = {}
        self.latest_input_t = 0.0
        self.input_count = 0
        self.input_hz = 0.0
        self._input_log_t = time.perf_counter()
        self.clients: set[web.WebSocketResponse] = set()
        self.rtf = 1.0
        self.view_yaw = 0.0               # camera heading of a monitor page (controllers may follow it)
        self.rot_keys = {}                # a monitor page's turn/tilt keys held (a hand tracked on a phone uses them)
        self.rot_keys_t = 0.0
        self.scene_id = 0                 # bumped on every rebuild: web clients reload the scene
        self.session = Session(
            Path(args.data_dir), args.task, name=args.session or None, operator=args.operator,
            preview=not args.no_preview,
            settings={k: v for k, v in vars(args).items() if k not in ("host",)})
        print(f"[data] recording to {self.session.dir}")
        self.last_saved = None
        self.message = ""
        self._build()

    def _build(self):
        """Everything that depends on the compiled scene."""
        args = self.args
        self.info = S.build_scene(args.task)
        self.m = self.info.model
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(args.seed)
        self.arms = DualArms(self.info, args.task, args.scale)
        self.render_bodies, self.scene_gz = export_scene(self.m, web_textures=self.info.web_textures)
        print(f"[scene] task '{args.task}': {S.TASKS[args.task]}")
        print(f"[scene] {len(self.render_bodies)} bodies, web payload {len(self.scene_gz) / 1e6:.1f} MB (gzip)")

        cams = []
        self.renderer = None           # one offscreen renderer shared by recording + VR streaming
        if args.cameras:
            cams = [c for c in (args.camera_names.split(",") if args.camera_names else self.info.cameras)]
        # Live camera feeds shown as floating screens in VR (toggle: left stick click)
        self.stream_cams = [c for c in args.stream_cams.split(",") if c] if args.stream_cams else []
        self.cams_on = bool(self.stream_cams)
        self.recorder = EpisodeRecorder(
            self.session.dir, args.fps, self.info.xml, list(self.info.objects), self._joint_names(), cams,
            task=args.task)
        self.task_game = None             # a registered game for this task (e.g. the screening test)
        self.reset(randomize=0.0)
        if args.task in TASK_GAMES:
            self.task_game = TASK_GAMES[args.task](self)
        self.scene_id += 1

    # ------------------------------------------------------------------ state
    def _joint_names(self):
        names = []
        for s in S.SIDES:
            names += [f"{s}_{j}" for j in S.ARM_JOINTS] + [f"{s}_gripper"]
        return names

    def reset(self, randomize: float | None = None):
        r = self.args.randomize if randomize is None else randomize
        S.reset(self.info, self.d, self.rng, randomize=r)
        self.arms.reset(self.d)
        if self.task_game is not None:
            self.task_game.reset()        # back to the first phase, its objects placed

    def get_renderer(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, self.args.img_h, self.args.img_w)
        return self.renderer

    def camera_packet(self, i: int) -> bytes:
        """Render stream camera i and JPEG-encode it: [2, cam_index, 0, 0] + jpeg."""
        from io import BytesIO
        from PIL import Image
        r = self.get_renderer()
        r.update_scene(self.d, camera=self.stream_cams[i])
        buf = BytesIO()
        Image.fromarray(r.render()).save(buf, "JPEG", quality=self.args.jpeg_quality)
        return bytes([2, i, 0, 0]) + buf.getvalue()

    def ee_pose(self, s):
        return self.arms.ee_pose(self.d, s)

    # ---------------------------------------------------------------- control
    def control(self, dt: float):
        # An error here (a bad input sample, a game bug) used to end the simulation loop: the
        # page then showed a frozen robot while its hand input was still received. Now it is
        # logged (at most every 5 s, with the traceback) and the next tick goes on.
        try:
            fresh = (time.perf_counter() - self.latest_input_t) < self.args.input_timeout
            self.arms.control(self.d, self.latest_input if fresh else None, dt)
        except Exception as e:
            self._tick_error("arms", e)
        if self.task_game is not None:
            try:
                self.task_game.update(dt)
            except Exception as e:
                self._tick_error("game", e)

    def _tick_error(self, where: str, e: Exception):
        self.tick_errors = getattr(self, "tick_errors", 0) + 1
        now = time.perf_counter()
        if now - getattr(self, "_tick_error_t", -1e9) > 5.0:
            self._tick_error_t = now
            import traceback
            print(f"[server] error in the {where} tick ({self.tick_errors} so far), going on:", flush=True)
            traceback.print_exception(e)

    # -------------------------------------------------------------- recording
    def record_frame(self):
        d, info = self.d, self.info
        qpos, qvel, act = [], [], []
        ee_p, ee_q, tp, tq, gc, eng, cp = [], [], [], [], [], [], []
        for s in S.SIDES:
            qa, va = info.arm_qpos_adr[s], info.arm_dof_adr[s]
            ga = info.grip_qpos_adr[s]
            gv = self.m.jnt_dofadr[self.m.joint(f"{s}_gripper_right_driver_joint").id]
            qpos += list(d.qpos[qa]) + [d.qpos[ga] / GRIPPER_JOINT_MAX]
            qvel += list(d.qvel[va]) + [d.qvel[gv] / GRIPPER_JOINT_MAX]
            tel = self.arms.teleop[s]
            act += list(self.arms.q_cmd[s]) + [tel.gripper]
            p, q = self.ee_pose(s)
            ee_p.append(p); ee_q.append(q)
            tp.append(tel.target_pos); tq.append(tel.target_quat); gc.append(tel.gripper)
            eng.append(tel.engaged)
            c = self.latest_input.get(s) or {}
            cp.append(c.get("pose") or [np.nan] * 7)
        objs = []
        for n in info.objects:
            a = info.obj_qpos_adr[n]
            objs.append(d.qpos[a:a + 7].copy())
        frame = dict(time=d.time, qpos=qpos, qvel=qvel, ee_pos=ee_p, ee_quat=ee_q,
                     object_pose=objs, full_qpos=d.qpos.copy(), full_qvel=d.qvel.copy(),
                     action=act, target_pos=tp, target_quat=tq, gripper_cmd=gc, engaged=eng,
                     head_pose=self.latest_input.get("head") or [np.nan] * 7,
                     controller_pose=cp)
        if self.recorder.camera_names:
            r = self.get_renderer()
            for cam in self.recorder.camera_names:
                r.update_scene(d, camera=cam)
                frame[f"img_{cam}"] = r.render().copy()
        self.recorder.add(frame)

    def log_input(self):
        """Print a one-line summary of what the headset is sending (helps debug controls)."""
        parts = [f"[input] {self.input_hz:4.0f} Hz"]
        for s in S.SIDES:
            c = self.latest_input.get(s)
            if not c:
                parts.append(f"{s[0].upper()}: no controller")
                continue
            st = c.get("stick") or [0, 0]
            pressed = [i for i, b in enumerate(c.get("buttons") or []) if b]
            parts.append(f"{s[0].upper()}: grip {c.get('grip', 0):.2f} stick ({st[0]:+.2f},{st[1]:+.2f}) "
                         f"btn {pressed} {'ENGAGED' if self.arms.engaged(s) else ''} "
                         f"grip% {self.arms.gripper(s) * 100:.0f}")
        print("  ".join(parts), flush=True)

    COMMANDS = ("record_toggle", "save_fail", "discard", "cams_toggle", "reset")

    def command(self, cmd: str) -> str:
        rec = self.recorder
        if cmd not in self.COMMANDS:
            raise ValueError(f"unknown command '{cmd}', choose from {', '.join(self.COMMANDS)}")
        if cmd == "record_toggle":
            if rec.active:
                self.save_episode(success=True)
            else:
                rec.start(self.d.time)
                self.message = f"Recording episode {rec.next_index()}"
        elif cmd == "save_fail":
            if rec.active:
                self.save_episode(success=False)
        elif cmd == "discard":
            if rec.active:
                rec.discard()
                self.message = "Episode discarded"
            self.reset()
        elif cmd == "cams_toggle":
            self.cams_on = not self.cams_on and bool(self.stream_cams)
            self.message = f"Camera screens {'on' if self.cams_on else 'off'}"
        elif cmd == "reset":
            if rec.active:
                rec.discard()
                self.message = "Episode discarded (reset)"
            else:
                self.message = "Scene reset"
            self.reset()
        print(f"[cmd] {cmd}: {self.message}")
        return self.message

    def save_episode(self, success: bool):
        n_frames = self.recorder.num_frames
        label = "success" if success else "failure"

        def saved(path):              # on the recorder's writer thread, once the file is complete
            self.session.episode_saved(path, {
                "success": bool(success),
                "duration_s": round(n_frames / self.args.fps, 2),
                "frames": n_frames,
                "notes": "",
            })
            print(f"[data] saved {self.session.relpath(path)}")
            self.message = f"Saved {path.name} ({label})"

        path = self.recorder.stop(self.m.opt.timestep, success=success, on_saved=saved)
        if path:
            self.last_saved = path.name
            self.message = f"Saving {path.name} ({label})..."
        else:
            self.message = "Episode too short, not saved"
        if self.task_game is None:        # a task game (screening test) saves each phase and goes on
            self.reset()

    # -------------------------------------------------------------- streaming
    def pose_packet(self) -> bytes:
        d = self.d
        tel = self.arms.teleop
        flags = (1 if tel["left"].engaged else 0) | (2 if tel["right"].engaged else 0) \
            | (4 if self.recorder.active else 0)
        rb = self.render_bodies
        poses = np.concatenate([d.xpos[rb], d.xquat[rb]], axis=1).astype(np.float32)
        tgt = np.array([np.concatenate([tel[s].target_pos, tel[s].target_quat])
                        for s in S.SIDES], dtype=np.float32)
        head = self.latest_input.get("head")
        head_live = head is not None and (time.perf_counter() - self.latest_input_t) < 1.0
        if head_live:
            flags |= 8
        head_arr = np.asarray(head if head_live else [0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        header = np.array([d.time, flags, len(rb), 0], dtype=np.float32)
        # layout: header(4: time, flags, n bodies, 0) | bodies(n*7) | targets(2*7) | operator head
        # pose(7) (all in the MuJoCo frame)
        return (bytes([1, 0, 0, 0]) + header.tobytes() + poses.tobytes() + tgt.tobytes()
                + head_arr.tobytes())

    def status(self, rtf: float) -> str:
        return json.dumps(self.status_dict(rtf), default=_plain)

    def status_dict(self, rtf: float | None = None) -> dict:
        return {
            "type": "status",
            "version": PROTOCOL_VERSION,
            "scene_id": self.scene_id,
            "task": self.args.task,
            "task_title": S.TASKS[self.args.task],
            "task_game": self.task_game.status() if self.task_game is not None else None,
            "view_yaw": round(self.view_yaw, 3),
            # (the page resends while a key is held: a lost page leaves none stuck)
            "rot_keys": self.rot_keys if time.perf_counter() - self.rot_keys_t < 0.6 else {},
            "recording": self.recorder.active,
            "frames": self.recorder.num_frames,
            "rec_time": self.recorder.num_frames / self.args.fps,
            "next_episode": self.recorder.next_index(),
            "last_saved": self.last_saved,
            "message": self.message,
            "sim_time": round(self.d.time, 2),
            "rtf": round(self.rtf if rtf is None else rtf, 2),
            "engaged": {s: self.arms.engaged(s) for s in S.SIDES},
            "gripper": {s: round(self.arms.gripper(s), 2) for s in S.SIDES},
            "cams": self.stream_cams,
            "cams_on": self.cams_on,
            "input_fresh": (time.perf_counter() - self.latest_input_t) < self.args.input_timeout,
            "input_hz": round(self.input_hz, 1),
        }

    async def broadcast(self, data, binary=True):
        dead = []
        # a snapshot: clients connect / disconnect while a send is awaited
        for ws in list(self.clients):
            try:
                if binary:
                    await ws.send_bytes(data)
                else:
                    await ws.send_str(data)
            except (ConnectionResetError, RuntimeError):
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def run(self):
        m, d = self.m, self.d
        ctrl_dt = 1.0 / self.args.control_hz
        pub_dt = 1.0 / self.args.stream_hz
        rec_dt = 1.0 / self.args.fps
        wall0, sim0 = time.perf_counter(), d.time
        next_ctrl = d.time
        next_rec = d.time
        next_pub = next_status = next_cam = 0.0
        cam_dt = 1.0 / max(self.args.cam_stream_hz, 0.1)
        cam_i = 0
        rtf_w, rtf_s, rtf = time.perf_counter(), d.time, 1.0
        idle_since = time.perf_counter()
        while True:
            now = time.perf_counter()
            if self.clients:
                idle_since = now
            elif self.args.exit_when_idle and now - idle_since > 60 * self.args.exit_when_idle:
                print(f"[server] no client for {self.args.exit_when_idle:g} min: exiting", flush=True)
                if self.recorder.active:
                    self.recorder.discard()
                self.recorder.wait()
                os._exit(0)
            target = sim0 + (now - wall0)
            steps = 0
            while d.time < target and steps < 25:
                if d.time >= next_ctrl - 1e-9:
                    self.control(ctrl_dt)
                    next_ctrl = d.time + ctrl_dt
                if self.recorder.active and d.time >= next_rec - 1e-9:
                    self.record_frame()
                    next_rec = d.time + rec_dt
                elif not self.recorder.active:
                    next_rec = d.time
                mujoco.mj_step(m, d)
                steps += 1
                if d.time < sim0:            # reset() rewound the clock
                    break
            behind = d.time < target - 0.004       # physics has not caught up with the wall clock
            if d.time < target - 0.1 or d.time < sim0:   # fell behind / reset: resync clock
                wall0, sim0 = time.perf_counter(), d.time
                next_ctrl = next_rec = d.time
            if now >= next_pub and self.clients:
                await self.broadcast(self.pose_packet())
                next_pub = now + pub_dt
            if self.cams_on and self.clients and now >= next_cam and not behind:
                # Physics first: camera screens are only rendered while the sim keeps real time.
                # One camera per loop iteration (round-robin) so physics is never starved.
                # If rendering is slow, the stream rate drops automatically (<= ~20% of wall time).
                t_r = time.perf_counter()
                await self.broadcast(self.camera_packet(cam_i))
                cam_i = (cam_i + 1) % len(self.stream_cams)
                spent = time.perf_counter() - t_r
                next_cam = now + max(cam_dt / len(self.stream_cams), 4.0 * spent)
            if now - self._input_log_t >= 2.0:
                self.input_hz = self.input_count / (now - self._input_log_t)
                self.input_count = 0
                self._input_log_t = now
                if self.input_hz > 0:
                    self.log_input()
            if now >= next_status:
                if now - rtf_w > 0.5:
                    rtf = (d.time - rtf_s) / (now - rtf_w) if d.time >= rtf_s else 1.0
                    rtf_w, rtf_s = now, d.time
                    self.rtf = rtf
                if self.clients:
                    await self.broadcast(self.status(rtf), binary=False)
                next_status = now + 0.2
            await asyncio.sleep(0.001)


# ---------------------------------------------------------------------- web
def make_app(sim: TeleopSim) -> web.Application:
    @web.middleware
    async def no_cache_app_js(request, handler):
        resp = await handler(request)
        if request.path.startswith("/static/") and "/vendor/" not in request.path:
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app = web.Application(middlewares=[no_cache_app_js])

    boot_id = str(int(time.time()))
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8").replace(
        "/static/main.js", f"/static/main.js?v={boot_id}")   # never run a stale cached client

    async def index(_):
        return web.Response(text=index_html, content_type="text/html",
                            headers={"Cache-Control": "no-store"})

    async def scene_json(_):
        return web.Response(body=sim.scene_gz, content_type="application/json",
                            headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=1 << 20)
        await ws.prepare(request)
        sim.clients.add(ws)
        peer = request.remote
        print(f"[ws] client connected: {peer} ({len(sim.clients)} total)")
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                t = data.get("type")
                if t == "input":
                    sim.latest_input = data
                    sim.latest_input_t = time.perf_counter()
                    sim.input_count += 1
                elif t == "ping":             # a client measuring its round-trip time
                    await ws.send_str(json.dumps({"type": "pong", "t": data.get("t")}))
                elif t == "track_log":        # a hand-tracking page's raw points (for tuning)
                    frames = data.get("frames")
                    if isinstance(frames, list) and len(msg.data) < 2_000_000:
                        with open(Path(sim.session.dir) / "hand_tracking.jsonl", "a", encoding="utf-8") as fh:
                            for fr in frames:
                                fh.write(json.dumps(fr, separators=(",", ":")) + "\n")
                elif t == "view":             # a monitor page's camera heading (MuJoCo frame)
                    try:
                        sim.view_yaw = float(data.get("yaw", 0.0))
                    except (TypeError, ValueError):
                        pass
                elif t == "keys":             # a monitor page's turn/tilt keys held: -1, 0, +1 each
                    try:
                        sim.rot_keys = {k: max(-1, min(1, int(data.get(k, 0)))) for k in ("turn", "pitch", "roll")}
                        sim.rot_keys_t = time.perf_counter()
                    except (TypeError, ValueError):
                        pass
                elif t == "home":             # the arm back to its start pose (a stuck, awkward pose)
                    if sim.task_game is not None and hasattr(sim.task_game, "home"):
                        sim.task_game.home()
                    else:
                        for s in S.SIDES:
                            sim.arms.start_homing(s)
                elif t == "task_ready":       # the candidate read the task's description: start it
                    if sim.task_game is not None and hasattr(sim.task_game, "task_ready"):
                        sim.task_game.task_ready()
                elif t == "end_task":         # the candidate ends the task early: "skip" or "finish"
                    if sim.task_game is not None and hasattr(sim.task_game, "end_task"):
                        sim.task_game.end_task(str(data.get("how", "finish")))
                elif t == "cmd" and sim.task_game is None:   # a candidate can't reset a task game
                    try:
                        sim.command(data.get("cmd", ""))
                    except ValueError as e:
                        print(f"[cmd] {e}")
        finally:
            sim.clients.discard(ws)
            print(f"[ws] client disconnected: {peer}")
        return ws

    # ---- control API (this PC only), for scripts
    def local_only(handler):
        async def wrapped(request):
            if request.remote not in ("127.0.0.1", "::1"):
                return web.json_response({"error": "the control API only accepts requests from this PC"},
                                         status=403)
            try:
                return await handler(request)
            except (ValueError, RuntimeError) as e:
                return web.json_response({"error": str(e)}, status=400)
        return wrapped

    async def api_status(_):
        return web.json_response(sim.status_dict())

    async def api_command(request):
        body = await request.json()
        msg = sim.command(str(body.get("cmd", "")))
        return web.json_response({"message": msg, "status": sim.status_dict()})

    app.router.add_get("/", index)
    app.router.add_get("/scene.json", scene_json)
    app.router.add_get("/ws", ws_handler)
    app.router.add_static("/static", WEB_DIR, show_index=False)
    app.router.add_get("/api/status", local_only(api_status))
    app.router.add_post("/api/command", local_only(api_command))

    async def start_sim(app_):
        app_["sim_task"] = asyncio.create_task(sim.run())

        def crashed(task):            # never let the sim loop die silently
            if not task.cancelled() and task.exception() is not None:
                import traceback
                traceback.print_exception(task.exception())
                sim.message = f"SIMULATION STOPPED: {task.exception()!r} (see the server window)"
        app_["sim_task"].add_done_callback(crashed)

    async def stop_sim(app_):
        app_["sim_task"].cancel()
        if sim.recorder.active:
            sim.save_episode(success=False)
        sim.recorder.wait()                   # finish writing episodes before exiting

    app.on_startup.append(start_sim)
    app.on_cleanup.append(stop_sim)
    return app


def lan_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ips)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=None, help="default 8443 (https) / 8080 (http)")
    p.add_argument("--http", action="store_true", help="serve plain HTTP (for adb reverse / localhost)")
    p.add_argument("--data-dir", default=str(S.ROOT / "data"),
                   help="root folder; episodes go to <data-dir>/<task>/<session>/")
    p.add_argument("--session", default="",
                   help="session folder name (default: date and time); reuse a name to add to it")
    p.add_argument("--operator", default=os.environ.get("USER") or os.environ.get("USERNAME", ""),
                   help="stored with every episode")
    p.add_argument("--no-preview", action="store_true", help="don't render an MP4 preview per episode")
    p.add_argument("--fps", type=float, default=30.0, help="recording rate (sim time)")
    p.add_argument("--control-hz", type=float, default=100.0)
    p.add_argument("--stream-hz", type=float, default=90.0)
    p.add_argument("--scale", type=float, default=1.0, help="hand->robot translation scale")
    p.add_argument("--task", choices=list(S.TASKS), default=S.DEFAULT_TASK,
                   help="blocks: pick-and-place into a bin; screen: the screening test (TEST_TELEOP)")
    p.add_argument("--randomize", type=float, default=0.05,
                   help="object xy jitter on reset [m]")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cameras", action="store_true", help="record camera images into episodes")
    p.add_argument("--camera-names", default="", help="comma list; default = all cameras")
    p.add_argument("--img-w", type=int, default=320)
    p.add_argument("--img-h", type=int, default=240)
    p.add_argument("--stream-cams", default="left_gripper_wrist_cam,head_cam,right_gripper_wrist_cam",
                   help="cameras shown as live screens in VR (comma list, '' to disable)")
    p.add_argument("--cam-stream-hz", type=float, default=15.0)
    p.add_argument("--input-timeout", type=float, default=0.35,
                   help="disengage arms if no controller data for this long [s]")
    p.add_argument("--exit-when-idle", type=float, default=0.0,
                   help="quit after this many minutes without any connected client (0 = never); "
                        "the screening lobby uses it so a simulator never outlives it")
    p.add_argument("--jpeg-quality", type=int, default=70)
    p.add_argument("--public-host", default=os.environ.get("TELEOP_PUBLIC_HOST", ""),
                   help="address(es) the headset uses to reach this machine, comma separated "
                        "(needed in Docker, where the container can't see the host's IP)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if sys.platform == "win32":
        # Windows wakes sleeping threads every 15.6 ms by default, so the sim loop's 1 ms sleep
        # took 15.6 ms: the headset got ~64 uneven updates a second instead of 90
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)

    if not S.UR5E_XML.exists() or not S.GRIPPER_XML.exists():
        sys.exit("Robot assets missing. Run:  python setup_assets.py")

    sim = TeleopSim(args)
    app = make_app(sim)
    public = [h.strip() for h in args.public_host.split(",") if h.strip()]
    ips = public + ["127.0.0.1"] if public else lan_ips()
    ssl_ctx = None
    if not args.http:
        from .certs import ensure_cert
        cert, key = ensure_cert(S.ROOT / "certs", ips)
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(cert, key)
    port = args.port or (8080 if args.http else 8443)
    scheme = "http" if args.http else "https"
    print("\n  Open on your Quest browser:")
    for ip in ips:
        if ip != "127.0.0.1":
            print(f"    {scheme}://{ip}:{port}")
    print(f"    {scheme}://localhost:{port}   (desktop / adb reverse)\n")
    if not args.http:
        print("  First visit: accept the self-signed certificate warning (Advanced -> Proceed).\n")
    web.run_app(app, host=args.host, port=port, ssl_context=ssl_ctx, print=None)


if __name__ == "__main__":
    main()
