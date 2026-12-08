"""Checks for the lobby's attempts (join, resume, crash, retake) and the admin pages, on a temporary
data folder with a fake simulator (no worker process):
    python -m TEST_TELEOP.test_lobby

1. join gives a code; the same browser (cookie) goes back to it; another browser doesn't get it
2. a double click (5 joins with the same form) makes one attempt
3. a crash before the first scored game is free (void); after it, it counts; then the limit
4. allow retake adds one; admin changes only from the admin page; bad settings are refused
5. a broken hand-tracking log doesn't break the admin pages
6. a finished test whose simulator is gone is done, not abandoned
7. a person is shown by their best finished attempt while a retake is running
8. a lobby restart settles every 'playing' attempt (no simulator survives it)
9. numbers in the log that aren't finite never reach the admin JSON, and the verdict stays
10. bad settings are refused before anything is written; the admin is open only to this
    computer's own host name (DNS rebinding); a non-ASCII form id is no error
"""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from aiohttp import DummyCookieJar
from aiohttp.test_utils import TestClient, TestServer

from . import lobby as L
from . import recommend as R

failed = 0


def check(ok, what):
    global failed
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
    failed += not ok


class FakeWorker:
    """A simulator that is never started: alive until a test kills it."""
    all: dict = {}

    def __init__(self, code, c):
        self.code, self.dead, self.clients, self.last_seen = code, False, 0, 0.0
        self.url = "http://127.0.0.1:9"
        FakeWorker.all[code] = self

    def alive(self):
        return not self.dead

    async def ready(self, session, timeout=60.0):
        await asyncio.sleep(0.02)              # (lets concurrent joins overlap)
        return True

    def stop(self):
        self.dead = True


def results(code, **res):
    c = L.candidate(code)
    p = L.session_dir(code, c) / "screen" / "attempt" / "results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res), encoding="utf-8")
    return p.parent


def strict(text):
    """Parse as a browser does: NaN / Infinity aren't JSON."""
    return json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


FINISHED = dict(finished=True, finished_at="2026-01-01 10:00:00", scored_started=True, metrics={})


async def main():
    toml = L.cfg().path
    before = toml.read_bytes()
    try:
        with tempfile.TemporaryDirectory(prefix="lobby_test_") as tmp:
            await run(Path(tmp))
    finally:
        changed = toml.read_bytes() != before
        if changed:
            toml.write_bytes(before)                   # (a bug wrote it: put it back)
        check(not changed, f"{toml.name} is unchanged (the tests never write the real configuration)")


async def run(tmp):
    L.set_data_dir(tmp)
    L._save(L.SETTINGS, {"attempts_per_email": 2, "max_concurrent": 15, "idle_timeout_min": 20, "accepting": True})
    L.Worker = FakeWorker

    class Args:
        tunnel, port = False, 0
    client = TestClient(TestServer(L.make_app(Args())), cookie_jar=DummyCookieJar())
    await client.start_server()
    origin = str(client.make_url("/")).rstrip("/")
    try:
        await sections(tmp, client, origin, Args)
    finally:
        await client.close()


async def sections(tmp, client, origin, Args):
    if True:
        async def join(email, form_id="f", cookie=None, name="Ann"):
            r = await client.post("/join", data=dict(name=name, email=email, camera="on", consent="on", form_id=form_id),
                                  headers={"Cookie": f"{L.ATTEMPT_COOKIE}={cookie}"} if cookie else {},
                                  allow_redirects=False)
            loc = r.headers.get("Location", "")
            return (loc[len("/play/"):] if loc.startswith("/play/") else None), await r.text()

        async def admin_rows():
            r = await client.get("/admin/api")
            return r.status, ({x["id"]: x for x in (await r.json())["candidates"]} if r.status == 200 else {})

        print("1. join, resume, another browser")
        code, _ = await join("a@x.com", form_id="f1")
        check(code is not None and L.candidate(code)["status"] == "playing", f"join gives a code ({code})")
        again, _ = await join("a@x.com", form_id="f2", cookie=code)
        check(again == code, "the same browser (cookie) goes back to the running test")
        other, text = await join("a@x.com", form_id="f3")
        check(other is None and "open in another browser" in text, "another browser gets 'open in another browser', no code")

        print("2. a double click")
        codes = await asyncio.gather(*(join("b@x.com", form_id="same") for _ in range(5)))
        codes = {c for c, _ in codes}
        check(len(codes) == 1 and None not in codes and len(L.attempts_of("b@x.com")) == 1,
              f"5 joins with the same form: one attempt ({len(L.attempts_of('b@x.com'))})")

        print("3. crashes and the limit")
        c1, _ = await join("c@x.com", form_id="c1")
        FakeWorker.all[c1].dead = True                    # (crashed during practice)
        c2, _ = await join("c@x.com", form_id="c2")
        check(c2 and c2 != c1 and L.candidate(c1)["status"] == "void",
              "a crash before scoring, another browser: a fresh attempt, the old one void")
        results(c2, scored_started=True, phase="game1")
        FakeWorker.all[c2].dead = True                    # (crashed in a scored game)
        c3, _ = await join("c@x.com", form_id="c3")
        check(c3 and c3 != c2 and L.candidate(c2)["status"] == "abandoned" and L.counted(c2, L.candidate(c2)),
              "a crash after the scored start counts, and the next attempt starts")
        results(c3, scored_started=True, phase="game1")
        FakeWorker.all[c3].dead = True
        c4, text = await join("c@x.com", form_id="c4")
        check(c4 is None and "already taken" in text, "a third attempt is refused after 2 counted")
        r = await client.post(f"/admin/reset/{c3}", headers={"Origin": origin})
        check(r.status == 200, "allow retake (from the admin page)")
        c5, _ = await join("c@x.com", form_id="c5")
        check(c5 is not None, "after the retake one more attempt starts")

        print("4. admin changes")
        r = await client.post(f"/admin/reset/{c3}")
        check(r.status == 403, f"a POST without Origin (another site) is refused ({r.status})")
        r = await client.post("/admin/settings", json={"attempts_per_email": "abc"}, headers={"Origin": origin})
        check(r.status == 400, f"bad settings: 400 ({r.status})")

        print("5. a broken hand-tracking log (SEC-2)")
        lines = [json.dumps(dict(t=i * 0.033, d=1, lm=[0], lat=30, path="local")) for i in range(20)]
        lines += [json.dumps(dict(t=1, ev=["x"])), "[1, 2]", "\"text\"", json.dumps(dict(t="x", d=1)),
                  json.dumps(dict(t=2, lat="slow", lm=[0], d=1)), json.dumps(dict(t=2.1, dg=["x"], d=1))]
        q = None
        try:
            jl = tmp / "q" / "hand_tracking.jsonl"
            jl.parent.mkdir(parents=True)
            jl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            q = R.quality(jl)
        except Exception as e:                             # noqa: BLE001 (the check below reports it)
            print(f"        quality() raised {e!r}")
        check(q is not None and q["frames"] >= 20, "quality() skips the malformed lines")
        d, _ = await join("d@x.com", form_id="d1")
        folder = results(d, **FINISHED, scores={"overall": 70})
        (folder / "hand_tracking.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        L.update_candidate(d, status="done", finished="2026-01-01 10:00:00")
        st, rows = await admin_rows()
        check(st == 200 and rows.get("d@x.com", {}).get("overall") == 70, f"/admin/api answers with the log ({st})")
        r = await client.get("/admin/results.csv")
        check(r.status == 200, f"/admin/results.csv answers ({r.status})")
        r = await client.get(f"/admin/api/report/{d}")
        check(r.status == 200, f"/admin/api/report answers ({r.status})")
        d2, _ = await join("d2@x.com", form_id="d2")
        results(d2, **FINISHED, scores={"overall": 75})
        L.update_candidate(d2, status="done", finished="2026-01-01 10:00:00")
        orig = R.quality
        R.quality = lambda _: (_ for _ in ()).throw(TypeError("unhashable type: 'list'"))   # (any other bad input)
        try:
            st, rows = await admin_rows()
            d2row = rows.get("d2@x.com", {})
            check(st == 200 and d2row.get("overall") == 75 and d2row.get("verdict"),
                  f"an error in one attempt's tracking quality: /admin/api answers, the verdict stays ({st}, {d2row.get('verdict')})")
            r = await client.get(f"/admin/api/report/{d2}")
            check(r.status == 200, f"... and its report ({r.status})")
        finally:
            R.quality = orig

        print("6. finished, simulator gone (REV-3)")
        e1, _ = await join("e@x.com", form_id="e1")
        results(e1, **FINISHED, scores={"overall": 60})
        FakeWorker.all[e1].dead = True                    # (the lobby restarted before the reaper saw it)
        r = await client.get(f"/play/{e1}", headers={"Cookie": f"{L.ATTEMPT_COOKIE}={e1}"}, allow_redirects=False)
        c = L.candidate(e1)
        check(c["status"] == "done" and c["finished"], f"/play: done, not abandoned ({c['status']})")
        f1, _ = await join("f@x.com", form_id="f1")
        results(f1, **FINISHED, scores={"overall": 60})
        FakeWorker.all[f1].dead = True
        f2, _ = await join("f@x.com", form_id="f2", cookie=f1)
        c = L.candidate(f1)
        check(c["status"] == "done" and c["finished"] and f2 and f2 != f1,
              f"join: done, not abandoned ({c['status']}), the next attempt starts")

        print("7. ranked by the best finished attempt (REV-5)")
        g1, _ = await join("g@x.com", form_id="g1")
        results(g1, **FINISHED, scores={"overall": 80})
        L.update_candidate(g1, status="done", finished="2026-01-01 10:00:00")
        g2, _ = await join("g@x.com", form_id="g2", cookie=g1)
        _, rows = await admin_rows()
        g = rows.get("g@x.com", {})
        check(g.get("code") == g1 and g.get("overall") == 80, f"a retake in progress: still shown by the 80 ({g.get('overall')})")
        h1, _ = await join("h@x.com", form_id="h1")
        FakeWorker.all[h1].dead = True                    # (a dead 'playing' row, never reaped)
        st, rows = await admin_rows()
        h = rows.get("h@x.com", {})
        check(st == 200 and h.get("status") == "void" and not h.get("running"),
              f"a 'playing' row without a simulator, nothing scored: void, not live ({st}, {h.get('status')})")

        print("8. a lobby restart settles 'playing' attempts (REV-1)")
        k1, _ = await join("k@x.com", form_id="k1")
        results(k1, **FINISHED, scores={"overall": 65})
        m1, _ = await join("m@x.com", form_id="m1")
        results(m1, scored_started=True, phase="game1")
        n1, _ = await join("n@x.com", form_id="n1")
        for k in (k1, m1, n1):
            FakeWorker.all[k].dead = True                 # (the lobby crashed: its simulators with it)
        check(all(L.candidate(k)["status"] == "playing" for k in (k1, m1, n1)), "before the restart: still 'playing' in the database")
        client2 = TestClient(TestServer(L.make_app(Args())), cookie_jar=DummyCookieJar())
        await client2.start_server()
        try:
            got = {k: L.candidate(k)["status"] for k in (k1, m1, n1)}
            check(got == {k1: "done", m1: "abandoned", n1: "void"} and L.candidate(k1)["finished"],
                  f"after the restart: finished -> done, counted -> abandoned, else void ({list(got.values())})")
            r = await client2.get("/admin/api")
            k = {x["id"]: x for x in strict(await r.text())["candidates"]}.get("k@x.com", {})
            check(r.status == 200 and k.get("status") == "done" and k.get("overall") == 65 and k.get("verdict"),
                  f"its row: done, 65, a verdict ({k.get('status')}, {k.get('verdict')})")
            r = await client2.get(f"/admin/api/report/{k1}")
            rep = strict(await r.text())
            check(r.status == 200 and rep["candidate"]["status"] == "done" and rep["recommendation"].get("verdict")
                  and [a["status"] for a in rep["attempts"]] == ["done"],
                  f"its report: done (not 'Test in progress'), with a verdict ({rep['candidate']['status']})")
        finally:
            await client2.close()

        print("9. numbers that aren't finite in the tracking log (REV-2, SEC-9)")
        bad = [dict(t=i * 0.033, d=1, lm=[0], lat=30, path="local") for i in range(20)]
        bad += [dict(t=0.4, d=1, lm=[0], lat=float("inf")), dict(t=0.5, d=1, lm=[0], lat=float("nan")),
                dict(t=float("-inf"), d=1, lm=[0]), dict(t=float("nan"), d=1, lm=[0]),
                dict(t=1e308, d=1, lm=[0]), dict(t=-1e308, d=1, lm=[0]),
                dict(t=10 ** 400, d=1, lm=[0]), dict(t=0.6, d=1, lm=[0], lat=1e308),
                dict(t=0.7, d=1, lm=[0], lat=10 ** 400)]          # (too big for a float: OverflowError before)
        tiny = [dict(t=i * 5e-324, d=1, lm=[0], lat=30) for i in range(20)]    # (gaps of 5e-324 s: fps inf)
        for name, frames in (("p", bad), ("s", tiny)):
            p1, _ = await join(f"{name}@x.com", form_id=name)
            folder = results(p1, **FINISHED, scores={"overall": 55})
            (folder / "hand_tracking.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")
            L.update_candidate(p1, status="done", finished="2026-01-01 10:00:00")
            q = R.quality(folder / "hand_tracking.jsonl")
            check(q is not None and all(not isinstance(v, float) or v == v and abs(v) != float("inf") for v in q.values()),
                  f"{name}: quality() has only finite numbers ({q and {k: q[k] for k in ('fps', 'latency_ms', 'duration_s', 'setup_s')}})")
            r = await client.get("/admin/api")
            try:
                row_ = {x["id"]: x for x in strict(await r.text())["candidates"]}.get(f"{name}@x.com", {})
                check(r.status == 200 and row_.get("verdict"), f"{name}: /admin/api is strict JSON, the verdict stays ({row_.get('verdict')})")
            except ValueError as e:
                check(False, f"{name}: /admin/api is strict JSON ({e})")
            r = await client.get(f"/admin/api/report/{p1}")
            try:
                rep = strict(await r.text())
                check(r.status == 200 and rep["recommendation"].get("verdict"), f"{name}: its report is strict JSON, with a verdict")
            except ValueError as e:
                check(False, f"{name}: its report is strict JSON ({e})")

        check(strict(L.finite_json({"a": [float("inf"), float("nan")], "b": 1.5})) == {"a": [None, None], "b": 1.5},
              "finite_json: a NaN / Infinity anywhere is written as null")

        print("10. settings, the admin's host, odd form ids (BUG-1..4, SEC-10, SEC-11)")
        saved = L.SETTINGS.read_bytes()

        async def settings_post(data):
            r = await client.post("/admin/settings", data=data, headers={"Origin": origin, "Content-Type": "application/json"})
            return r.status
        for body in ("5", "null", "[1]", '"x"',
                     '{"pass_mark": "abc"}', '{"pass_mark": null}', '{"pass_mark": "nan"}', '{"pass_mark": NaN}',
                     '{"pass_mark": Infinity}', '{"pass_mark": 1e999}', '{"pass_mark": 1' + '0' * 400 + '}', '{"pass_mark": -1}', '{"pass_mark": 101}', '{"pass_mark": true}',
                     '{"must_complete": 5}', '{"must_complete": "sort"}', '{"must_complete": [1]}', '{"must_complete": ["nope"]}',
                     '{"accepting": "false"}', '{"accepting": 0}',
                     '{"attempts_per_email": 2.7}', '{"attempts_per_email": true}', '{"attempts_per_email": "2"}',
                     '{"idle_timeout_min": Infinity}', '{"max_concurrent": 1e400}',
                     '{"attempts_per_email": 3, "pass_mark": "abc"}', '{"attempts_per_email": 3, "must_complete": [1]}'):
            st = await settings_post(body)
            check(st == 400 and L.SETTINGS.read_bytes() == saved, f"settings {body}: 400, nothing written ({st})")
        st = await settings_post('{"attempts_per_email": 3, "accepting": false}')
        check(st == 200 and L.settings()["attempts_per_email"] == 3 and L.settings()["accepting"] is False, f"good settings are saved ({st})")
        await settings_post('{"attempts_per_email": 2, "accepting": true}')
        port = client.make_url("/").port
        r = await client.get("/admin/api", headers={"Host": f"evil.example:{port}"})
        check(r.status == 403, f"a request from this computer for another host name (DNS rebinding): refused ({r.status})")
        r = await client.post("/admin/settings", json={"accepting": False},
                              headers={"Host": f"evil.example:{port}", "Origin": f"http://evil.example:{port}"})
        check(r.status == 403 and L.settings()["accepting"] is True, f"... also a change ({r.status})")
        r = await client.get("/admin/api", headers={"Host": f"localhost:{port}"})
        check(r.status == 200, f"localhost is this computer ({r.status})")
        i1, _ = await join("i@x.com", form_id="\u00e9t\u00e9")
        r = await client.post("/join", data=dict(name="Ann", email="i@x.com", camera="on", consent="on", form_id="\u00fc"),
                              allow_redirects=False)
        text = await r.text()
        check(i1 and r.status == 200 and "open in another browser" in text, f"a non-ASCII form id: no error ({i1}, {r.status})")


asyncio.run(main())
print(f"\n{failed} FAILED" if failed else "\nall passed")
sys.exit(1 if failed else 0)
