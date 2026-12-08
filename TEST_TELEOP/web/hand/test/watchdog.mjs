// The hand tracking's watchdog (core.js _watchdog): it must never stall silently.
//   node TEST_TELEOP/web/hand/test/watchdog.mjs
import { HandControl } from '../core.js';

let T = 0, fails = 0;
const ok = (cond, what) => { console.log(`  ${cond ? 'ok  ' : 'FAIL'}  ${what}`); if (!cond) fails++; };
const trouble = [];
const hc = new HandControl({ send() {}, status: () => ({}), now: () => T, onTrouble: (w) => trouble.push(w) });
hc.running = true;
hc.path = 'worker';
hc._gen = 0;
hc._loop = () => {};                 // (start() makes the frame pump; no camera here)
hc.startedAt = hc.lastResultAt = hc.lastFrameAt = 0;

console.log('watchdog');
T = 2000; hc._watchdog();
ok(trouble.length === 0, 'frames and answers within 3 s: nothing to do');

T = 4000; hc._watchdog();
ok(trouble[0] === 'camera', 'no camera frame for 3 s: the page is told to open the camera again');
hc._watchdog();
ok(trouble.length === 1, '... once (not every second)');

// a new camera: frames again, but the tracker gives no answers
hc.setVideo({});
ok(hc._gen === 1 && hc.log.some(e => e.ev === 'camera_restart'), 'setVideo: a new pump, logged');
let restarts = 0;
hc._restartTracker = async (why) => { restarts++; hc._event('tracker_restart', { reason: why }); hc.lastResultAt = T; };
T += 1000; hc.lastFrameAt = T; hc._watchdog();
ok(restarts === 0, 'answers late by 1 s: no restart yet');
T += 3000; hc.lastFrameAt = T; hc._watchdog();
ok(restarts === 1, 'frames but no answer for 3 s: the tracker starts again');
hc._result = HandControl.prototype._result;
T += 1000; hc.lastFrameAt = T; hc._watchdog();
ok(restarts === 1, 'answers again after the restart: no second one');

hc.path = 'server';
T += 10000; hc.lastFrameAt = T; hc._watchdog();
ok(restarts === 1, 'tracking on the server: its socket handles a loss, no restart here');

globalThis.document = { hidden: true };
hc.path = 'worker';
T += 10000; hc._watchdog();
ok(trouble.length === 1 && restarts === 1, 'a background tab (no frames by design): no alarm');
delete globalThis.document;

console.log(fails ? `\n${fails} FAILED` : '\nall passed');
process.exit(fails ? 1 : 0);
