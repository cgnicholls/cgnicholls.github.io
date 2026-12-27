// Keeps the game in step with the screen: how far to move the world for each picture, whether to draw on every beat of the
// screen or on every other one, and how large a picture this device can draw in time.
const RATES = [240, 165, 144, 120, 100, 90, 75].map(r => 1000 / r), MAX = 1, MIN = .58; // the beats of fast screens, in milliseconds
const cap = (x, a, b) => x < a ? a : x > b ? b : x;
export class Pace {
  constructor() {
    this.T = 1000 / 60; this.every = 1; this.last = 0; this.phase = 0; this.raw = new Float64Array(72); this.n = 0; this.v = new Float64Array(72); this.guess = 0; this.mean = this.quick = 1000 / 60; this.hold = 1 / 60; // the beat, and what has been heard of it
    this.scale = 1; this.ceiling = 2; this.top = MAX; this.cost = null; this.saver = false; this.deaf = 0; this.onsize = null; this.bare = null; this.last1 = 0; // the size of the picture, and what is known about this device
    this.late = new Float64Array(64); this.nl = 0; this.clock = 0; this.quiet = 0; this.calm = 0; this.tries = 0; this.first = 0; this.from = 1; this.climbed = 99; this.kept = 0; this.running = false; this.shown = this.lost = this.ran = this.worst = 0; // how it is going, and how this run has gone
  }
  // a new run: count from here
  begin() { this.running = true; this.shown = this.lost = this.ran = this.worst = 0; }
  count(ms, late) { if (!this.running) return; this.shown++; this.ran += ms / 1000; if (late) { this.lost++; this.worst = Math.max(this.worst, ms - this.T * this.every); } }
  // how it is going, in words, for the options and pause screens
  say(when) {
    if (this.shown < 180) return ''; if (this.saver) return '30 pictures a second: all that this device gives the game just now, as in Low Power Mode.';
    const n = this.lost, C = this.cost, each = C && C.a < 200 ? `, about ${Math.max(1, Math.round(this.price()))} ms each` : '', late = n ? `${n > 999 ? 'Over 999' : n} came late ${when}, by ${Math.round(this.worst)} ms at most` : `None came late ${when}`;
    return `${Math.round(this.shown / this.ran)} pictures a second at ${this.scale > .985 ? 'full' : Math.round(this.scale * 100) + '%'} size${each}. ${late}.`;
  }
  // after a pause, or when something else has just held everything up: the next interval says nothing
  rest(s = .5) { this.last = 0; this.quiet = Math.max(this.quiet, this.clock + s); }
  // The browser is ready for a picture at `now`. How many seconds should the world move? None: let this beat pass.
  // Browsers announce a beat a few thousandths of a second early or late, and Safari more so. Moving the world by what the clock says
  // would pass that unevenness on to the picture, so it moves by whole beats, and the clock only corrects them gently.
  tick(now) {
    if (!this.last) { this.last = this.phase = now; return Math.min(this.T * this.every, 50) / 1000; } const x = now - this.last; this.last = now; if (x > 250) { this.count(x, true); this.phase = now; this.quiet = Math.max(this.quiet, this.clock + .5); return .05; }
    if (x > 0) this.hear(x); const { T, every } = this, e = now - this.phase; if (e < (every > 1 ? every - .45 : .3) * T) return 0; // too soon: the last picture has only just gone up
    const k = Math.max(every, Math.floor(e / T + .42)), r = e - k * T, fix = cap(r * .04, -.4, .4), d = k * T / 1000; this.phase = Math.abs(r) > T ? now : this.phase + k * T + fix; this.clock += d; this.hold += (Math.min(d, .05) - this.hold) * .05; this.count(k * T, k > every); if (k > every) { this.late[this.nl++ & 63] = this.clock; this.calm = 0; } else this.calm += d;
    return Math.min(k * T + fix, 50) / 1000;
  }
  // learn the beat of the screen from the spacing of the last few dozen calls. Calls can be missed but never come too soon, so the quick ones tell
  hear(x) {
    this.raw[this.n++ % 72] = x; if (this.n < 24 || this.n % 24) return; const n = Math.min(this.n, 72), v = this.v.subarray(0, n); v.set(this.raw.subarray(0, n)); v.sort(); let sum = 0; for (const a of v) sum += a; const mean = this.mean = sum / n, quick = this.quick = v[Math.floor(n * .1)]; let T = 1000 / 60;
    if (mean < 15.4) { const most = Math.min(mean * 1.04, quick * 1.14); T = RATES[0]; for (const a of RATES) if (a <= most) T = a; } else { let beats = 0; for (const a of v) beats += Math.max(1, Math.round(a / T)); const fit = sum / beats; if (fit > 15.5 && fit < 25) T = fit; else if (fit >= 25) return; }
    if (Math.abs(T / this.T - 1) < .03) { this.guess = 0; this.T += (T - this.T) * .2; return; } if (Math.abs(T / this.guess - 1) > .03) { this.guess = T; return; } // a different beat: believe it the second time
    this.guess = 0; this.T = T; this.plan();
  }
  // what one picture costs on this device, measured while the game loads: a milliseconds whatever its size, and b more at full size
  know(a, b, before = 0) { this.cost = { a, b }; this.last1 = before; this.plan(); } // before: the size that held steady last time, if any
  price(s = this.scale) { const C = this.cost; return C ? C.a + C.b * s * s : 0; }
  // The largest picture that leaves this device a quarter of the time to spare. A fast screen gets every beat if that costs little sharpness;
  // otherwise every other one
  plan() {
    const C = this.cost, fit = ms => !C ? 1 : C.a >= ms ? MIN : cap(Math.sqrt((ms - C.a) / Math.max(C.b, .01)), MIN, MAX); this.every = this.T < 12 && fit(this.T * .8) < .8 ? 2 : 1; let s = fit(this.T * this.every * .74); this.top = fit(this.T * this.every * .85); if (this.last1) { s = cap(this.last1 * 1.04, s * .86, s * 1.12); this.top = Math.max(this.top, s); }
    this.ceiling = 2; this.tries = 0; this.saver = false; this.set(s); this.quiet = this.clock + .5;
  }
  set(s) { s = cap(s, MIN, MAX); if (Math.abs(s - this.scale) < .004) return; this.scale = s; this.onsize && this.onsize(s); }
  since(s) { let c = 0; const a = Math.max(this.clock - s, this.quiet); for (let i = 0; i < 64; i++) if (this.late[i] > a) c++; return c; }
  // Called for each picture. What the eye catches is a picture that comes late, so those are counted. One is forgiven; a trickle is
  // answered with a slightly smaller picture, which costs nothing to change; and if that does not help, the picture was not to blame
  watch(dt) {
    this.climbed += dt; this.kept += dt; if (this.clock < this.quiet) return; const thirty = Math.abs(this.mean - 1000 / 30) < 1.6 && this.quick > 30, easy = this.cost && this.price() < this.T * this.every * .5;
    // a phone that is saving power, and a page inside another page before its first tap, are given 30 pictures a second, evenly, whatever is asked of them. A smaller picture would be no help
    if (thirty && (easy || this.tries > 1)) { if (!this.saver) { this.saver = true; this.set(Math.max(this.tries ? this.from : this.scale, .9)); this.tries = 0; } this.deaf = this.clock + 1; return; } this.saver = false; if (this.clock < this.deaf) return;
    const one = this.since(1), four = this.since(4), fast = this.T < 12 && this.every === 1;
    if (one >= (easy ? 9 : 5) || four >= (easy ? 12 : 5) || (!easy && this.since(12) >= 9)) {
      const rate = Math.max(one, four / 4), slip = this.climbed < 14; if (!this.tries++) { this.first = rate; this.from = this.scale; } if (slip) { this.ceiling = this.scale * .97; this.kept = 0; } this.climbed = 99; this.quiet = this.clock + .6;
      if (fast && this.scale < .87) { this.every = 2; this.ceiling = 2; this.tries = 0; this.top = MAX; this.set(MAX); return; } // a fast screen that cannot be filled: every other beat, evenly
      if (this.tries > 3 && rate > this.first * .7) { this.deaf = this.clock + 45; this.tries = 0; this.set(this.from); return; } // no better for it
      if (this.scale <= MIN + .01) { if (this.bare) { const f = this.bare; this.bare = null; f(); this.quiet = this.clock + 1.5; } else if (this.T < 12.5 && this.every === 1) { this.every = 2; this.set(.8); } return; }
      this.set(this.scale * (slip ? .93 : one >= 15 ? .80 : one >= 8 ? .86 : one >= 5 ? .92 : .95)); return;
    }
    if (this.calm > 6) this.tries = 0; if (this.kept > 240) { this.ceiling = 2; this.kept = 0; } if (this.calm > 25 && this.scale > this.top - .01 && this.top < MAX) this.top = Math.min(MAX, this.top + .04); /* better than it looked at first */ if (this.calm > 12 && this.scale < this.top && this.climbed > 12) { const s = Math.min(this.top, this.scale * 1.05); if (s < this.ceiling * .985) { this.climbed = 0; this.set(s); this.quiet = this.clock + .3; } }
  }
}
