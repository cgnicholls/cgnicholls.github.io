// What this device can draw, learnt from what happened before. Most devices are simply given what their kind can take. One that has given
// up before, or that is known to be delicate, starts from what is known to work, tries at most one better thing each time the game is
// opened, and goes straight back if that fails. All of it stays on the device.
const LADDER = ['low', 'medium', 'tablet', 'high', 'ultra', 'max'], DAY = 864e5, rank = t => LADDER.indexOf(t);
export const RIBS = 8; // the rainbow is built up in this many steps (world.js)
export class Knows {
  constructor(store, made, now = Date.now()) {
    this.s = store; this.now = now; this.made = made; let c = store.get('can', null); if (!c || c.v !== 1) c = this.before(); this.c = c;
    const was = store.get('opening', null); store.set('opening', null); if (rank(was) >= 0) this.fail(was, '', 'broke down', 7); else this.save(); // the last start never got as far as a picture, and never said why
  }
  // versions 7 to 9 wrote down what failed in their own way
  before() {
    const get = k => this.s.get(k, null), fell = get('fell') || [], old = get('made') || '', c = { v: 1, good: null, no: {}, rib: null, ribNo: null, notes: [], was: fell.map(f => `${old} ${f}`) }; if (/^v[789]$/.test(old)) c.fresh = 1;
    if (fell.length) { this.s.set('quality', 'auto'); for (const f of fell) { const m = f.match(/rainbow (\d)$/); if (m) c.ribNo = Math.min(c.ribNo || 9, +m[1] + 2); else if (!/rpee$/.test(f) && !/^low/.test(f)) c.no[f.split(' ')[0]] = this.now + 90 * DAY; } }
    if (get('rainbow') > 0) c.rib = get('rainbow') + 2; if (c.ribNo && !(c.rib < c.ribNo)) c.rib = null; for (const k of ['fell', 'bad', 'rainbow', 'cap', 'proven', 'made']) this.s.set(k, null); return c;
  }
  save() { this.s.set('can', this.c); }
  shy(t) { return (this.c.no[t] || 0) > this.now; }
  get hurt() { return !!(this.c.notes.length || this.c.was.length || LADDER.some(t => this.shy(t))); }
  // what to start with. tries: how many times it has just given up. Answers with the level, how much of the rainbow, how far to go on adding to it, and whether to go carefully
  plan(guess, delicate, tries, chosen) {
    const c = this.c; if (c.fresh) { delete c.fresh; if (delicate) { chosen = null; this.s.set('quality', 'auto'); } this.save(); } // a level chosen while nothing worked says nothing
    if (!delicate && !this.hurt) return { tier: chosen || guess, rib: RIBS, climb: 0, wary: false };
    const most = rank(guess), base = LADDER[Math.min(most, rank(c.good ? c.good.tier : delicate ? 'low' : 'medium'))], top = c.ribNo ? c.ribNo - 1 : RIBS, have = Math.min(top, c.rib ?? (delicate ? 0 : RIBS)); let tier = base;
    if (tries > 1) tier = 'low'; else if (!tries) { const up = LADDER[Math.min(most, c.good ? rank(base) + 1 : Math.max(1, rank(base)))]; if (chosen) tier = chosen; else if (!this.shy(up)) tier = up; }
    return { tier, rib: have, climb: !tries && have < top ? top : 0, wary: true };
  }
  added(n) { this.c.rib = n; this.save(); } // this much of the rainbow went well
  seen(tier, rib) { this.c.good = { tier, rib }; this.save(); } // the finished picture has been seen
  fail(tier, kind, where, days = 90) {
    const c = this.c, m = where.match(/rainbow (\d)$/); c.notes = [...c.notes, `${tier} ${kind}, ${where}`.replace(' ,', ',')].slice(-6);
    if (m) { c.ribNo = +m[1]; if (!(c.rib < c.ribNo)) c.rib = c.ribNo - 1; } else { if (rank(tier) > 0) c.no[tier] = this.now + days * DAY; if (c.good && rank(c.good.tier) >= rank(tier)) c.good = rank(tier) > 0 ? { ...c.good, tier: LADDER[rank(tier) - 1] } : null; }
    this.save();
  }
  note(tier, kind, where) { this.c.notes = [...this.c.notes, `${tier} ${kind}, ${where}`].slice(-6); this.save(); } // only written down: the level itself is not to blame
  chose() { this.c.no = {}; this.save(); } // a level chosen by hand is given another chance
  get text() { const { notes, was } = this.c; return `${notes.length ? ` Gave up: ${notes.join('; ')}.` : ''}${was.length ? ` Before: ${was.join('; ')}.` : ''}`; }
}
