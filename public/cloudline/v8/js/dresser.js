// Puts an outfit on her: colours at once, and the things she wears as soon as they have been fetched.
import { Wear, SLOTS } from './wear.js';
import { Wings } from './wings.js';
import { MANE, lin } from './uni.js';
import { find } from './outfit.js';
const c = h => lin(parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)), manes = new Map(), HORN = { groove: [.90, .56, .60], main: [.94, .87, .84], glow: [1.2, .42, .80, .10] };
export class Dresser {
  constructor(world, uni, feather) { this.uni = uni; this.wear = new Wear(world, uni); this.wings = new Wings(world, uni, feather); this.now = {}; }
  // on: { coat: 'rose', mane: 'pearl', ... }. Comes back when everything is on
  async put(on) {
    const set = k => find(`${k}:${on[k]}`)?.set, u = this.uni, coat = set('coat'), mane = set('mane'), horn = set('horn'), hoof = set('hoof'); this.now = { ...on }; if (mane && !manes.has(mane)) manes.set(mane, { ...mane, base: c(mane.base), streaks: mane.streaks.map(c) });
    u.paint({ coat: { ...coat, a: c(coat?.a || '#ffffff'), b: coat?.b && c(coat.b) }, mane: mane ? manes.get(mane) : MANE, horn: horn ? { ...horn, groove: c(horn.groove), main: c(horn.main) } : HORN, hoof: hoof ? { a: c(hoof.a), k: 1 } : { a: [1, 1, 1], k: 0 } });
    const w = set('wings') || null; if (w !== this.w) { this.w = w; this.wings.wear(w); } u.tuck(!!set('crown')); await this.wear.dress(Object.fromEntries(SLOTS.map(k => [k, set(k) || null])));
  }
  step(dt) { this.wings.step(dt); }
  lod(k) { this.wear.lod(k); }
  prime(on) { this.wear.show(on); for (const o of this.wings.objs) o.visible = on || (this.wings.on && this.wings.seen); }
  set visible(v) { this.wear.visible = v; this.wings.visible = v; }
}
