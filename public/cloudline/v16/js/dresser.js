// Puts an outfit on her: colours at once, and the things she wears as soon as they have been fetched.
import { Wear, SLOTS } from './wear.js';
import { Wings } from './wings.js';
import { Rider } from './rider.js';
import { picture } from './assets.js';
import { MANE, lin } from './uni.js';
import { find, unicorn, look } from './outfit.js';
const c = h => lin(parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)), manes = new Map(), HORN = { groove: [.90, .56, .60], main: [.94, .87, .84], glow: [1.2, .42, .80, .10] };
export class Dresser {
  constructor(world, uni, tex) { const feather = tex.feather, faces = {}; this.uni = uni; this.rider = new Rider(world, uni, () => this.wear.load(), k => faces[k] ||= Promise.all(['a', 'b'].map(n => picture(`r/face_${k}_${n}.jpg`, { aniso: 8 }))).catch(e => { delete faces[k]; throw e; })); this.wear = new Wear(world, uni); this.wings = new Wings(world, uni, feather); this.now = {}; }
  // on: { coat: 'rose', mane: 'pearl', ... }. Comes back when everything is on
  // the colours alone, for painting any unicorn
  colours(on) {
    const own = (unicorn(on.uni) || unicorn('pearl')).own, set = k => on[k] === 'own' || on[k] === 'plain' ? own[k] : find(`${k}:${on[k]}`)?.set, coat = set('coat'), mane = set('mane'), horn = set('horn'), hoof = set('hoof'); if (mane && !manes.has(mane)) manes.set(mane, { ...mane, base: c(mane.base), streaks: mane.streaks.map(c) });
    return { coat: { ...coat, a: c(coat?.a || '#ffffff'), b: coat?.b && c(coat.b) }, mane: mane ? manes.get(mane) : MANE, horn: horn ? { ...horn, groove: c(horn.groove), main: c(horn.main) } : HORN, hoof: hoof ? { a: c(hoof.a), k: 1 } : { a: [1, 1, 1], k: 0 } };
  }
  async put(on) {
    const own = (unicorn(on.uni) || unicorn('pearl')).own, set = k => on[k] === 'own' || on[k] === 'plain' ? own[k] : find(`${k}:${on[k]}`)?.set, u = this.uni; this.now = { ...on }; u.paint(this.colours(on));
    const w = set('wings') || null; if (w !== this.w) { this.w = w; this.wings.wear(w); } u.tuck(!!set('crown')); await this.wear.dress(Object.fromEntries(SLOTS.map(k => [k, set(k) || null])));
  }
  // rider: { rider: 'mei', gown: 'sky', … }, or nobody
  async seat(on) { const rider = on.rider, l = look(on); this.up = rider; if (!l) { this.rider.asked = null; this.rider.hide(true); return; } await this.rider.dress(l); if (this.up === rider) this.rider.hide(!!this.off); }
  // in the stable the rider gets down while the unicorn is being looked after
  set away(v) { this.off = v; this.rider.hide(v || !look({ rider: this.up })); }
  step(dt) { this.wings.step(dt); this.rider.update(dt); }
  lod(k) { this.wear.lod(k); this.rider.lod(k); }
  prime(on) { this.wear.show(on); this.rider.show(on); for (const o of this.wings.objs) o.visible = on || (this.wings.on && this.wings.seen); }
  set visible(v) { this.wear.visible = v; this.wings.visible = v; this.rider.visible = v; }
}
