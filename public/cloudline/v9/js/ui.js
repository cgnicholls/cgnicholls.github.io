// The words and buttons over the picture.
import { NAMES, VEIL } from './config.js';
const $ = s => document.querySelector(s), nf = new Intl.NumberFormat('en-GB');
const WHY = { bar: 'Tripped on a log', low: 'Bumped into a low tree', unit: 'Ran into a pile of logs', fall: 'Slipped between two rainbows' };
export class UI {
  constructor({ coarse }) {
    this.stage = $('#stage'); this.on = {}; this.view = 'load'; this.back = 'title'; this.since = 0; this.coarse = coarse; this.n = -1; this.d = -1; this.spot = [0, 0, 12];
    this.input(coarse);
    const set = (id, name, opts) => `<div><span>${name}</span>${opts.map(([v, t]) => `<button data-do="${id}" data-v="${v}">${t}</button>`).join('')}</div>`;
    for (const s of document.querySelectorAll('.set')) s.innerHTML = set('sound', 'Sound', [['1', 'On'], ['0', 'Off']]) + set('music', 'Music', [['1', 'On'], ['0', 'Off']]) + set('quality', 'Picture', [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']]) + '<p>Changing the picture setting reloads the game.</p><p class="rate"></p>';
    if (document.fullscreenEnabled) $('#full').hidden = false;
    this.stage.addEventListener('click', e => { const b = e.target.closest('[data-do]'); if (b) { this.act(b.dataset.do, b.dataset.v); b.blur(); } });
  }
  act(a, v) {
    if (a === 'options') { this.back = this.view; this.show('options'); } else if (a === 'credits') this.show('credits'); else if (a === 'back') this.show(this.view === 'credits' ? 'options' : this.back === 'options' ? 'title' : this.back); else if (a === 'reload') this.reload();
    else if (a === 'sound' || a === 'music') { if (v === undefined || (v === '1') !== this[a + 'On']) this.on[a] && this.on[a](); } else if (this.on[a]) this.on[a](v);
  }
  // the words follow whatever she is being played with: an iPad may have a keyboard, and a laptop a touch screen
  input(touch) { if (touch === this.said) return; this.said = this.coarse = touch; for (const p of document.querySelectorAll('.how')) p.textContent = touch ? 'Swipe left or right to change rainbows, up to leap, down to slide.' : 'Arrow keys or WASD: left and right to change rainbows, up to leap, down to slide. Escape pauses.'; }
  best(full, kids) { $('#best').textContent = [full && `Best run ${nf.format(full)} m`, kids && `Kids’ best ${nf.format(kids)} m`].filter(Boolean).join(' · '); }
  chip(name) { $('#rider').textContent = name; $('#chip').setAttribute('aria-label', name || 'Stars. Dress up'); }
  // the part of the screen that the tray leaves free: how large, and how far its middle lies from the middle of the screen
  free() { if (this.room) return this.room; const t = $('.robepanel'), W = this.w || 1, H = this.h || 1, a = t.offsetWidth, b = t.offsetHeight; if (!a) return { x: 0, y: 0, w: 1, h: 1 }; const wide = b > H * .9, top = 54 / H, w = wide ? a / W : 0, h = wide ? 0 : b / H; return this.room = { x: -w, y: h - top, w: 1 - w, h: 1 - h - top }; }
  toast(msg) { const t = $('#togo'); if (t) t.textContent = msg; }
  reload() { try { location.reload(); } catch { /* the frame said no */ } }
  size(w, h) { this.w = w; this.h = h; this.spot = this.room = null; }
  coinSpot() { if (!this.spot) { const b = $('.count img').getBoundingClientRect(), s = this.stage.getBoundingClientRect(); this.spot = [b.left - s.left + b.width / 2, b.top - s.top + b.height / 2, b.width * .376]; } return this.spot; }
  progress(p) { p = Math.max(0, Math.min(1, p)); $('.rail').style.setProperty('--p', `${(p * 100).toFixed(1)}%`); if (p > .94) $('#loadsay').textContent = 'Brushing her mane'; }
  trying() { $('#loadsay').textContent = 'Trying again with lighter graphics'; }
  ready() { this.stage.classList.add('live'); }
  show(view, o = {}) {
    this.view = view; this.since = performance.now(); this.stage.dataset.view = view; this.spot = this.room = null;
    if (view === 'over') this.over(o); else if (view === 'options' || view === 'pause') { this.status(); setTimeout(() => { if (this.view === view) this.status(); }, 1200); }
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  }
  status() { const t = this.on.rate ? this.on.rate() : ''; for (const p of document.querySelectorAll('.rate')) { p.textContent = t; p.hidden = !t; } }
  fail(msg, again, about = '') { this.show('fail'); $('#oops').textContent = msg; $('#about').textContent = about; $('#about').hidden = !about; $('.fail .row').hidden = !again; $('.fail .row').style.display = again ? '' : 'none'; }
  coins(n, quiet) { if (n === this.n) return; this.n = n; $('#coins').textContent = nf.format(n); this.spot = this.spot && String(n).length === this.len ? this.spot : null; this.len = String(n).length; if (quiet) return; const c = $('.count'); c.classList.remove('hit'); void c.offsetWidth; c.classList.add('hit'); }
  hearts(n, what) { const h = $('.hearts'); if (!what) { h.hidden = !n; } [...h.children].forEach((e, i) => { e.className = i < n ? (what === 'won' && i === n - 1 ? 'now' : '') : 'gone'; if (what === 'lost' && i === n) e.className = 'gone now'; }); }
  distance(s) { const d = Math.max(0, Math.floor(s / 5) * 5); if (d !== this.d) { this.d = d; $('#far').textContent = nf.format(d); } }
  hint(a, done) { const h = $('.hint'); if (!a) { h.classList.remove('on'); return; } h.dataset.a = a; h.lastElementChild.textContent = this.coarse ? { jump: 'Swipe up to leap', slide: 'Swipe down to slide', left: 'Swipe left', right: 'Swipe right' }[a] : { jump: 'Press up to leap', slide: 'Press down to slide', left: 'Press left', right: 'Press right' }[a]; h.classList.add('on'); }
  toggles({ sound, music }) { this.soundOn = sound; this.musicOn = music; for (const b of document.querySelectorAll('.set [data-do=sound]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === sound); for (const b of document.querySelectorAll('.set [data-do=music]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === music); }
  tier(name) { for (const b of document.querySelectorAll('.set [data-do=quality]')) b.setAttribute('aria-pressed', b.dataset.v === name); }
  over({ m, coins, best, record, why, kids, got, stops = [] }) {
    stops = stops.filter(s => s.type !== VEIL); $('#why').textContent = kids ? (record ? 'Your furthest gallop yet!' : 'What a gallop!') : WHY[why] || ''; $('#got').textContent = nf.format(coins); const b = $('#bestline'); b.textContent = record ? 'New best' : best > m ? `Best run ${nf.format(best)} m` : ''; b.className = record ? 'new' : '';
    $('#sum').textContent = [got.way && `${nf.format(got.way)} for the distance`, got.bunch && `${nf.format(got.bunch)} for flowers`, got.best && `${got.best} for a new best`].filter(Boolean).join(', '); $('.earned').hidden = !got.all; { const w = $('#won'), t0 = performance.now() + 500, T = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 900, bag = $('.bag'); w.textContent = '0'; bag.classList.remove('pop'); const f = () => { const k = Math.max(0, Math.min(1, (performance.now() - t0) / T)); w.textContent = nf.format(Math.round(got.all * k)); if (k < 1 && this.view === 'over') requestAnimationFrame(f); else bag.classList.add('pop'); }; f(); }
    const el = $('#dist'), t0 = performance.now(), T = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 850, up = () => { const k = Math.min(1, (performance.now() - t0) / T), e = 1 - (1 - k) ** 3; el.textContent = nf.format(Math.round(m * e)); if (k < 1 && this.view === 'over') requestAnimationFrame(up); }; up();
    // the stops this run passed, last few only when the screen is narrow
    const room = this.w < 520 ? 3 : 5, cut = stops.length > room, list = cut ? stops.slice(-room) : stops; const ol = $('#stops'); ol.replaceChildren(); if (cut) { const li = document.createElement('li'); li.className = 'more'; li.setAttribute('aria-label', `${stops.length - room} earlier places`); ol.append(li); }
    list.forEach((s, i) => { const li = document.createElement('li'), end = i === list.length - 1; li.textContent = NAMES[s.type]; if (end) { li.className = 'end'; li.style.setProperty('--p', `${Math.round(Math.max(.10, Math.min(.96, s.p)) * 100)}%`); li.append(document.createElement('i')); } ol.append(li); });
  }
}
