// The words and buttons over the picture.
import { VEIL } from './config.js';
import { need, levelOf } from './outfit.js';
import { pic, el as make } from './wardrobe.js';
const $ = s => document.querySelector(s), nf = new Intl.NumberFormat('en-GB');
const WHY = { bar: 'Tripped on a log', low: 'Bumped into a low tree', unit: 'Ran into a pile of logs', fall: 'Slipped between two rainbows' };
export class UI {
  constructor({ coarse }) {
    this.stage = $('#stage'); this.on = {}; this.view = 'load'; this.back = 'title'; this.since = 0; this.coarse = coarse; this.n = -1; this.d = -1; this.s = -1; this.spot = [0, 0, 12];
    this.input(coarse);
    const set = (id, name, opts) => `<div><span>${name}</span>${opts.map(([v, t]) => `<button data-do="${id}" data-v="${v}">${t}</button>`).join('')}</div>`;
    for (const s of document.querySelectorAll('.set')) s.innerHTML = set('sound', 'Sound', [['1', 'On'], ['0', 'Off']]) + set('music', 'Music', [['1', 'On'], ['0', 'Off']]) + set('quality', 'Picture', [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra'], ...(coarse ? [] : [['max', 'Max']])]) + '<p>Changing the picture setting reloads the game.</p><p class="rate"></p>';
    if (document.fullscreenEnabled) $('#full').hidden = false;
    this.stage.addEventListener('click', e => { const b = e.target.closest('[data-do]'); if (b) { this.act(b.dataset.do, b.dataset.v); b.blur(); } });
  }
  act(a, v) {
    if (a === 'options') { this.back = this.view; this.show('options'); } else if (a === 'credits') this.show('credits'); else if (a === 'back') this.show(this.view === 'credits' ? 'options' : this.back === 'options' ? 'title' : this.back); else if (a === 'reload') this.reload();
    else if (a === 'sound' || a === 'music') { if (v === undefined || (v === '1') !== this[a + 'On']) this.on[a] && this.on[a](); } else if (this.on[a]) this.on[a](v);
  }
  // the words follow whatever she is being played with: an iPad may have a keyboard, and a laptop a touch screen
  input(touch) { if (touch === this.said) return; this.said = this.coarse = touch; for (const p of document.querySelectorAll('.how:not(.win)')) p.textContent = touch ? 'Swipe left or right to change rainbows, up to leap, down to slide.' : 'Arrow keys or WASD: left and right to change rainbows, up to leap, down to slide. Escape pauses.'; }
  best(full, kids) { $('#best').textContent = [full && `Best run ${nf.format(full)} m`, kids && `Kids’ best ${nf.format(kids)} m`].filter(Boolean).join(' · '); }
  chip(name) { $('#rider').textContent = name; $('#chip').setAttribute('aria-label', name || 'Stars and level. Stable'); }
  // the part of the screen that the tray leaves free: how large, and how far its middle lies from the middle of the screen
  free() { if (this.room) return this.room; const t = $('.robepanel'), W = this.w || 1, H = this.h || 1, a = t.offsetWidth, b = t.offsetHeight; if (!a) return { x: 0, y: 0, w: 1, h: 1 }; const wide = b > H * .9, top = 54 / H, w = wide ? a / W : 0, h = wide ? 0 : b / H; return this.room = { x: -w, y: h - top, w: 1 - w, h: 1 - h - top }; }
  toast(msg) { const t = $('#togo'); if (t) t.textContent = msg; }
  reload() { try { location.reload(); } catch { /* the frame said no */ } }
  size(w, h) { this.w = w; this.h = h; this.spot = this.room = null; }
  coinSpot() { if (!this.spot) { const b = $('.count img').getBoundingClientRect(), s = this.stage.getBoundingClientRect(); this.spot = [b.left - s.left + b.width / 2, b.top - s.top + b.height / 2, b.width * .376]; } return this.spot; }
  progress(p) { p = Math.max(0, Math.min(1, p)); $('.rail').style.setProperty('--p', `${(p * 100).toFixed(1)}%`); if (p > .94) $('#loadsay').textContent = 'Brushing her mane'; }
  trying() { $('#loadsay').textContent = 'Going back to what works here'; }
  ready() { this.stage.classList.add('live'); }
  show(view, o = {}) {
    this.view = view; this.since = performance.now(); this.stage.dataset.view = view; this.spot = this.room = null;
    if (view === 'over') this.over(o); else if (view === 'options' || view === 'pause') { this.status(); setTimeout(() => { if (this.view === view) this.status(); }, 1200); }
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  }
  status() { const t = this.on.rate ? this.on.rate() : ''; for (const p of document.querySelectorAll('.rate')) { p.textContent = t; p.hidden = !t; } }
  fail(msg, again, about = '') { this.show('fail'); $('#oops').textContent = msg; $('#about').textContent = about; $('#about').hidden = !about; $('.fail .row').hidden = !again; $('.fail .row').style.display = again ? '' : 'none'; }
  coins(n, quiet) { if (n === this.n) return; this.n = n; $('#coins').textContent = nf.format(n); this.spot = this.spot && String(n).length === this.len ? this.spot : null; this.len = String(n).length; if (quiet) return; const c = $('.count'); c.classList.remove('hit'); void c.offsetWidth; c.classList.add('hit'); }
  // the stars this run has won so far. from: how far up the thing that won the newest one stands, in lines
  stars(n, from) { if (n === this.s) return; const more = n > this.s; this.s = n; $('#sofar').textContent = nf.format(n); const e = $('.sofar'); e.classList.remove('hit'); if (!more || !from) return; e.style.setProperty('--up', `${-from}em`); void e.offsetWidth; e.classList.add('hit'); }
  hearts(n, what) { const h = $('.hearts'); if (!what) { h.hidden = !n; } [...h.children].forEach((e, i) => { e.className = i < n ? (what === 'won' && i === n - 1 ? 'now' : '') : 'gone'; if (what === 'lost' && i === n) e.className = 'gone now'; }); }
  distance(s) { const d = Math.max(0, Math.floor(s / 5) * 5); if (d !== this.d) { this.d = d; $('#far').textContent = nf.format(d); } }
  hint(a, done) { const h = $('.hint'); if (!a) { h.classList.remove('on'); return; } h.dataset.a = a; h.lastElementChild.textContent = this.coarse ? { jump: 'Swipe up to leap', slide: 'Swipe down to slide', left: 'Swipe left', right: 'Swipe right' }[a] : { jump: 'Press up to leap', slide: 'Press down to slide', left: 'Press left', right: 'Press right' }[a]; h.classList.add('on'); }
  toggles({ sound, music }) { this.soundOn = sound; this.musicOn = music; for (const b of document.querySelectorAll('.set [data-do=sound]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === sound); for (const b of document.querySelectorAll('.set [data-do=music]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === music); }
  tier(name) { for (const b of document.querySelectorAll('.set [data-do=quality]')) b.setAttribute('aria-pressed', b.dataset.v === name); }
  // the bar fills with what this run was worth; each time it is full the level goes up, and whoever that level brings steps forward
  climb(a, b, come, still) {
    const box = $('#lev'), t0 = performance.now(), T = still ? 1 : 500 + 500 * Math.min(4, levelOf(b) - levelOf(a) + 1); let shown = levelOf(a); box.classList.remove('up'); const put = n => { const l = levelOf(n), lo = need(l), hi = need(l + 1); $('#levn').textContent = l; $('#lev .bar i').style.width = `${(n - lo) / (hi - lo) * 100}%`; $('#levsay').textContent = `${nf.format(Math.ceil(hi - n))} m to level ${l + 1}`; if (l !== shown) { shown = l; box.classList.remove('up'); void box.offsetWidth; box.classList.add('up'); this.on.levelup && this.on.levelup(); } };
    const card = $('#come'); if (a === b) { card.hidden = true; put(b); return; } const f = () => { const k = Math.min(1, (performance.now() - t0) / T), e = k * k * (3 - 2 * k); put(a + (b - a) * e); if (this.view !== 'over') return; if (k < 1) requestAnimationFrame(f); else if (come.length) { const x = come[come.length - 1], q = make('p'); q.append(make('b', '', come.map(c => c.name).join(' and ')), make('small', '', come.length > 1 ? 'have come to your stable' : `${x.sort === 'uni' ? 'A new unicorn' : x.kind === 'm' ? 'A new prince' : 'A new princess'} for your stable`)); card.replaceChildren(pic(`${x.sort}:${x.id}`), q); card.dataset.v = `${x.sort}:${x.id}`; card.hidden = false; this.on.came && this.on.came(); } }; f();
  }
  over({ m, coins, best, was, record, why, kids, got, stops = [], from = 0, to = 0, come = [] }) {
    stops = stops.filter(s => s.type !== VEIL); $('#why').textContent = kids ? (record ? 'Your furthest gallop yet!' : 'What a gallop!') : WHY[why] || ''; $('#bestline').textContent = record ? `Best before: ${nf.format(was)} m` : best > m ? `Best run: ${nf.format(best)} m` : '';
    // where the stars came from: one sum after another, each adding to what the run has won
    $('#wayof').textContent = `${nf.format(m)} m`; $('#bunchof').textContent = `${nf.format(coins)} ${coins === 1 ? 'flower' : 'flowers'}`; { const rows = [...$('#earned').children], rows_ = rows.splice(3), bag = rows_[0], n = [got.way, got.bunch, got.best], still = matchMedia('(prefers-reduced-motion: reduce)').matches, t0 = performance.now() + (still ? -1e5 : 650); rows[2].hidden = !got.best; bag.classList.remove('pop'); for (const r of rows) r.classList.add('wait');
      const f = () => { let all = 0, k = 1; rows.forEach((r, i) => { if (r.hidden) return; const t = (performance.now() - t0 - i * 620) / 480; k = Math.max(0, Math.min(1, t)); r.classList.toggle('wait', t < -.35); const x = Math.round(n[i] * k); all += x; r.querySelector('.n b').textContent = nf.format(x); }); $('#won').textContent = nf.format(all); if (k < 1 && this.view === 'over') requestAnimationFrame(f); else { if (all) bag.classList.add('pop'); if (this.view === 'over') this.climb(from, to, come, still); } }; this.climb(from, from, [], true); f(); }
    const el = $('#dist'), t0 = performance.now(), T = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 850, up = () => { const k = Math.min(1, (performance.now() - t0) / T), e = 1 - (1 - k) ** 3; el.textContent = nf.format(Math.round(m * e)); if (k < 1 && this.view === 'over') requestAnimationFrame(up); }; up();
    // the stops this run passed, last few only when the screen is narrow
    const room = this.w < 520 ? 3 : 5, cut = stops.length > room, list = cut ? stops.slice(-room) : stops; const ol = $('#stops'); ol.replaceChildren(); if (cut) { const li = document.createElement('li'); li.className = 'more'; li.setAttribute('aria-label', `${stops.length - room} earlier places`); ol.append(li); }
    list.forEach((s, i) => { const li = document.createElement('li'), end = i === list.length - 1; li.textContent = s.name; if (end) { li.className = 'end'; li.style.setProperty('--p', `${Math.round(Math.max(.10, Math.min(.96, s.p)) * 100)}%`); li.append(document.createElement('i')); } ol.append(li); });
  }
}
