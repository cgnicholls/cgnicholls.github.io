// The words and buttons over the picture.
import { STATION, BRICK, TUNNEL, BRIDGE } from './config.js';
const $ = s => document.querySelector(s), nf = new Intl.NumberFormat('en-GB'), PLACE = { [BRICK]: 'Foundry vaults', [STATION]: 'Marble Heights', [TUNNEL]: 'Ring tunnel', [BRIDGE]: 'Harbour bridge' };
const WHY = { bar: 'Tripped on a barrier', low: 'Caught by a gantry', unit: 'Ran into a roof unit', fall: 'Missed the next roof' };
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
  // the words follow whatever the game is being played with: an iPad may have a keyboard, and a laptop a touch screen
  input(touch) { if (touch === this.said) return; this.said = this.coarse = touch; for (const p of document.querySelectorAll('.how')) p.textContent = touch ? 'Swipe left or right to change trains, up to jump, down to slide.' : 'Arrow keys or WASD: left and right to change trains, up to jump, down to slide. Escape pauses.'; }
  status() { const t = this.on.rate ? this.on.rate() : ''; for (const p of document.querySelectorAll('.rate')) { p.textContent = t; p.hidden = !t; } }
  reload() { try { location.reload(); } catch { /* the frame said no */ } }
  size(w, h) { this.w = w; this.h = h; this.spot = null; }
  coinSpot() { if (!this.spot) { const b = $('.count img').getBoundingClientRect(), s = this.stage.getBoundingClientRect(); this.spot = [b.left - s.left + b.width / 2, b.top - s.top + b.height / 2, b.width * .47]; } return this.spot; }
  progress(p) { p = Math.max(0, Math.min(1, p)); $('.rail i').style.transform = `scaleX(${p})`; if (p > .94) $('#loadsay').textContent = 'Clearing the signals'; }
  ready() { this.stage.classList.add('live'); }
  show(view, o = {}) {
    this.view = view; this.since = performance.now(); this.stage.dataset.view = view; this.spot = null;
    if (view === 'title') $('#best').textContent = o.best ? `Best run ${nf.format(o.best)} m` : ''; else if (view === 'over') this.over(o); else if (view === 'options' || view === 'pause') { this.status(); setTimeout(() => { if (this.view === view) this.status(); }, 1200); }
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  }
  fail(msg, again, about = '') { this.show('fail'); $('#oops').textContent = msg; $('#about').textContent = about; $('#about').hidden = !about; $('.fail .row').hidden = !again; $('.fail .row').style.display = again ? '' : 'none'; }
  coins(n, quiet) { if (n === this.n) return; this.n = n; $('#coins').textContent = nf.format(n); this.spot = this.spot && String(n).length === this.len ? this.spot : null; this.len = String(n).length; if (quiet) return; const c = $('.count'); c.classList.remove('hit'); void c.offsetWidth; c.classList.add('hit'); }
  distance(s) { const d = Math.max(0, Math.floor(s / 5) * 5); if (d !== this.d) { this.d = d; $('#far').textContent = nf.format(d); } }
  hint(a, done) { const h = $('.hint'); if (!a) { h.classList.remove('on'); return; } h.dataset.a = a; h.lastElementChild.textContent = this.coarse ? { jump: 'Swipe up to jump', slide: 'Swipe down to slide', left: 'Swipe left', right: 'Swipe right' }[a] : { jump: 'Press up to jump', slide: 'Press down to slide', left: 'Press left', right: 'Press right' }[a]; h.classList.add('on'); }
  toggles({ sound, music }) { this.soundOn = sound; this.musicOn = music; for (const b of document.querySelectorAll('.set [data-do=sound]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === sound); for (const b of document.querySelectorAll('.set [data-do=music]')) b.setAttribute('aria-pressed', (b.dataset.v === '1') === music); }
  tier(name) { for (const b of document.querySelectorAll('.set [data-do=quality]')) b.setAttribute('aria-pressed', b.dataset.v === name); }
  over({ m, coins, best, record, why, stops = [] }) {
    $('#why').textContent = WHY[why] || ''; $('#got').textContent = nf.format(coins); const b = $('#bestline'); b.textContent = record ? 'New best' : best > m ? `Best run ${nf.format(best)} m` : ''; b.className = record ? 'new' : '';
    const el = $('#dist'), t0 = performance.now(), T = matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 850, up = () => { const k = Math.min(1, (performance.now() - t0) / T), e = 1 - (1 - k) ** 3; el.textContent = nf.format(Math.round(m * e)); if (k < 1 && this.view === 'over') requestAnimationFrame(up); }; up();
    // the stops this run passed, last few only when the screen is narrow
    const room = this.w < 520 ? 3 : 5, cut = stops.length > room, list = cut ? stops.slice(-room) : stops; const ol = $('#stops'); ol.replaceChildren(); if (cut) { const li = document.createElement('li'); li.className = 'more'; li.setAttribute('aria-label', `${stops.length - room} earlier stops`); ol.append(li); }
    list.forEach((s, i) => { const li = document.createElement('li'), end = i === list.length - 1; li.textContent = PLACE[s.type]; if (end) { li.className = 'end'; li.style.setProperty('--p', `${Math.round(Math.max(.10, Math.min(.96, s.p)) * 100)}%`); li.append(document.createElement('i')); } ol.append(li); });
  }
}
