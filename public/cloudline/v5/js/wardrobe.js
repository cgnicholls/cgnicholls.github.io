// The dressing-up screen and the list of riders: the words, tiles and buttons over the picture.
import { KINDS, find, has, stars, outfit } from './outfit.js';
import * as saves from './saves.js';
// bring a tab or tile into view by moving only the box that it is in
const reveal = (box, b, now) => { const m = 12, x = b.offsetLeft - m < box.scrollLeft ? b.offsetLeft - m : b.offsetLeft + b.offsetWidth + m > box.scrollLeft + box.clientWidth ? b.offsetLeft + b.offsetWidth + m - box.clientWidth : box.scrollLeft, y = b.offsetTop - m < box.scrollTop ? b.offsetTop - m : b.offsetTop + b.offsetHeight + m > box.scrollTop + box.clientHeight ? b.offsetTop + b.offsetHeight + m - box.clientHeight : box.scrollTop; if (x !== box.scrollLeft || y !== box.scrollTop) box.scrollTo({ left: x, top: y, behavior: now ? 'auto' : 'smooth' }); };
const $ = s => document.querySelector(s), nf = new Intl.NumberFormat('en-GB'), el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt !== undefined) e.textContent = txt; return e; };
const STAR = 'M12 1.9c.5 0 .9.3 1.1.7l2.5 5.3 5.8.8c1 .1 1.4 1.3.7 2l-4.2 4 1 5.8c.2 1-.8 1.7-1.7 1.3L12 19l-5.200 2.800c-.9.4-1.900-.3-1.700-1.300l1-5.800-4.200-4c-.7-.7-.3-1.900.7-2l5.800-.8 2.500-5.300c.2-.4.6-.7 1.100-.7z';
export const star = () => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS(s.namespaceURI, 'path'); s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('class', 'star'); s.setAttribute('aria-hidden', 'true'); p.setAttribute('d', STAR); s.append(p); return s; };
const order = KINDS.flatMap(k => k.items.map(t => `${k.id}:${t.id}`)), COLS = 10, ROWS = Math.ceil(order.length / COLS);
const pic = key => { const i = order.indexOf(key), e = el('span', 'pic'); e.style.backgroundPosition = `${(i % COLS) / (COLS - 1) * 100}% ${Math.floor(i / COLS) / (ROWS - 1) * 100}%`; return e; };
const face = kind => { const e = el('span', 'face'); e.style.backgroundPosition = `${KINDS.findIndex(k => k.id === kind) / (KINDS.length - 1) * 100}% 0`; return e; }; // one picture for each kind of thing, by itself
export class Wardrobe {
  // does: { wear(outfit), look(kind), cheer(kind), play(), note(what) }
  constructor(does) {
    this.does = does; this.kind = 'coat'; this.on = {}; this.key = null; this.shown = 0; const tabs = $('.tabs');
    for (const k of KINDS) { const b = el('button'); b.dataset.kind = k.id; b.setAttribute('role', 'tab'); b.setAttribute('aria-label', k.name); b.append(face(k.id), el('span', 'word', k.name.replace(' and tail', ''))); tabs.append(b); }
    tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { this.does.note('tap'); this.open(b.dataset.kind); } }); $('.things').addEventListener('click', e => { const b = e.target.closest('button'); if (b) this.pick(b.dataset.key); });
    $('#get').addEventListener('click', () => this.buy()); $('#earn').addEventListener('click', () => this.does.play());
    tabs.addEventListener('keydown', e => { const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (!d) return; e.preventDefault(); e.stopPropagation(); const i = (KINDS.findIndex(k => k.id === this.kind) + d + KINDS.length) % KINDS.length; this.open(KINDS[i].id); tabs.children[i].focus(); });
  }
  get r() { return saves.me(); }
  enter(kind) { this.on = outfit(this.r); this.key = null; this.fit(); this.purse(true); this.open(kind || this.kind); }
  // two rows of tiles, as large as the tray allows; at the side of a wide screen they find their own size
  fit() { const b = $('.things'); b.style.setProperty('--tile', `${Math.max(56, Math.floor((b.clientHeight - 22) / 2))}px`); }
  // is there something new that the stars would pay for?
  could() { const r = this.r, n = stars(r); return KINDS.some(k => k.items.some(t => t.price && t.price <= n && !has(r, `${k.id}:${t.id}`))); }
  // what she goes away in: anything tried on but not bought is put back
  leave() { this.key = null; return outfit(this.r); }
  open(kind) {
    if (this.key && !has(this.r, this.key)) this.on = outfit(this.r); this.kind = kind; const K = KINDS.find(k => k.id === kind), box = $('.things'); [...$('.tabs').children].forEach(b => { const on = b.dataset.kind === kind; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; if (on) reveal($('.tabs'), b); });
    box.replaceChildren(...K.items.map(t => { const key = `${kind}:${t.id}`, b = el('button', 'tile'); b.dataset.key = key; b.append(pic(key)); return b; })); box.scrollTo(0, 0); $('#kind').textContent = K.name; this.key = `${kind}:${this.on[kind]}`; this.does.wear(this.on); this.does.look(kind); this.draw(); const now = box.querySelector('.now'); if (now) reveal(box, now, true);
  }
  pick(key) { const t = find(key); this.key = key; this.on = { ...outfit(this.r), [t.kind]: t.id }; const mine = has(this.r, key); if (mine) saves.change(r => { r.wear = { ...r.wear, [t.kind]: t.id }; r.at = Date.now(); }); this.does.note(t.i ? 'try' : 'tap'); this.does.wear(this.on); this.does.cheer(t.kind, false); this.draw(); reveal($('.things'), $('.things .now')); }
  buy() {
    const t = find(this.key); if (!t || has(this.r, this.key) || stars(this.r) < t.price) return; saves.change(r => { r.own = [...r.own, t.key].sort(); r.wear = { ...r.wear, [t.kind]: t.id }; r.at = Date.now(); }); this.on = outfit(this.r); this.does.wear(this.on); this.does.note('buy'); this.does.cheer(t.kind, true); this.purse(); this.draw(); const b = $('.things .now'); if (b) { b.classList.add('won'); setTimeout(() => b.classList.remove('won'), 900); }
  }
  draw() {
    const r = this.r, n = stars(r); for (const b of $('.things').children) { const t = find(b.dataset.key), mine = has(r, t.key), on = b.dataset.key === this.key; b.classList.toggle('now', on); b.classList.toggle('mine', mine); b.setAttribute('aria-pressed', on); b.setAttribute('aria-label', `${t.name}${mine ? '' : `, ${t.price} stars`}`); let p = b.querySelector('.cost'); if (mine) p?.remove(); else { if (!p) { p = el('span', 'cost'); p.append(star(), el('b', '', nf.format(t.price))); b.append(p); } p.classList.toggle('dear', n < t.price); } }
    const t = find(this.key), mine = has(r, this.key), short = Math.max(0, t.price - n), deal = $('.deal'); $('#thing').textContent = t.name; deal.dataset.state = mine ? 'mine' : short ? 'short' : 'can'; $('#get').hidden = mine || short > 0; $('#earn').hidden = mine || !short; $('#cost').textContent = nf.format(t.price); $('#togo').textContent = mine || !short ? '' : `${nf.format(short)} more ${short === 1 ? 'star' : 'stars'} to go`; $('.save i').style.width = `${Math.min(100, n / Math.max(1, t.price) * 100)}%`; $('.save').hidden = mine || !short;
  }
  // the purse counts up or down to what is in it
  purse(now) { const to = stars(this.r), all = document.querySelectorAll('.purse b'), from = this.shown, t0 = performance.now(), id = this.count = (this.count || 0) + 1; this.shown = to; if (now || from === to || matchMedia('(prefers-reduced-motion: reduce)').matches) { for (const b of all) b.textContent = nf.format(to); return; } const f = () => { if (id !== this.count) return; const k = Math.min(1, (performance.now() - t0) / 700); for (const b of all) b.textContent = nf.format(Math.round(from + (to - from) * (1 - (1 - k) ** 3))); if (k < 1) requestAnimationFrame(f); }; f(); }
}
// --- who is riding -----------------------------------------------------------------------------------------------------------------------
export class Riders {
  constructor(does) { // does: { chosen(), note(what), out() }
    this.does = does; this.mode = 'list'; $('#names').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; does.note('tap'); if (b.dataset.id) { if (this.mode === 'remove') { this.ask(b.dataset.id); return; } const first = !saves.riders().find(k => k.id === b.dataset.id)?.r; saves.pick(b.dataset.id); this.greet(first); } else if (b.dataset.new) this.set('new'); });
    $('#log').addEventListener('submit', async e => { e.preventDefault(); const p = $('#pw'), b = $('#log .go'); if (!p.value) return p.focus(); b.disabled = true; $('#logsay').textContent = 'Checking…'; const no = await saves.login(p.value); b.disabled = false; if (no) { $('#logsay').textContent = no; p.select(); return; } p.value = ''; document.activeElement?.blur(); $('#logsay').textContent = ''; does.note('buy'); this.set('list'); });
    $('#new').addEventListener('submit', e => { e.preventDefault(); const i = $('#nick'); if (!saves.add(i.value)) return i.focus(); i.value = ''; document.activeElement?.blur(); does.note('buy'); this.greet(true); });
  }
  // someone new: may they have what was earned here before anyone logged in?
  greet(first) { if (first && saves.spare()) { $('#sure').textContent = `${saves.me().name} is just starting. Bring along the stars and things already earned on this device?`; this.set('bring'); } else this.done(); }
  done() { this.mode = 'list'; this.does.chosen(); }
  ask(id) { const k = saves.riders().find(k => k.id === id); if (!k) return; this.gone = id; $('#sure').textContent = `Remove ${k.name}? Their stars and outfits in Cloudline go too.`; this.set('sure'); }
  sure() { if (this.gone) saves.remove(this.gone); this.gone = null; this.set('list'); }
  set(mode) {
    const inn = saves.inside(), list = inn ? saves.riders() : [], own = list.filter(k => k.here); if (!inn) mode = 'out'; this.mode = mode; const s = $('.riders'); s.dataset.mode = mode; $('#ridehead').textContent = { out: 'Log in', new: 'A new rider', remove: 'Remove which rider?', bring: 'Hello!' }[mode] || 'Who’s riding?'; for (const e of s.querySelectorAll('[data-for]')) e.hidden = !e.dataset.for.split(' ').includes(mode);
    const box = $('#names'); box.replaceChildren(...(mode === 'remove' ? own : list).map(k => { const b = el('button', 'who'), on = outfit(k.r || { wear: {} }), n = el('span', 'purse wee'); b.dataset.id = k.id; b.append(pic(`coat:${on.coat}`), el('b', 'nick', k.name)); if (k.r) { n.append(star(), el('b', '', nf.format(stars(k.r)))); b.append(n); } if (k.id === saves.who()) b.setAttribute('aria-current', 'true'); return b; })); if (inn && mode === 'list') { const b = el('button', 'who fresh'); b.dataset.new = '1'; b.append(el('span', 'plus', '+'), el('b', 'nick', 'New rider')); box.append(b); }
    $('#dropone').hidden = mode !== 'list' || !own.length; $('#lentsay').textContent = inn && saves.lent() ? 'Logged in through one of the other games. Logging out here leaves them logged in.' : ''; $('#where').textContent = !inn ? '' : saves.reached() ? '' : 'The server can’t be reached just now. Everything is safe on this device and is sent when it can be.'; if (mode === 'new') setTimeout(() => $('#nick').focus(), 60);
  }
  wipe() { for (const i of ['names', 'sure', 'lentsay', 'where', 'rider']) { const e = $('#' + i); if (e) e.textContent = ''; } } // leave no name in the page either
}
