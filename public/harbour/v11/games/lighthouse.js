// Lighthouse Puzzles: six puzzles, six floors. Each one solved lights a window, and the last one lights the lamp.
import { BANK, bare } from './puzzles.js';
import { desk, answers, number, bars, esc, fit } from './kit.js';
const WIN = [.9001, .7829, .6658, .5488, .4318, .3149], WW = .1417, WH = .0688, LAMP = .1713, KEY = Object.fromEntries(Object.values(BANK).flat().map(q => [q.id, q]));
export function tower(h, lit) { const e = h.el('div', 'tower'), i = h.pic('lighthouse'); e.append(i); WIN.forEach((y, k) => { const w = h.el('i', 'win' + (k < lit ? ' on' : '')); w.style.cssText = `top:${y * 100}%;width:${WW * 100}%;height:${WH * 100}%`; e.append(w); }); const l = h.el('i', 'beam'); l.style.top = LAMP * 100 + '%'; e.append(l); e.light = n => { e.querySelectorAll('.win')[n]?.classList.add('on'); if (n >= 5) e.classList.add('lamp'); }; return e; }
const PACKS = Object.fromEntries([1, 2, 3, 4].map(l => ['lh-' + l, Object.fromEntries(BANK[l].map(q => ['lh.' + q.id, q.t.replace(/(\d+)p\b/g, '$1 pence').replace(/A star and a heart/, 'A star and a heart')]))]));
export default {
  id: 'lighthouse', side: 'big', name: 'Lighthouse Puzzles', about: 'Solve six to light the lamp', PACKS, need: [9, 11], rounds: 6, table: P => P ? .80 : .74,
  why: 'Problem solving: missing numbers, word problems with more than one step, and working things out from clues. This is what stretches the strongest children.', away: 'Make up a problem at dinner: “We’ve got twelve strawberries and four of us. Dad ate two before we started…” Ask her how she worked it out before you say if it’s right.',
  chat: ['ask her to explain one puzzle to you as if you’d never seen it.', 'can she make up a puzzle of her own for you?', 'did drawing it on paper help?'],
  LEVELS: [{ name: 'Missing numbers' }, { name: 'Story sums' }, { name: 'Two steps' }, { name: 'Clues and patterns' }, { name: 'Three steps and working backwards' }],
  LINES: { 'lh.miss': 'What is the missing number?', 'lh.look': 'Not yet. Here’s a picture to help.', 'lh.think': 'Not yet. Try this first.', 'lh.step': 'Let’s do it one step at a time.', 'lh.lit': 'Another light comes on!', 'lh.lamp': 'You lit the lamp! The ships can see the way home.', 'lh.paper': 'These are tricky, so have some paper and a pencil ready.' },
  make(lv, r = Math.random) { if (!lv) { const q = bare(r); return { key: '0.' + q.e.replace(/<[^>]*>/g, '_').replace(/ /g, ''), kind: q.k, q }; } const q = BANK[lv][r() * BANK[lv].length | 0]; return { key: q.id, kind: 't' + q.k, id: q.id }; },
  async play(q, h) {
    const x = q.q || KEY[q.id], { S } = h, n = h.done; if (q.id) S.loadVoice('lh-' + q.id[0]); const p = h.folk[0] || h.person(h.pick(h.KINDS), h.P ? .3 : 0); h.lead(p); h.write(n ? `${n} ${n === 1 ? 'light' : 'lights'} on. Keep climbing!` : 'Light up the lighthouse');
    const d = desk(h, 'light'), t = tower(h, n), page = h.el('div', 'paper'), text = h.el('div', 'text problem', q.q ? `<p class="sum">${x.e}</p>` : (x.big ? `<p class="sum">${x.big}</p>` : '') + `<p>${esc(x.t)}</p>`), help = h.el('div', 'help'); page.append(text, help); d.append(t, page); const side = h.el('div', 'side'); d.append(side); const me = q.q ? 'lh.miss' : 'lh.' + x.id; fit(text, h.P ? 32 : 34, 20);
    if (q.q) h.later(me), h.talk(me); else { h.later(me); h.talk(me); } const steps = [x.s].flat();
    const wrong = async (v, m) => { const pic = x.bars || x.b, tip = m => `<div class="note">${m}</div>`; help.innerHTML = ''; if (m === 1) { if (pic) { help.append(bars(h, pic)); h.talk('lh.look'); } else { help.innerHTML = tip(steps[0]); h.talk('lh.think'); } } else { if (pic) help.append(bars(h, pic)); help.insertAdjacentHTML('beforeend', tip(steps.slice(0, m === 2 ? 1 : 9).join('<br>') + (m > 3 ? `<br><b>The answer is ${x.a}.</b> Put it in.` : ''))); h.talk('lh.step'); } fit(text, h.P ? 30 : 32, 18); await h.wait(.8); };
    const r = x.o ? await h.choose(answers(h, side, x.o.map(o => [o, o])), x.a, { calm: true, wrong: (it, m) => wrong(it.k, m) }) : await number(h, side, x.a, { unit: x.u || '', wrong });
    t.light(n); S.lamp(); h.write(n >= 5 ? 'The lamp is lit!' : 'A light comes on!'); h.quiet(h.jump(p)); await h.sayWait(n >= 5 ? 'lh.lamp' : 'lh.lit', n >= 5 ? 5 : 2.5); if (n >= 5) await h.wait(1.4); return { ...r, praised: true };
  }
};
