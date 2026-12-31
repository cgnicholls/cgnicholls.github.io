// Story Detective: read a story, answer, then prove it by tapping the sentence that says so. Some things a story never tells you.
import { STORIES, PACKS, proof, clean, wordsIn } from './stories.js';
import { desk, answers, thing, onward, esc, mixR, fit } from './kit.js';
const by = Object.fromEntries(STORIES.map(s => [s.id, s])), TF = [['t', 'True'], ['f', 'False'], ['n', 'Can’t tell']];
/** The story on paper. Every word can be tapped to hear it. Returns the sentences as things to choose. */
export function paper(h, into, s, o = {}) {
  const e = h.el('div', 'paper'), t = h.el('div', 'text'); e.append(Object.assign(h.el('h3'), { textContent: s.title })); if (o.pic !== false) { const i = h.pic(s.pic); i.className = 'corner'; e.append(i); e.firstChild.style.paddingRight = '80px'; } e.append(t); into.append(e); const list = []; let k = 0, page = o.page;
  for (const p of s.paras) { const q = h.el('p'); let any = false; for (const x of p) { const i = k++; if (page && !page.includes(i)) continue; any = true; const n = h.el('span', 'sen', x.split(' ').map(w => `<span class="word" data-w="${clean(w)}">${esc(w)}</span>`).join(' ')); q.append(n, ' '); list.push(thing(h, n, i, { scrolls: true })); } if (any) t.append(q); }
  t.addEventListener('click', v => { const w = v.target.closest('.word'); if (!w || e.classList.contains('proving') || !w.dataset.w) return; w.classList.add('heard'); setTimeout(() => w.classList.remove('heard'), 1600); h.fresh(); h.S.say('w.' + w.dataset.w); o.heard?.(w.dataset.w); });
  new ResizeObserver(() => fit(t, o.max || 30, 19)).observe(t); return { e, t, list };
}
export default {
  id: 'detective', side: 'big', name: 'Story Detective', about: 'Read, answer, and prove it', PACKS, need: [10, 12], table: P => P ? .84 : .80,
  why: 'Reading comprehension: finding the evidence, working out what isn’t said, and knowing when a story doesn’t tell you.', away: 'After a page of any book, ask one question that starts with “How do you know…?” and let her find the words. Then make something up and ask, “True, false, or doesn’t it say?”',
  chat: ['which clue was the hardest to spot?', 'what might happen next in the story?', 'ask her something the story doesn’t tell you, and what she thinks the answer might be.'],
  LEVELS: [{ name: 'Short stories' }, { name: 'Longer stories, more clues' }, { name: 'Reading between the lines' }, { name: 'Tricky stories' }],
  LINES: { 'de.read': 'Read the story. If a word is tricky, tap it and I will say it.', 'de.prove': 'Now prove it! Tap the sentence that tells you.', 'de.proved': 'That’s the proof!', 'de.look': 'Not that one. Look back at the story.', 'de.notsen': 'That sentence doesn’t tell us. Look again.', 'de.near': 'It’s in one of these.', 'de.cant': 'Good thinking. The story doesn’t say.', 'de.says': 'The story says,', 'de.nosay': 'Look carefully. Does the story really tell you that?', 'de.done': 'Case closed, detective!' },
  after: (rec, t) => { const s = by[t.done[0]?.story]; return s ? `Case closed: ${s.title}.` : []; },
  make(lv, r = Math.random) { const s = mixR(STORIES.filter(x => x.lv === lv), r)[0], i = r() * s.q.length | 0; return { key: `${s.id}.${i}`, kind: s.q[i][0], story: s.id, i }; },
  plan(rec, day, r = Math.random) { const seen = s => s.q.reduce((n, _, i) => n + (rec.items[`${s.id}.${i}`]?.[0] || 0), 0) / s.q.length, last = s => Math.max(0, ...s.q.map((_, i) => rec.items[`${s.id}.${i}`]?.[2] || 0)), s = mixR(STORIES.filter(x => x.lv === rec.level), r).sort((a, b) => Math.round(seen(a)) - Math.round(seen(b)) || last(a) - last(b))[0]; let ids = s.q.map((_, i) => i); if (ids.length > 7) ids = mixR(ids, r).slice(0, 7).sort((a, b) => a - b); return [{ key: s.id + '.read', story: s.id, read: 1, lv: rec.level }, ...ids.map(i => ({ key: `${s.id}.${i}`, kind: s.q[i][0], story: s.id, i, lv: rec.level }))]; },
  async play(q, h) {
    const s = by[q.story], { S } = h; S.loadVoice('de-' + s.id); const p = h.folk[0] || h.person(h.pick(h.KINDS), 0); h.lead(p); h.write(s.title);
    if (q.read) { const d = desk(h, 'one'), pg = paper(h, d, s, { max: 34 }); h.ask('Read the story first', 'de.read'); await onward(h, pg.e, 'I’ve read it'); return { skip: true }; }
    const [type, text] = s.q[q.i], d = desk(h), pg = paper(h, d, s), side = h.el('div', 'side'), me = `de.${s.id}.q${q.i}`, tf = 'tfn'.includes(type), pi = proof(s, s.q[q.i]); d.append(side);
    side.append(h.el('div', 'q', (tf ? '<small>True, false, or can’t tell?</small>' : '') + esc(text))); h.later(me); const opts = tf ? answers(h, side, TF) : answers(h, side, mixR(s.q[q.i][2].map((x, i) => [i ? 'x' + i : 'yes', esc(x)])), 'stack'), right = tf ? type : 'yes'; const say = (t) => { const n = side.querySelector('.note') || h.el('div', 'note'); n.innerHTML = t; side.append(n); };
    const a = await h.choose(opts, right, { calm: true, wrong: async (it, m) => { if (m === 1) { if (type === 'n') h.talk('de.nosay'); else h.talk('de.look'); await h.wait(1.6); } else if (pi >= 0) { pg.list[pi].cls('found'); pg.list[pi].e.scrollIntoView({ block: 'nearest' }); h.talk('de.says', `de.${s.id}.s${pi}`); await h.wait(2.5); } } }); a.it.cls('yes'); opts.forEach(o => o !== a.it && o.cls('dim'));
    if (type === 'n') { say(esc(s.q[q.i][2])); h.talk('de.cant'); await onward(h, side, 'Next'); return { ...a, praised: true }; }
    if (type === 'w') { pg.list[pi].cls('found'); await h.wait(.5); return a; } if (pg.list[pi].e.classList.contains('found')) { await h.wait(1.2); return { ...a, praised: true }; }
    pg.e.classList.add('proving'); pg.list.forEach(l => l.cls('found', false)); say('<b>Now prove it.</b> Tap the sentence that tells you.'); h.talk('de.prove'); h.later('de.prove');
    const b = await h.choose(pg.list, pi, { calm: true, wrong: async (it, m) => { if (m === 1) h.talk('de.notsen'); else { h.talk('de.near'); pg.list.forEach(l => { if (Math.abs(l.k - pi) > 1) l.cls('dim'); }); } await h.wait(1); } });
    b.it.cls('found'); say(`<b>The proof:</b> ${esc(s.sens[pi])}`); await h.sayWait('de.proved', 2); return { ...a, ok: a.ok && b.ok, praised: true };
  }
};
