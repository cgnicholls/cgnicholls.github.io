// Tell me the story: put the pictures in order, hear the story, then tell it yourself. Later: choose how it ends, or how it began.
const mix = (a, r) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = r() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; }, pick = (a, r) => a[r() * a.length | 0];
const TALES = {
  egg: ['First, there was an egg.', 'Then the shell went crack!', 'Next, a little head popped out.', 'At the end, there was a fluffy duckling.'],
  apple: ['First, Bear had a big red apple.', 'Then Bear took a bite.', 'At the end, there was only an apple core.'],
  cake: ['First, Fox mixed some eggs in a bowl.', 'Then Fox had a lovely cake.', 'At the end, there were only crumbs!'],
  seed: ['First, Rabbit put some seeds in a pot.', 'Then Rabbit watered them, and a little shoot came up.', 'Next, the plant grew taller.', 'At the end, there were beautiful flowers.'],
  bath: ['First, the bucket was empty.', 'Then we poured in some water.', 'At the end, a little yellow duck went for a swim.'],
  boat: ['First, Koala saw a little boat.', 'Then Koala sailed across the water.', 'At the end, Koala put up a flag on the island.'],
  hat: ['First, Panda found a box.', 'Then Panda looked inside. It was a hat!', 'At the end, Panda put on the hat.'],
  day: ['First, the sun came up, and Penguin got up too.', 'Then Penguin played with a ball.', 'At the end, it was night, and Penguin fell asleep.'],
  ball: ['First, Panda was playing with a ball.', 'Oh no! The ball fell in the water.', 'Then Fox sailed out to get it.', 'At the end, they played together.'],
  kite: ['First, Kitten’s kite flew up, up, up.', 'Oh no! It got stuck in a tree.', 'Then Kitten climbed up a ladder.', 'At the end, Kitten had the kite back.']
};
const THREE = [['egg', 1, 3, 4], ['apple', 1, 2, 3], ['cake', 1, 2, 3], ['seed', 1, 3, 4], ['bath', 1, 2, 3]], MORE = [['boat', 1, 2, 3], ['hat', 1, 2, 3], ['day', 1, 2, 3], ['kite', 1, 2, 4], ['ball', 1, 2, 3]], FOUR = ['egg', 'seed', 'ball', 'kite'].map(k => [k, 1, 2, 3, 4]), ALL = Object.keys(TALES), last = k => TALES[k].length;
const make = (lv, r) => {
  if (lv < 3) { const [k, ...n] = pick([THREE, MORE, FOUR][lv], r); return { key: `${k}.${n.join('')}`, kind: k, tale: k, n, mixed: n.join() === mix(n, r).join() ? [...n.slice(1), n[0]] : null }; }
  const k = pick(ALL, r), n = Array.from({ length: last(k) }, (_, i) => i + 1), end = lv === 3, hole = end ? n.length - 1 : r() < .6 || n.length < 3 ? 0 : 1, others = mix(ALL.filter(x => x !== k), r).slice(0, 2).map(x => `st_${x}_${end ? last(x) : hole + 1}`); return { key: `${k}.${end ? 'end' : hole ? 'mid' : 'start'}`, kind: k, tale: k, n, hole, opts: mix([`st_${k}_${n[hole]}`, ...others], r) };
};
export default {
  id: 'story', name: 'Tell Me the Story', about: 'Put the pictures in order', fresh: 1, rounds: 3, make, table: P => P ? .66 : .70,
  why: 'Putting events in order and telling a story in full sentences.', away: 'After a trip or a meal, ask her to tell you what happened first, then what happened next, and how it ended. Bath, pyjamas, story, bed works well too.',
  chat: ['ask her to tell you one of the stories with no pictures: first, then, at the end.', 'what might happen next, after the story ends?', 'how did the animal in the story feel, and how can she tell?'],
  LEVELS: [{ name: 'Three pictures' }, { name: 'Three-picture adventures' }, { name: 'Four pictures' }, { name: 'How does it end?' }, { name: 'What came before?' }],
  LINES: { 'sto.q': 'These pictures are all mixed up. Which one comes first?', 'sto.next': 'What happens next?', 'sto.last': 'And how does it end?', 'sto.no1': 'Hmm. Something happens before that. Look again.', 'sto.no2': 'Not yet. That comes later. Look again.', 'sto.all': 'Let’s hear the whole story.', 'sto.you': 'Now you tell the story! Press the big tick when you have finished.', 'sto.end': 'How does the story end?', 'sto.start': 'How did the story begin?', 'sto.mid': 'What happened in the middle?', 'sto.other': 'That’s from a different story. Look at who is in the pictures.', 'sto.good': 'What a lovely story!', ...Object.fromEntries(ALL.flatMap(k => TALES[k].map((t, i) => [`sto.${k}${i + 1}`, t]))) },
  async play(q, h) {
    const { T, S } = h, n = q.n.length, z = Math.min(T.W / (n * 1.1), T.H * .47), y1 = T.y + T.H * .25, y2 = T.y + T.H * .77, top = h.row(n, y1, z, 1.07), src = i => `st_${q.tale}_${q.n[i]}`, line = i => `sto.${q.tale}${q.n[i]}`, placed = []; let ok = true, ms = 0, given;
    const p = h.folk[0] || h.person(h.pick(h.KINDS), 0); h.lead(p); const slots = top.map(([x, y, w], i) => { const s = h.box('slot', x, y, w * .96, w * .96, i + 1); s.style.fontSize = w * .42 + 'px'; return s; }), card = (k, x, y, w, o) => h.item(k, x, y, w, { cls: 'photo', far: 1, i: 2, ...o });
    if (q.hole == null) {
      const order = q.mixed ? q.mixed.map(v => q.n.indexOf(v)) : (() => { let a; do a = h.shuffle(q.n.map((_, i) => i)); while (a.every((v, i) => v === i)); return a; })(), low = h.row(n, y2, z, 1.07), its = order.map((v, i) => { const it = card(src(v), low[i][0], low[i][1], z * .94); it.at = v; return it; }); for (const [i, it] of its.entries()) { it.cls('far', false); S.pop(i); await h.wait(.18); }
      for (let i = 0; i < n; i++) { const left = its.filter(t => !placed.includes(t)), Q = !i ? 'sto.q' : i === n - 1 ? 'sto.last' : 'sto.next'; if (left.length > 1) { slots[i].classList.add('now'); h.ask(!i ? 'Which one comes first?' : 'What happens next?', Q === 'sto.last' ? 'sto.next' : Q); } let it = left[0]; if (left.length > 1) { const r = await h.choose(left, t => t.at === i, { wrong: async t => { h.talk(!i ? 'sto.no1' : 'sto.no2'); await h.wait(3); } }); it = r.it; ok = ok && r.ok; ms = Math.max(ms, r.ms); given ??= r.given; } placed.push(it); slots[i].classList.remove('now'); slots[i].style.opacity = 0; await it.to(top[i][0], top[i][1], top[i][2] * .94); S.thud(); await h.sayWait(line(i), 5); }
    } else {
      for (let i = 0; i < n; i++) if (i !== q.hole) { placed[i] = card(src(i), top[i][0], top[i][1], top[i][2] * .94, { tap: false }); placed[i].cls('far', false); S.pop(i); slots[i].style.opacity = 0; await h.wait(.2); } slots[q.hole].textContent = '?'; slots[q.hole].classList.add('now');
      const oz = Math.min(z, T.W / 3.3), low = h.row(3, y2, oz, 1.1), its = q.opts.map((k, i) => card(k, low[i][0], low[i][1], oz * .94)); for (let i = 0; i < n; i++) if (i !== q.hole) { placed[i].hop(); await h.sayWait(line(i), 5); } its.forEach((t, i) => t.cls('far', false)); const Q = q.hole === n - 1 ? ['How does the story end?', 'sto.end'] : q.hole ? ['What happened in the middle?', 'sto.mid'] : ['How did the story begin?', 'sto.start']; h.ask(...Q);
      const r = await h.choose(its, src(q.hole), { wrong: async () => { h.talk('sto.other'); await h.wait(3.4); } }); ok = r.ok; ms = r.ms; given = r.given; slots[q.hole].style.opacity = 0; its.forEach(t => t === r.it || t.cls('far')); placed[q.hole] = r.it; await r.it.to(top[q.hole][0], y1, top[q.hole][2] * .94); S.thud();
    }
    h.write('Let’s hear the whole story.'); await h.sayWait('sto.all', 3); const big = h.row(n, T.y + T.H * .42, Math.min(T.W / (n * 1.03), T.H * .82), 1.04); placed.forEach((t, i) => t.to(big[i][0], big[i][1], big[i][2] * .97)); await h.wait(.6);
    for (let i = 0; i < n; i++) { placed.forEach((t, j) => t.cls('soft', j !== i)); await h.sayWait(line(i), 5.5); await h.wait(.25); } placed.forEach(t => t.cls('soft', false));
    const tick = h.item(h.el('span', 'tick', '<svg viewBox="0 0 24 24"><path d="M5 12.5l5 5L19.5 7"/></svg>'), T.w - T.H * .13 - T.w * .02, T.y + T.H * .92, Math.min(T.H * .24, 96), { label: 'I have finished', i: 6 }); h.ask('Now you tell the story!', 'sto.you'); h.still(); await h.choose([tick], () => true); await h.sayWait('sto.good', 2.5); return { ok, ms, given, praised: true };
  }
};
