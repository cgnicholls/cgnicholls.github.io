{
const $ = q => document.querySelector(q);
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const wait = ms => new Promise(r => setTimeout(r, ms));
const store = {
  get(k, d) { try { const v = JSON.parse(localStorage.getItem('coup.' + k)); return v ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('coup.' + k, JSON.stringify(v)); } catch {} },
};

// ---------- the five roles ----------
const ROLE = [
  { n: 'Duke', c: '#6b4aa3', does: 'Tax: take 3 coins. Blocks Foreign Aid.' },
  { n: 'Assassin', c: '#5f6b78', does: 'Assassinate: pay 3 coins, your opponent loses a card. Contessa blocks it.' },
  { n: 'Captain', c: '#2f80c2', does: 'Steal: take 2 coins from your opponent. Blocks stealing.' },
  { n: 'Ambassador', c: '#d9932a', does: 'Exchange: draw 2 cards, keep the best, return 2. Blocks stealing.' },
  { n: 'Contessa', c: '#c13450', does: 'Blocks assassination.' },
];
const ART = [
  // Duke: coronet, beard, ermine
  `<path fill="#f6efe4" d="M8 124Q12 88 50 84Q88 88 92 124Z"/><path fill="#d5c8ba" d="M62 86Q88 90 92 124H70Z"/><path fill="#4b2f7d" d="M36 124L50 92L64 124Z"/><path stroke="#2a1218" stroke-width="3" stroke-linecap="round" d="M20 106v5M29 97v5M31 114v4M71 114v4M74 98v5M82 108v5"/><ellipse cx="50" cy="60" rx="17" ry="20" fill="#eab58f"/><path fill="#cc8f6d" d="M52 40Q67 44 67 60Q66 78 52 80Q60 62 52 40Z"/><path fill="#5b3622" d="M33 60Q34 98 50 98Q66 98 67 60Q62 72 50 71Q38 72 33 60Z"/><path fill="#8a5a3c" d="M42 71Q50 67 58 71Q50 76 42 71Z"/><path fill="#2a1218" d="M40 56h6v3h-6zM54 56h6v3h-6z"/><path fill="#efb83c" d="M30 46L27 23L39 35L50 17L61 35L73 23L70 46Q50 40 30 46Z"/><path fill="#b97e12" d="M50 17L61 35L73 23L70 46Q62 43 54 42Z"/><circle cx="50" cy="36" r="4" fill="#cf3a22"/>`,
  // Assassin: hood, shadowed face, dagger
  `<path fill="#1b1d25" d="M6 124Q8 84 28 66Q30 28 50 12Q70 28 72 66Q92 84 94 124Z"/><path fill="#31353f" d="M50 12Q70 28 72 66Q92 84 94 124H72Q74 70 50 12Z"/><path fill="#07080b" d="M34 62Q34 34 50 30Q66 34 66 62Q62 84 50 88Q38 84 34 62Z"/><path fill="#e9e3d4" d="M39 57Q44 54 48 59Q43 62 39 57ZM52 59Q56 54 61 57Q57 62 52 59Z"/><path fill="#a02a2a" d="M34 68Q50 76 66 68Q62 86 50 89Q38 86 34 68Z"/><path fill="#e6ecf0" d="M47 92h6v22l-3 9l-3-9z"/><path fill="#a9b5bd" d="M50 92h3v22l-3 9z"/><path fill="#efb83c" d="M39 88h22v5H39z"/><path fill="#7b4a22" d="M47.500 76h5v12h-5z"/><circle cx="50" cy="75" r="3.500" fill="#efb83c"/>`,
  // Captain: bicorne, moustache, epaulettes
  `<path fill="#173a63" d="M10 124Q12 90 50 86Q88 90 90 124Z"/><path fill="#0f2947" d="M62 88Q88 92 90 124H70Z"/><path fill="#f6efe4" d="M40 87L50 124L60 87Z"/><path stroke="#efb83c" stroke-width="2.500" d="M38 98h-8M39 107h-9M62 98h8M61 107h9"/><ellipse cx="19" cy="98" rx="12" ry="6" fill="#efb83c"/><ellipse cx="81" cy="98" rx="12" ry="6" fill="#b97e12"/><ellipse cx="50" cy="62" rx="17" ry="20" fill="#d99b74"/><path fill="#b9774f" d="M52 42Q67 46 67 62Q66 80 52 82Q60 64 52 42Z"/><path fill="#2a1218" d="M39 58h7v3h-7zM54 58h7v3h-7zM33 72Q41 65 50 70Q59 65 67 72Q58 78 50 73Q42 78 33 72Z"/><path fill="#0f2038" d="M14 50Q20 16 50 12Q80 16 86 50Q50 34 14 50Z"/><path fill="none" stroke="#efb83c" stroke-width="3" d="M15 48Q50 32 85 48"/><circle cx="50" cy="27" r="6.500" fill="#cf3a22"/><circle cx="50" cy="27" r="3" fill="#f6efe4"/>`,
  // Ambassador: feathered cap, ruff, sealed letter
  `<path fill="#23525a" d="M10 124Q12 92 50 86Q88 92 90 124Z"/><path fill="#17393f" d="M62 88Q88 92 90 124H70Z"/><path fill="#fffaf0" d="M24 88Q30 76 50 78Q70 76 76 88Q72 98 50 96Q28 98 24 88Z"/><path stroke="#d2c4b2" stroke-width="2" d="M34 80l-3 13M42 79l-2 16M50 79v17M58 79l2 16M66 80l3 13"/><ellipse cx="50" cy="58" rx="16" ry="19" fill="#8d5a3b"/><path fill="#6f432a" d="M52 40Q66 44 66 58Q65 74 52 77Q60 60 52 40Z"/><path fill="#1a0f0c" d="M40 55h6v3h-6zM54 55h6v3h-6zM42 66Q50 72 58 66Q50 80 42 66Z"/><path fill="#8c2438" d="M28 46Q28 24 52 24Q76 26 74 44Q52 36 28 46Z"/><path fill="#f6efe4" d="M66 32Q84 4 94 12Q92 34 70 40Z"/><path stroke="#cbbba6" stroke-width="2" d="M69 37Q80 24 91 14"/><g transform="rotate(-9 50 112)"><path fill="#fff4dc" d="M30 100h40v26H30z"/><path fill="none" stroke="#c9ae86" stroke-width="2" d="M30 100l20 14l20-14"/><circle cx="50" cy="114" r="5.500" fill="#cf3a22"/></g>`,
  // Contessa: swept hair, tiara, fan
  `<path fill="#7a1730" d="M12 124Q14 92 50 88Q86 92 88 124Z"/><path fill="#5b0f23" d="M62 90Q86 94 88 124H70Z"/><path fill="#3c1a14" d="M24 62Q14 14 50 12Q86 14 76 62Q78 84 64 88H36Q22 84 24 62Z"/><path fill="#5d2b1f" d="M30 40Q36 20 52 19Q40 28 38 48Z"/><path fill="#f0c3a2" d="M42 76h16v16q-8 7-16 0z"/><ellipse cx="50" cy="58" rx="16" ry="20" fill="#f4cbab"/><path fill="#d79f7f" d="M52 38Q66 42 66 58Q65 76 52 78Q60 60 52 38Z"/><path fill="#2a1218" d="M39 55Q43 51 47 55Q43 58 39 55ZM53 55Q57 51 61 55Q57 58 53 55Z"/><path fill="#b8213f" d="M45 69Q50 66 55 69Q50 74 45 69Z"/><path fill="none" stroke="#efb83c" stroke-width="3.500" d="M32 40Q50 26 68 40"/><circle cx="50" cy="30" r="4" fill="#fff4dc"/><circle cx="33" cy="70" r="3" fill="#efb83c"/><circle cx="67" cy="70" r="3" fill="#efb83c"/><path fill="#f7e3cf" d="M20 124Q14 96 32 88Q50 90 56 106L38 124Z"/><path stroke="#c13450" stroke-width="2.500" d="M36 122L20 104M36 122L26 93M36 122L36 89M36 122L46 94M36 122L54 103"/>`,
];
const cardSvg = r => r < 0
  ? `<svg viewBox="0 0 100 140" role="img" aria-label="Face-down card"><rect width="100" height="140" rx="9" fill="#8c2438"/><path fill="#6f1a2c" d="M50 14L88 70L50 126L12 70Z"/><path fill="none" stroke="#e8ae34" stroke-width="3" d="M50 24L80 70L50 116L20 70Z"/><path fill="#e8ae34" d="M50 48L54 65L70 70L54 75L50 92L46 75L30 70L46 65Z"/><rect x="5" y="5" width="90" height="130" rx="6" fill="none" stroke="#e8ae34" stroke-width="2"/></svg>`
  : `<svg viewBox="0 0 100 140" role="img" aria-label="${ROLE[r].n}"><rect width="100" height="140" rx="9" fill="${ROLE[r].c}"/><circle cx="50" cy="56" r="44" fill="#fff" opacity=".17"/>${ART[r]}<path fill="#fff7ec" d="M0 122H100V131Q100 140 91 140H9Q0 140 0 131Z"/><text x="50" y="135.500" text-anchor="middle" font-size="${ROLE[r].n.length > 8 ? 14 : 16}" font-weight="800" font-family="Alegreya Sans,sans-serif" fill="#2a1218">${ROLE[r].n}</text></svg>`;
const card = (r, lost) => `<span class="card${lost ? ' lost' : ''}">${cardSvg(r)}</span>`;
$('#roleList').innerHTML = ROLE.map((r, i) => `<li>${card(i)}<span><b>${r.n}.</b> ${r.does}</span></li>`).join('');

// ---------- worker ----------
let worker, seq = 0;
const pending = new Map();
const TOTAL = (window.FILES && window.FILES.bytes) || 1;
function boot() {
  worker = new Worker('worker.js');
  worker.onmessage = e => {
    const d = e.data;
    if (d.progress) { const b = $('#bar'); if (b) b.value = Math.min(97, 100 * d.progress / TOTAL); return; }
    const p = pending.get(d.id);
    pending.delete(d.id);
    d.ok ? p.ok(d.value) : p.no(new Error(d.value));
  };
  worker.onerror = e => fail(e.message || 'the solver could not start');
}
const call = (op, args) => new Promise((ok, no) => { const id = ++seq; pending.set(id, { ok, no }); worker.postMessage({ id, op, args }); });
function fail(m) { $('#prompt').textContent = 'The solver did not load'; $('#opts').innerHTML = `<p class="wide">${esc(m)}. Check your connection, then reload the page.</p>`; }

// ---------- game state ----------
// s = solver state array; indices are documented in wasm_api.cpp
let cur = null, game = null, run = 0, picking = null;
let coachOn = store.get('coach', false), score = store.get('score', [0, 0]);
const PROMPT = [
  () => cur.s[3] >= 10 ? 'You have 10 or more coins, so you must Coup' : 'Your turn: choose an action',
  () => 'The Mask wants Foreign Aid (+2)', () => 'The Mask claims Duke to block your Foreign Aid', () => 'The Mask claims Duke to take 3 coins',
  () => 'The Mask claims Assassin and targets you', () => 'The Mask claims Contessa to block your assassination', () => `The Mask claims Captain to steal ${Math.min(2, cur.s[3])}`,
  () => `The Mask claims ${ROLE[cur.s[16]].n} to block your theft`, () => 'The Mask claims Ambassador to exchange cards', () => 'Choose a card to turn face up',
  () => 'The Captain was real. Do you block the theft?', () => 'Choose which cards to keep',
];
function options(s) {
  const L = s[15], legal = s.slice(18, 18 + s[17]), claim = s[16];
  const mk = (a, t, d, o = {}) => ({ a, t, d, ...o });
  const all = {
    0: () => [mk(3, 'Tax', '+3 coins', { role: 0 }), mk(5, 'Steal', `Take ${Math.min(2, s[4])}`, { role: 2, no: 'Nothing to steal' }), mk(4, 'Assassinate', 'Pay 3, hit a card', { role: 1, no: 'Needs 3 coins' }),
      mk(6, 'Exchange', 'Redraw cards', { role: 3 }), mk(1, 'Foreign Aid', '+2, Duke can block'), mk(0, 'Income', '+1, always safe'), mk(2, 'Coup', 'Pay 7, Mask loses a card, cannot be stopped', { no: 'Needs 7 coins', wide: 1 })],
    1: () => [mk(0, 'Allow it', 'The Mask gains 2'), mk(1, 'Block', 'Claim Duke', { role: 0 })],
    2: () => [mk(0, 'Accept', 'You gain nothing'), mk(1, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    3: () => [mk(0, 'Allow it', 'The Mask gains 3'), mk(1, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    4: () => [mk(1, 'Block', 'Claim Contessa', { role: 4 }), mk(2, 'Challenge', 'Risks two cards', { fight: 1 }), mk(0, 'Take the hit', 'Lose one card', { wide: 1 })],
    5: () => [mk(0, 'Accept', 'Your 3 coins are spent'), mk(1, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    6: () => [mk(1, 'Block as Captain', 'Claim Captain', { role: 2 }), mk(2, 'Block as Ambassador', 'Claim Ambassador', { role: 3 }), mk(0, 'Allow it', `Lose ${Math.min(2, s[3])} coins`), mk(3, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    7: () => [mk(0, 'Accept', 'You steal nothing'), mk(1, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    8: () => [mk(0, 'Allow it', 'The Mask picks new cards'), mk(1, 'Challenge', 'Loser turns over a card', { fight: 1 })],
    9: () => legal.map(a => mk(a, `Lose ${ROLE[a].n}`, 'Turn it face up', { cards: [a] })),
    10: () => [mk(1, 'Block as Captain', 'Claim Captain', { role: 2 }), mk(2, 'Block as Ambassador', 'Claim Ambassador', { role: 3 }), mk(0, 'Allow it', `Lose ${Math.min(2, s[3])} coins`, { wide: 1 })],
    11: () => legal.map((a, i) => { const c = [s[33 + 2 * i], s[34 + 2 * i]].filter(x => x >= 0); return mk(a, 'Keep', c.map(x => ROLE[x].n).join(' and '), { cards: c }); }),
  }[L]();
  return all.map(o => ({ ...o, ok: legal.includes(o.a), i: legal.indexOf(o.a), holds: o.role == null ? null : s[7] === o.role || (s[5] > 1 && s[8] === o.role) }));
}

function draw() {
  const s = cur.s;
  if (s[5] > 0) game.mine = [s[7], s[8]].filter(r => r >= 0);  // kept so my hand can be shown if I lose
  $('#foeN').textContent = s[4];
  $('#myN').textContent = `${s[3]} coin${s[3] === 1 ? '' : 's'}`;
  const foe = game.foeEnd || Array(Math.max(0, s[6])).fill(-1);
  $('#foeCards').innerHTML = foe.map(r => card(r)).join('') + game.lost[1].map(r => card(r, 1)).join('');
  $('#myCards').innerHTML = [s[7], s[5] > 1 ? s[8] : -1].filter(r => r >= 0).map(r => card(r)).join('') + game.lost[0].map(r => card(r, 1)).join('');
  $('#talk').innerHTML = game.log.slice(-3).map(l => `<p>${esc(l)}</p>`).join('');
  $('#score').textContent = `${score[0]} : ${score[1]}`;
  $('#coachBtn').setAttribute('aria-pressed', coachOn);
  const best = cur.coach && cur.coach.length ? Math.max(...cur.coach) : -1;
  $('#wins').innerHTML = coachOn && best >= 0 && s[0] < 0 ? `<b>${Math.round(best * 100)}%</b> chance to win` : '';
  const row = $('#coachRow');
  row.hidden = !(coachOn && cur.beliefs && s[0] < 0);
  if (!row.hidden) $('#bel').innerHTML = cur.beliefs.map((p, r) => `<div><i style="--h:${(p * 100).toFixed(0)}%;--c:${ROLE[r].c}"></i>${Math.round(p * 100)}%<small>${ROLE[r].n}</small></div>`).join('');
}
function ask(opts) {
  const show = coachOn && cur.coach.length && cur.coach.every(x => x >= 0), top = show ? Math.max(...cur.coach) : 0;
  $('#prompt').textContent = PROMPT[cur.s[15]]();
  $('#opts').innerHTML = opts.map(o => {
    const p = show && o.ok ? cur.coach[o.i] : null;
    const tag = o.role == null ? '' : o.holds ? '<span class="hold"> · you hold it</span>' : '<span class="bluff"> · bluff</span>';
    const pic = o.cards ? `<span>${o.cards.map(r => card(r)).join('')}</span>` : '';
    return `<button data-a="${o.a}" class="${o.wide ? 'wide ' : ''}${o.fight ? 'fight ' : ''}${pic ? 'pair ' : ''}${p != null && p > top - .004 ? 'top' : ''}" ${o.ok ? '' : 'disabled'} style="--w:${p == null ? 0 : p * 100}%">${pic}<b>${esc(o.t)}</b>${p == null ? '<span></span>' : `<em>${Math.round(p * 100)}%</em>`}<small>${o.ok || !o.no ? esc(o.d) + tag : esc(o.no)}</small></button>`;
  }).join('');
}
$('#opts').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b || b.disabled) return;
  if (b.id === 'again') { scrollTo(0, 0); return newGame(); }
  if (picking && b.dataset.a != null) { const f = picking; picking = null; f(+b.dataset.a); }
});
$('#coachBtn').addEventListener('click', () => {
  coachOn = !coachOn;
  store.set('coach', coachOn);
  if (!cur) return;
  draw();
  if (picking) ask(options(cur.s));
});

// ---------- telling the story ----------
function tell(p, a, r, mine) {
  const N = mine ? 'You' : 'The Mask', O = mine ? 'the Mask' : 'you', V = (y, t) => mine ? y : t, L = p[15], say = t => game.log.push(t);
  const claim = (r, why) => `${N} ${V('claim', 'claims')} ${ROLE[r].n}${why}`;
  const them = mine ? p[4] : p[3];
  if (r.flags & 1) {
    const role = r.flags >> 8, truth = r.flags & 2;
    say(`${N} ${V('challenge', 'challenges')}. ` + (truth ? `${ROLE[role].n} was real: shown, shuffled back and replaced` : `It was a bluff, no ${ROLE[role].n}`));
  } else if (L === 0) say([`${N} ${V('take', 'takes')} 1 coin`, `${N} ${V('ask', 'asks')} for Foreign Aid`, `${N} ${V('pay', 'pays')} 7 coins: Coup!`, claim(0, ' to take 3 coins'), claim(1, ` and ${V('target', 'targets')} ${O}`), claim(2, ` to steal ${Math.min(2, them)}`), claim(3, ' to exchange')][a]);
  else if (L === 9) { game.lost[mine ? 0 : 1].push(a); say(`${N} ${V('lose', 'loses')} the ${ROLE[a].n}`); }
  else if (L === 11) say(`${N} ${V('swap', 'swaps')} cards with the deck`);
  else if (L === 1) say(a ? claim(0, ' to block') : `${N} ${V('allow', 'allows')} it`);
  else if (L === 4) say(a ? claim(4, ' to block') : `${N} ${V('take', 'takes')} the hit`);
  else if (L === 6 || L === 10) say(a ? claim(a === 1 ? 2 : 3, ' to block') : `${N} ${V('let', 'lets')} the theft go through`);
  else if (L === 2 || L === 5 || L === 7) say(`${N} ${V('accept', 'accepts')} the block`);
  else say(`${N} ${V('allow', 'allows')} it`);
  // after wrongly challenging an assassination, a last card can only be saved by claiming Contessa
  if (r.s[0] < 0 && r.s[15] === 5 && (L === 9 || L === 4 && r.flags & 1)) say(r.s[14] === 0 ? 'The Mask must claim Contessa to survive' : 'You must claim Contessa to survive');
}
function judge(s, coach, a, opts) {
  if (!coach.length || coach.some(x => x < 0) || coach.length < 2) return;
  const i = s.slice(18, 18 + s[17]).indexOf(a), top = Math.max(...coach), cost = 100 * (top - coach[i]);
  const nm = o => o.cards ? `${o.t} ${o.d}`.replace(/Turn it face up$/, '').trim() : o.t;
  game.review.push({ cost, did: nm(opts.find(o => o.a === a)), best: nm(opts.find(o => o.i === coach.indexOf(top))), turn: s[31] + 1, L: s[15] });
}

// ---------- main loop ----------
async function play(token) {
  while (token === run) {
    const s = cur.s;
    if (s[0] >= 0) return finish();
    if (!cur.thought) {
      const mineNow = s[1] === 0;
      $('#scene').classList.add('think');
      if (!game.replay) { $('#prompt').textContent = 'The Mask is thinking'; $('#opts').innerHTML = ''; draw(); await wait(30); }
      const t = await call('think');
      if (token !== run) return;
      tune(t, s[31]);
      cur = { s: t.s, coach: t.coach, beliefs: t.beliefs, thought: true };
      $('#scene').classList.remove('think');
      if (!game.replay && !mineNow) await wait(Math.max(0, 500 - t.ms));
    }
    let r, a, mine = cur.s[14] === 0;
    const before = cur.s;
    if (mine) {
      const opts = options(before), only = opts.filter(o => o.ok);
      if (game.replay && game.replay.length) a = game.replay.shift();
      else {
        game.replay = null;
        draw();
        ask(opts);
        a = only.length === 1 && before[15] === 9 ? (await wait(700), only[0].a) : await new Promise(f => picking = f);
        if (token !== run) return;
      }
      if (!only.some(o => o.a === a)) return newGame();  // a saved game from an older solver no longer fits
      if (!game.replay) { $('#opts').innerHTML = ''; $('#prompt').textContent = '\u00a0'; }
      judge(before, cur.coach, a, opts);
      r = await call('act', { a });
      game.moves.push(a);
      store.set('game', progress());
    } else {
      if (!game.replay) { draw(); $('#prompt').textContent = 'The Mask decides'; $('#opts').innerHTML = ''; await wait(650); }
      r = await call('bot');
      a = r.a;
    }
    if (token !== run) return;
    tell(before, a, r, mine);
    cur = { s: r.s, coach: r.coach, beliefs: cur.beliefs, thought: !(r.flags & 4) };
    if (!game.replay) { draw(); if (!mine || r.flags & 1) await wait(r.flags & 1 ? 1100 : 500); }
  }
}
async function finish() {
  const won = cur.s[0] === 0, rev = await call('reveal');
  game.foeEnd = rev.slice(0, 2 - game.lost[1].length).filter(r => r >= 0);
  if (won) { game.lost[1].push(...game.foeEnd); game.foeEnd = []; }
  else game.lost[0].push(...Array(Math.max(0, 2 - game.lost[0].length)).fill(0).map((_, i) => game.mine[i]).filter(r => r != null));
  if (!game.counted) { score[won ? 0 : 1]++; store.set('score', score); game.counted = true; }
  store.set('game', null);
  draw();
  const rs = game.review.slice().sort((a, b) => b.cost - a.cost), sum = rs.reduce((t, r) => t + r.cost, 0), bad = rs.filter(r => r.cost >= 1).slice(0, 3);
  $('#prompt').textContent = '';
  $('#opts').innerHTML = `<div id="review" class="wide"><p class="big">${won ? 'You win' : 'The Mask wins'}</p>
<p>${rs.length ? (sum < 3 ? 'Near-perfect play: your' : 'Your') + ` choices gave up <b>${sum.toFixed(1)} points</b> of winning chance in total.` : 'Over before you had a real choice.'}</p>
${bad.length ? `<ul>${bad.map(r => `<li>Turn ${r.turn}: <b>${esc(r.did)}</b> cost ${r.cost.toFixed(1)}. Better: ${esc(r.best)}.</li>`).join('')}</ul>` : ''}</div>
<button id="again" class="wide"><b>Play again</b><span></span><small>${game.seat === 0 ? 'The Mask starts' : 'You start'} next time</small></button>`;
  $('#again').scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}
// Search settings with 4, 3 and 2 hidden cards in play: rounds of learning, and rounds between
// questions to the network. Lighter settings take over on devices that are too slow for the full ones.
const LEVELS = [
  { iters: [60, 60, 100], every: [3, 3, 2] },
  { iters: [100, 100, 200], every: [3, 3, 1] },
  { iters: [200, 200, 400], every: [2, 2, 1] },
];
let level = Math.min(LEVELS.length - 1, store.get('level', 2)), slow = 0;
// Changes are recorded with the game, so that a resumed game replays exactly as it was played.
function tune(t, turn) {
  if (game.replay) {
    const c = game.tunes.find(c => c[0] === turn);
    if (c) call('search', LEVELS[level = c[1]]);
  } else if (t.ms > 2500 && ++slow > 1 && level > 0) {
    level--;
    slow = 0;
    store.set('level', level);
    game.tunes.push([turn, level]);
    call('search', LEVELS[level]);
  }
}
const VERSION = (window.FILES && window.FILES.version) || '0';
// Everything needed to rebuild this game later: the deal and your moves (the solver repeats its own).
const progress = () => ({ seat: game.seat, lo: game.lo, hi: game.hi, moves: game.moves, tunes: game.tunes, start: game.start, v: VERSION });
async function newGame(saved) {
  const token = ++run;
  picking = null;
  const seat = saved ? saved.seat : store.get('seat', 0), rnd = crypto.getRandomValues(new Uint32Array(2));
  if (!saved) store.set('seat', 1 - seat);
  if (saved) level = saved.start;
  game = { seat, lo: saved ? saved.lo : rnd[0], hi: saved ? saved.hi : rnd[1], moves: [], tunes: saved ? saved.tunes.slice() : [], start: level, log: [], review: [], lost: [[], []], replay: saved ? saved.moves.slice() : null };
  await call('search', LEVELS[level]);
  const s = await call('newGame', { seat, lo: game.lo, hi: game.hi });
  if (token !== run) return;
  cur = { s, coach: [], thought: false };
  if (!saved) store.set('game', progress());
  game.log.push(seat === 0 ? 'You start with 1 coin, the Mask has 2' : 'The Mask starts with 1 coin, you have 2');
  play(token).catch(e => fail(e.message));
}
// ---------- pages ----------
const VIEWS = ['play', 'strength', 'how', 'rules'];
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'play';
  VIEWS.forEach(x => $('#' + x).classList.toggle('on', x === v));
  document.querySelectorAll('nav a').forEach(a => a.hash === '#' + v ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  scrollTo(0, 0);
}
addEventListener('hashchange', route);
if (window.PAGES) { $('#strength').innerHTML = PAGES.strength; $('#how').innerHTML = PAGES.how; }
route();

(async () => {
  boot();
  try {
    await call('init', { wasmUrl: FILES.wasm, valueUrls: FILES.values });
    const live = window.claude?.hot, begin = d => newGame(d && d.moves && d.tunes && d.v === VERSION ? d : null);
    live?.snapshot?.(() => game && cur && cur.s[0] < 0 ? progress() : {});
    const saved = store.get('game', null);
    live?.ready ? live.ready(d => begin(d && d.moves ? d : saved)) : begin(saved);
  } catch (e) { fail(e.message); }
})();
}
