// The wardrobe: everything there is to choose, what it costs in stars, and how stars are earned. No drawing in here.
const GOLD = '#f2c14e', SILVER = '#dfe6ee', W = '#ffffff', LEAF = '#4f9a3d';
export const GIFT = 40; // stars to start with, so that there is something to spend at once
const item = (id, name, price, set) => ({ id, name, price, set });
export const KINDS = [
  { id: 'coat', name: 'Coat', items: [
    item('pearl', 'Pearl', 0, { a: '#ffffff' }),
    item('rose', 'Rose', 40, { a: '#ff9fc4', b: '#ffd3e2', pat: 1, mix: .8, skin: .35, sheen: .03 }),
    item('sky', 'Sky', 40, { a: '#7cc6ff', b: '#cfeaff', pat: 1, mix: .8, skin: .35, sheen: .03 }),
    item('lilac', 'Lilac', 40, { a: '#b99af2', b: '#e3d3ff', pat: 1, mix: .8, skin: .35, sheen: .03 }),
    item('mint', 'Mint', 50, { a: '#7fe3c0', b: '#d3fbe9', pat: 1, mix: .8, skin: .35, sheen: .03 }),
    item('chestnut', 'Chestnut', 60, { a: '#a8562a', b: '#7a3a1c', pat: 1, mix: .6, skin: .75, sheen: .12 }),
    item('gold', 'Golden', 80, { a: '#e8b04a', b: '#fff0cf', pat: 1, mix: .85, skin: .35, sheen: .10 }),
    item('dapple', 'Dapple grey', 120, { a: '#dfe3ea', b: '#5e6675', pat: 3, mix: .85, skin: .7, sheen: .05 }),
    item('candy', 'Candyfloss', 150, { a: '#ff93bd', b: '#7fcaff', pat: 2, mix: 1, skin: .35, sheen: .03 }),
    item('night', 'Night sky', 250, { a: '#3a3a92', b: '#191650', pat: 5, mix: .8, skin: .9, sheen: .10, stars: 2.2 }),
    item('rainbow', 'Rainbow', 300, { a: '#ffffff', pat: 4, mix: .55, skin: .2, sheen: .03 })] },
  { id: 'mane', name: 'Mane and tail', items: [
    item('pearl', 'Pearl', 0, null),
    item('rose', 'Rose', 30, { base: '#ffd0e2', streaks: ['#ff4f97', '#ff77b0', '#ffa6cb', '#ff2f86', '#ffd9e8', '#ff66a8'], root: .55, tip: 1 }),
    item('ocean', 'Ocean', 30, { base: '#c9f0ff', streaks: ['#1aa7e8', '#2fd3d0', '#5ab4ff', '#0f7fd6', '#8fe6ee', '#2f6fe0'], root: .55, tip: 1 }),
    item('violet', 'Violet', 30, { base: '#e2d2ff', streaks: ['#8a4dff', '#b27bff', '#6a35e0', '#d18bff', '#f0a6ff', '#5a4cf0'], root: .55, tip: 1 }),
    item('raven', 'Raven', 40, { base: '#2a2630', streaks: ['#1a171f', '#3a3444', '#24202a', '#463f55'], root: .8, tip: 1 }),
    item('gold', 'Golden', 50, { base: '#ffeebf', streaks: ['#f0b93a', '#ffd873', '#e0992a', '#ffe7a6', '#fff2cc', '#d98a1e'], root: .6, tip: 1 }),
    item('moon', 'Moonlight', 60, { base: '#c9cfe6', streaks: ['#8f98c8', '#e8ecff', '#6b74b0', '#ffffff', '#aab2dd', '#4f569a'], root: .6, tip: 1 }),
    item('sunset', 'Sunset', 80, { base: '#ffd59a', streaks: ['#ff7a2f', '#ff4a4a', '#ffb13b', '#ff3f7d', '#ffd24a', '#e0357a'], root: .7, tip: 1 }),
    item('rainbow', 'Rainbow', 150, { base: '#fff6f2', streaks: ['#ff4a5e', '#ff9a3c', '#ffe04a', '#5fe07a', '#46b8ff', '#7a78ff', '#c86bff'], root: .85, tip: 1, bow: 1 })] },
  { id: 'horn', name: 'Horn', items: [
    item('pearl', 'Pearl', 0, null),
    item('rose', 'Rose gold', 40, { groove: '#b3405a', main: '#ffb0a0', glow: [1.3, .5, .6, .03], metal: 1 }),
    item('silver', 'Silver', 60, { groove: '#7d8798', main: '#e6edf6', glow: [.6, .8, 1.3, .03], metal: 1 }),
    item('gold', 'Gold', 80, { groove: '#a8651a', main: '#ffcf52', glow: [1.3, .8, .2, .03], metal: 1 }),
    item('sapphire', 'Sapphire', 100, { groove: '#1440b8', main: '#6fb0ff', glow: [.2, .6, 1.6, .35] }),
    item('rainbow', 'Rainbow', 150, { groove: '#ffffff', main: '#ffffff', glow: [1, .9, 1.1, .10], bow: 1 }),
    item('star', 'Starlight', 200, { groove: '#ffb03a', main: '#fff2c0', glow: [1.7, 1.2, .5, .9] })] },
  { id: 'hoof', name: 'Hooves', items: [
    item('plain', 'Her own', 0, null),
    item('rose', 'Rose', 30, { a: '#ff5fa0' }), item('blue', 'Blue', 30, { a: '#3f8cff' }), item('silver', 'Silver', 40, { a: '#dfe8f4' }), item('gold', 'Gold', 50, { a: '#ffc83c' })] },
  { id: 'crown', name: 'Crown', items: [
    item('none', 'None', 0, null),
    item('flowers', 'Flower crown', 50, { shape: 'crown_flowers', pal: ['#f25a93', '#ffc4d8', W, '#ffc93a', '#b98cf0', LEAF] }),
    item('tiara', 'Tiara', 100, { shape: 'crown_tiara', pal: [W, W, W, SILVER, W, '#f05aa8', '#fff6f0', '#e8f6ff'] }),
    item('stars', 'Star crown', 140, { shape: 'crown_stars', pal: ['#ffd35a', '#fff0b8', W, GOLD, W, '#5fb4ff', W, '#ff8ad0'] }),
    item('gold', 'Gold crown', 180, { shape: 'crown_gold', pal: [W, W, W, GOLD, W, '#c40f34', '#fff4ec', '#1c4fd6'] }),
    item('moon', 'Silver crown', 180, { shape: 'crown_gold', pal: [W, W, W, SILVER, W, '#8a4dff', '#f4f6ff', '#2f8fe0'] }),
    item('ice', 'Ice crown', 220, { shape: 'crown_ice', pal: ['#bfe6ff', '#8fd0ff', '#5fb4ff', SILVER, W, '#5fb4ff', W, '#d9f2ff'] })] },
  { id: 'saddle', name: 'Saddle', items: [
    item('none', 'None', 0, null),
    item('tan', 'Riding saddle', 80, { shape: 'saddle_ride', pal: ['#f3efe6', '#c9a45c', '#8a4a24', '#e9c06a', W, W] }),
    item('rose', 'Rose saddle', 90, { shape: 'saddle_ride', pal: ['#ffe3ee', GOLD, '#e0608f', GOLD, W, W] }),
    item('sky', 'Sky saddle', 90, { shape: 'saddle_ride', pal: ['#e6f4ff', '#dfe6ee', '#2f6fc0', SILVER, W, W] }),
    item('flowers', 'Flower blanket', 140, { shape: 'saddle_flowers', pal: ['#ffb3cf', '#fff2e6', '#ffd6e4', GOLD, '#b98cf0', LEAF] }),
    item('royal', 'Royal saddle', 250, { shape: 'saddle_royal', pal: ['#7a1030', '#f0c050', '#b01238', GOLD, '#f6e6c8', '#c40f34', '#fff4ec'] }),
    item('moon', 'Moon and stars', 250, { shape: 'saddle_royal', pal: ['#2c1a63', '#d9e2f2', '#4a2fa0', SILVER, '#cfd8ff', '#3f8fff', W] })] },
  { id: 'neck', name: 'Necklace', items: [
    item('none', 'None', 0, null),
    item('bells', 'Jingle bells', 40, { shape: 'neck_bells', pal: [W, '#f6d27a', '#a3141f', GOLD, '#1c0d08'] }),
    item('flowers', 'Flower garland', 60, { shape: 'neck_flowers', pal: ['#f25a93', '#ffc4d8', W, '#ffc93a', '#b98cf0', LEAF] }),
    item('pearls', 'Pearls and heart', 120, { shape: 'neck_pearls', pal: [W, W, W, GOLD, W, '#d6184a', '#fff4ee'] })] },
  { id: 'wings', name: 'Wings', items: [
    item('none', 'None', 0, null),
    item('pearl', 'Pearl wings', 300, { root: '#fffaf6', mid: '#fff3f2', tip: '#ffd9e6' }),
    item('rose', 'Rose wings', 350, { root: '#fff2f5', mid: '#ffc2d8', tip: '#ff4f97' }),
    item('sky', 'Sky wings', 350, { root: '#f4fbff', mid: '#b9e2ff', tip: '#2f8fe8' }),
    item('gold', 'Golden wings', 450, { root: '#fff8e6', mid: '#ffe3a0', tip: '#e8a020', sheen: ['#ffd060', .5] }),
    item('night', 'Night wings', 500, { root: '#4a3fa8', mid: '#2b2a78', tip: '#a9b8ff', sheen: ['#9fb4ff', .45] }),
    item('rainbow', 'Rainbow wings', 600, { root: '#ffffff', mid: '#ffffff', tip: '#ffffff', bow: 1 })] },
];
const ALL = new Map(KINDS.flatMap(k => k.items.map((t, i) => [`${k.id}:${t.id}`, { ...t, kind: k.id, key: `${k.id}:${t.id}`, i }])));
export const find = key => ALL.get(key), plain = kind => KINDS.find(k => k.id === kind).items[0];
// --- what one rider has -----------------------------------------------------------------------------------------------------------
// got: stars earned, counted apart on each device, so that nothing is lost or counted twice when two of them meet; own: what has been
// bought; wear: what is on; at: when that was last changed; best, bestKids: furthest runs, in metres
export const fresh = name => ({ name, got: {}, own: [], wear: {}, at: 0, best: 0, bestKids: 0, runs: 0 });
const num = (x, top = 1e9) => Number.isFinite(x) && x > 0 ? Math.min(top, Math.floor(x)) : 0;
export const tidyName = s => String(s ?? '').replace(/[\u0000-\u001f\u007f<>]/g, '').replace(/\s+/g, ' ').trim().slice(0, 16);
// anything read back is checked: only what the wardrobe holds, only sensible numbers
export function clean(r) {
  const o = fresh(tidyName(r?.name)); if (!r || typeof r !== 'object') return o; for (const [k, v] of Object.entries(r.got || {}).slice(0, 500)) if (/^[a-z0-9]{1,16}$/.test(k) && num(v)) o.got[k] = num(v, 1e6); o.got = Object.fromEntries(Object.entries(o.got).sort(([x], [y]) => x < y ? -1 : 1)); o.own = [...new Set(Array.isArray(r.own) ? r.own : [])].filter(k => typeof k === 'string' && ALL.has(k)).sort(); for (const k of KINDS) { const t = r.wear?.[k.id]; if (typeof t === 'string' && ALL.has(`${k.id}:${t}`) && has(o, `${k.id}:${t}`)) o.wear[k.id] = t; } o.at = num(r.at, 4e12); o.best = num(r.best, 1e6); o.bestKids = num(r.bestKids, 1e6); o.runs = num(r.runs, 1e6); return o;
}
export const has = (r, key) => { const t = ALL.get(key); return !!t && (!t.price || r.own.includes(key)); };
export const stars = r => Math.max(0, GIFT + Object.values(r.got).reduce((a, b) => a + b, 0) - r.own.reduce((a, k) => a + (ALL.get(k)?.price || 0), 0));
// two copies of one rider, from two devices, made into one
export function merge(a, b) {
  const o = clean(a), p = clean(b), n = p.at > o.at ? p : o; for (const [k, v] of Object.entries(p.got)) o.got[k] = Math.max(v, o.got[k] || 0); o.own = [...new Set([...o.own, ...p.own])].sort(); o.wear = { ...n.wear }; o.at = n.at; for (const k of ['best', 'bestKids', 'runs']) o[k] = Math.max(o[k], p[k]); if (!o.name) o.name = p.name; o.got = Object.fromEntries(Object.entries(o.got).sort(([x], [y]) => x < y ? -1 : 1)); return o;
}
// a run's stars: one for every twenty metres, one for every four flowers, and a present for a new best. The page says so too: index.html
export const won = (m, flowers) => ({ way: Math.floor(m / 20), bunch: Math.floor(flowers / 4) });
export const reward = (m, flowers, record) => { const { way, bunch } = won(m, flowers), best = record ? 25 : 0; return { way, bunch, best, all: way + bunch + best }; };
export const outfit = r => Object.fromEntries(KINDS.map(k => [k.id, r.wear[k.id] || k.items[0].id]));
