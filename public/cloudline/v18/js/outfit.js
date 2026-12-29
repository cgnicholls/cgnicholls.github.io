// The stable and the wardrobe: which unicorns and riders there are, everything they can wear, what it costs in stars, and how stars and
// levels are earned. No drawing in here.
const GOLD = '#f2c14e', SILVER = '#dfe6ee', W = '#ffffff', LEAF = '#4f9a3d';
export const GIFT = 40; // stars to start with, so that there is something to spend at once
const item = (id, name, price, set) => ({ id, name, price, set });
export const KINDS = [
  { id: 'coat', name: 'Coat', items: [
    item('own', 'Her own', 0, null),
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
    item('own', 'Her own', 0, null),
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
    item('own', 'Her own', 0, null),
    item('pearl', 'Pearl', 0, { groove: '#f2c4ca', main: '#f7efeb', glow: [1.2, .42, .80, .10] }),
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
  { id: 'trail', name: 'Magic trail', items: [ // see trail.js. Last, so that the older pictures stay where they are on their sheet
    item('none', 'None', 0, null),
    item('dust', 'Fairy dust', 80, {}), item('hearts', 'Hearts', 120, {}), item('stars', 'Shooting stars', 120, {}), item('flowers', 'Flowers', 120, {}), item('bubbles', 'Bubbles', 150, {}), item('snow', 'Snowflakes', 150, {}), item('butterflies', 'Butterflies', 220, {})] },
];
// --- the unicorns: each has a coat, mane, horn and hooves of her own, and keeps her own outfit ----------------------------------------------
const set = (kind, id) => KINDS.find(k => k.id === kind).items.find(t => t.id === id).set, U = (id, name, level, coat, mane, horn, hoof = null) => ({ id, name, level, own: { coat, mane, horn, hoof } });
export const UNICORNS = [
  U('pearl', 'Pearl', 1, { a: '#ffffff' }, null, null),
  U('blossom', 'Blossom', 2, { a: '#ffb0cc', b: '#fff0f4', pat: 1, mix: .9, skin: .35, sheen: .03 }, { base: '#ffe3ec', streaks: ['#ff5f9c', '#ff8fbc', '#ffc2d8', '#f0408a', '#ffe9f0', '#ff78ac'], root: .5, tip: 1 }, set('horn', 'rose'), { a: '#ff8fb8' }),
  U('misty', 'Misty', 4, { a: '#e4e8ee', b: '#5b6474', pat: 3, mix: .85, skin: .7, sheen: .05 }, { base: '#dfe4ee', streaks: ['#8d98ac', '#f4f7fb', '#6d788e', '#ffffff', '#b5bfd0', '#535e74'], root: .6, tip: 1 }, set('horn', 'silver'), { a: '#6b7486' }),
  U('ember', 'Ember', 6, { a: '#a34f22', b: '#5f2812', pat: 1, mix: .75, skin: .8, sheen: .14 }, { base: '#ffcf8a', streaks: ['#ff7a24', '#ff4b2a', '#ffb02e', '#ffdf7a', '#e8401f', '#ff9340'], root: .7, tip: 1 }, set('horn', 'gold'), { a: '#4a2414' }),
  U('juniper', 'Juniper', 8, { a: '#8fdcb8', b: '#e6fff2', pat: 1, mix: .85, skin: .35, sheen: .03 }, { base: '#d6f5c9', streaks: ['#2f9a5a', '#58c46f', '#a6e06a', '#1f7f5a', '#e2f7a8', '#3fb48a'], root: .6, tip: 1 }, { groove: '#5a7a2a', main: '#e6f0a8', glow: [.7, 1.2, .4, .06], metal: 1 }, { a: '#4f9a6a' }),
  U('comet', 'Comet', 10, { a: '#5fa8f2', b: '#1f3f9a', pat: 2, mix: 1, skin: .5, sheen: .06 }, { base: '#e6f6ff', streaks: ['#3fb0ff', '#ffffff', '#1f7fe8', '#a6e4ff', '#5a7cff', '#d6f2ff'], root: .6, tip: 1 }, set('horn', 'sapphire'), { a: '#dfe8f4' }),
  U('marigold', 'Marigold', 12, { a: '#eebb58', b: '#fff6dc', pat: 1, mix: .9, skin: .4, sheen: .12 }, { base: '#fffaf0', streaks: ['#ffffff', '#fff0cc', '#ffe09a', '#fff8e8', '#ffd070', '#fffdf6'], root: .5, tip: 1 }, set('horn', 'gold'), { a: '#ffc83c' }),
  U('midnight', 'Midnight', 14, { a: '#2e2a38', b: '#15131c', pat: 1, mix: .7, skin: .95, sheen: .22 }, { base: '#4a3a78', streaks: ['#8a4dff', '#b88aff', '#5a2fd0', '#e0c2ff', '#3a2a90', '#c05aff'], root: .7, tip: 1 }, { groove: '#4a1fa8', main: '#c9a6ff', glow: [.8, .3, 1.6, .30] }, { a: '#1c1826' }),
  U('opal', 'Opal', 15, { a: '#ffc2dc', b: '#a8dcff', pat: 2, mix: 1, skin: .35, sheen: .05 }, set('mane', 'rainbow'), set('horn', 'rainbow'), { a: '#e8dcff' }),
  U('stardust', 'Stardust', 16, { a: '#40409e', b: '#1a1656', pat: 5, mix: .8, skin: .9, sheen: .10, stars: 2.4 }, { base: '#dfe6ff', streaks: ['#7a8cff', '#ffffff', '#4a5ae8', '#c2ccff', '#a88cff', '#f2f5ff'], root: .6, tip: 1 }, set('horn', 'star'), { a: '#c9d2ff' }),
];
// --- the riders, and what they can wear -----------------------------------------------------------------------------------------------------
const f = (shape, main, light, skirt, metal, white, boot, bead, gem) => ({ shape, pal: [main, light, skirt, metal, white, boot, bead, gem] }), G = '#f0b64a', S = '#e4eaf2', her = (id, name, price, set) => ({ ...item(id, name, price, set), who: 'f' }), his = (id, name, price, set) => ({ ...item(id, name, price, set), who: 'm' });
const cape = (kind, metal, gem, col, mantle) => ({ kit: 'cape', kind, col, mantle, pal: [W, W, W, metal, W, gem, W, gem] }), fly = (kind, metal, gem, col) => ({ kit: 'fairy', kind, col, pal: [W, W, W, metal, W, gem, W, gem] }); // kinds and colours are explained in back.js
export const WARDROBE = [
  { id: 'gown', name: 'Outfit', items: [
    item('own', 'Own', 0, null),
    her('rose', 'Rose gown', 60, f('rose', '#a3164a', '#ffe1ea', '#ec5f8e', G, '#fff6f2', '#7a3b2a', '#fff4ea', '#ffd0e2')), her('sky', 'Sky gown', 60, f('rose', '#2458b0', '#eaf6ff', '#7cbcf2', S, '#ffffff', '#5a4a5a', '#ffffff', '#fff0b0')), her('mint', 'Mint gown', 60, f('rose', '#0f6f62', '#e6fff4', '#6fd6b4', G, '#ffffff', '#6a4a30', '#fff4ea', '#ffc2d8')),
    her('sun', 'Sunshine gown', 90, f('rose', '#c96f12', '#fff3cf', '#ffc94a', '#fff0b8', '#fffaf0', '#7a4a2a', '#fff4ea', '#ff7a5a')), her('snow', 'Snow gown', 120, f('rose', '#e9eef8', '#ffffff', '#f4f8ff', S, '#ffffff', '#cfd8e6', '#ffffff', '#8fd0ff')), her('night', 'Midnight gown', 160, f('rose', '#141a4e', '#c9d4ff', '#27348f', S, '#e6ecff', '#1c1a30', '#ffffff', '#9fd0ff')),
    her('ride', 'Riding coat', 90, f('habit', '#7a1a34', '#fff0e2', '#c2a27a', G, '#3a1c18', '#2a1512', '#ffffff', '#ffd0e0')), her('ridesky', 'Blue riding coat', 90, f('habit', '#1f4a8c', '#eef6ff', '#8fa3c4', S, '#26324a', '#1c2030', '#ffffff', '#bfe4ff')),
    her('petal', 'Petal gown', 150, f('petal', '#8f1d58', '#ffeaf3', '#f07fae', G, LEAF, '#b98cf0', '#ffc6da', '#ffd24a')), her('bluebell', 'Bluebell gown', 150, f('petal', '#2b3f9e', '#eef3ff', '#7690ee', S, LEAF, '#ff9ac2', '#bccdff', '#fff0a8')), her('sunflower', 'Sunflower gown', 150, f('petal', '#8a3f10', '#fff6d8', '#ffb42a', G, '#5c9a3a', '#ff7a4a', '#ffe08a', '#ffffff')),
    her('ball', 'Rose ball gown', 180, f('ball', '#8c1748', '#fff1f6', '#f08ab4', G, '#ffffff', '#c98aa0', '#fff4ea', '#ffd0e2')), her('ballmoon', 'Moonlight ball gown', 180, f('ball', '#1f3a8a', '#eff5ff', '#7ba4ee', S, '#ffffff', '#c3cfe6', '#ffffff', '#bfe4ff')), her('balllilac', 'Lilac ball gown', 180, f('ball', '#4a2a8a', '#f7f0ff', '#b592ee', G, '#ffffff', '#c9b2ec', '#fff4ea', '#ffd0f0')),
    her('maiden', 'Shining armour', 200, f('maiden', '#ccd5e4', '#ffffff', '#2a4a9e', G, '#5a3018', '#4a2c1a', '#ffffff', '#d0203c')), her('rosegold', 'Rose gold armour', 220, f('maiden', '#f2b3a4', '#ffffff', '#8a1f4a', '#ffe2b0', '#6a2a30', '#5a2430', '#ffffff', '#ff7ac0')),
    his('royal', 'Royal blue', 60, f('royal', '#1c3c98', '#f4ead8', '#c9a878', G, '#4a2a1c', '#2a1712', '#c01f36', '#dff0ff')), his('scarlet', 'Scarlet guard', 60, f('royal', '#b01224', '#fff3e0', '#23283c', G, '#2a1a16', '#17100e', '#1c3c98', '#ffffff')), his('white', 'White and gold', 120, f('royal', '#eef0f4', '#e9d3a0', '#a8834e', G, '#8a5a2a', '#5a3a22', '#2f7fd0', '#ffe0a0')),
    his('forest', 'Forest tunic', 60, f('forest', '#2f6a38', '#e8dcc0', '#6a5038', '#d9a441', '#4a2a1a', '#3a2216', '#8a5a2a', '#ffe9b0')), his('autumn', 'Autumn tunic', 60, f('forest', '#a1491c', '#f2e0bd', '#4a3a30', '#e0a83c', '#3a2014', '#2c1a12', '#7a4a22', '#ffd890')), { ...his('late', 'Midnight coat', 160, f('tails', '#161c50', '#dfe6ff', '#7c86b4', S, '#1c1a2c', '#12101c', '#ffffff', '#9fd0ff')), with: 'gown:night' }, his('plum', 'Plum coat', 120, f('tails', '#5a1a56', '#ffeefc', '#8a6a94', G, '#2c1428', '#1c0f1a', '#ffffff', '#ffc2ec')),
    his('knight', 'Shining armour', 200, f('knight', '#ccd5e4', '#ffffff', '#a01a2c', G, '#5a3018', '#3a2216', '#ffffff', '#2f6fe0')), his('gilded', 'Golden armour', 220, f('knight', '#eab84c', '#ffffff', '#1f2f72', '#fff0c4', '#5a3018', '#3a2216', '#ffffff', '#2f9fe8')), his('shade', 'Midnight armour', 220, f('knight', '#56628c', '#ffffff', '#1a1540', S, '#2a2030', '#17131f', '#ffffff', '#8a5cff'))] },
  { id: 'back', name: 'Capes and wings', items: [
    item('none', 'None', 0, null),
    item('roses', 'Rose cape', 90, cape(2, G, '#e0407a', ['#f6c3d2', '#e58aa8', '#fff0f4', '#b81f52', '#5c9a58', G])), item('leaves', 'Forest cape', 90, cape(3, G, '#58c46f', ['#2f6e3f', '#123a24', '#c4a86a', '#74b548', '#a9cf5a', '#e6b450'])), item('royal', 'Royal cape', 140, cape(0, G, '#c40f34', ['#a01228', '#6e0a1e', '#e9c98a', W, W, G], 1)),
    item('stars', 'Starry cape', 160, cape(1, S, '#8fc4ff', ['#34349a', '#12123f', '#6a58b8', '#fff2c4', W, '#e8ecf6'])), item('rainbow', 'Rainbow cape', 200, cape(4, G, '#ff8ad0', ['#ff4f62', '#ff9440', '#fff4ee', '#ffdc4e', '#4fcf7c', '#3fa6ff'])),
    item('fairy', 'Fairy wings', 180, fly(0, G, '#ff8ad0', ['#ffd3ee', '#b98cff', '#fff8ff', '#ff8fd4', W])), item('dew', 'Dewdrop wings', 180, fly(3, S, '#7fe3d0', ['#e4fff2', '#7fdccb', '#f6fff9', '#55bdf0', W])), item('blue', 'Blue butterfly', 220, fly(1, S, '#2f8fff', ['#2a62ff', '#1fc0ff', '#0a1236', '#080c26', W])), item('sunset', 'Sunset butterfly', 220, fly(2, G, '#ff7a24', ['#ffb93a', '#ff6414', '#1a0a06', '#140806', '#fff2dc']))] },
  { id: 'style', name: 'Hairstyle', items: [
    item('own', 'Own', 0, null), her('waves', 'Long waves', 50, { hair: 'long' }), her('fringe', 'Straight with a fringe', 50, { hair: 'fringe' }), her('plait', 'Long plait', 60, { hair: 'plait' }), her('bun', 'Round bun', 60, { hair: 'bun' }), her('bunches', 'Two bunches', 70, { hair: 'bunches' }), her('curls', 'Cloud of curls', 80, { hair: 'curls' }),
    his('swept', 'Swept over', 50, { hair: 'swept' }), his('loose', 'Loose waves', 50, { hair: 'waves' }), his('twists', 'Short twists', 60, { hair: 'twists' }), his('mop', 'Curly mop', 70, { hair: 'mop' })] },
  { id: 'dye', name: 'Hair colour', items: [
    item('own', 'Own', 0, null), item('gold', 'Golden', 40, ['#a5732f', '#f0cb7c', '#fff0c0']), item('copper', 'Copper', 40, ['#5a240e', '#b8551f', '#e89a4a']), item('brown', 'Chestnut', 40, ['#2c1810', '#6a3f26', '#96643c']), item('raven', 'Raven', 40, ['#0d0b0f', '#2a2630', '#4a4456']), item('silver', 'Silver', 60, ['#7d869a', '#dfe5f0', '#ffffff']),
    item('rose', 'Rose', 60, ['#b8386e', '#ff86b4', '#ffd0e2']), item('sea', 'Sea blue', 60, ['#1a5f9a', '#4fb8ea', '#bff0ff']), item('violet', 'Violet', 60, ['#4a2496', '#9a62f0', '#dcc2ff']), item('dusk', 'Sunset', 120, ['#8a1f5a', '#ff7a4a', '#ffd66a'])] },
  { id: 'tiara', name: 'Crown', items: [item('own', 'Own', 0, null), item('none', 'None', 0, null), ...KINDS.find(k => k.id === 'crown').items.slice(1).map(t => ({ ...t, name: t.name.replace('Flower crown', 'Flower crown') }))] },
];
const face = (tone, lips, brow, [iris, rim, glow], lid, freckles, blush, liner) => ({ tone, lips, brow, iris, rim, glow, lid, freckles, blush, liner }), crownSet = id => id && set('crown', id);
export const RIDERS = [
  { id: 'none', name: 'No rider', level: 1 },
  { id: 'rosalind', name: 'Princess Rosalind', level: 1, kind: 'f', head: 'rosalind', hair: 'long', face: face('#f7cbb0', '#d65f6b', '#7d4327', ['#4fae86', '#0f4a3c', '#c8f0c0'], '#cf8d86', .50, .74, 1), own: { gown: f('rose', '#4a1f66', '#f3e6ff', '#b48ae0', '#f0c060', '#fffaf6', '#5a3a4a', '#fff4ea', '#ffd0f0'), dye: ['#38190f', '#7c4025', '#b0733f'], tiara: crownSet('tiara') } },
  { id: 'rowan', name: 'Prince Rowan', level: 1, kind: 'm', head: 'rowan', hair: 'swept', face: face('#f2c2a0', '#cf7a6e', '#5a3820', ['#5b9a5a', '#1c4a2c', '#cdeaa8'], '#e0a68a', .18, .42, .70), own: { gown: f('royal', '#1c3c98', '#f4ead8', '#c9a878', G, '#4a2a1c', '#2a1712', '#c01f36', '#dff0ff'), dye: ['#38220f', '#7a5230', '#a87c4a'], tiara: null } },
  { id: 'mei', name: 'Princess Mei', level: 3, kind: 'f', head: 'mei', hair: 'fringe', face: face('#fad6b6', '#e05568', '#2a1c1a', ['#7a4a26', '#2a1408', '#d8a060'], '#d89488', 0, .66, 1), own: { gown: f('rose', '#a30f22', '#fff0ea', '#e8344a', '#f2c25a', '#fff6f0', '#5a1f1a', '#fff4ea', '#ffd8a0'), dye: ['#0b090c', '#231d22', '#40363e'], tiara: crownSet('flowers') } },
  { id: 'kofi', name: 'Prince Kofi', level: 5, kind: 'm', head: 'kofi', hair: 'twists', face: face('#7c5441', '#925348', '#1a0f0c', ['#7a4a20', '#2a1406', '#d89a50'], '#7a4a36', 0, .30, .70), own: { gown: f('forest', '#0f5a54', '#f6d890', '#3a2a24', '#f0b64a', '#5a2f18', '#2c1a12', '#c9781f', '#ffe9b0'), dye: ['#0b0706', '#241611', '#3a261c'], tiara: crownSet('gold') } },
  { id: 'amara', name: 'Princess Amara', level: 7, kind: 'f', head: 'amara', hair: 'curls', face: face('#936550', '#a4454c', '#1c100c', ['#8a5220', '#2c1606', '#e8ae58'], '#84484a', 0, .30, 1), own: { gown: f('rose', '#c23a16', '#fff0d0', '#ff8a4a', '#f2c25a', '#fff8ee', '#5a2a18', '#fff4ea', '#ffd84a'), dye: ['#0e0806', '#33201a', '#5a3a2a'], tiara: crownSet('gold') } },
  { id: 'freya', name: 'Princess Freya', level: 9, kind: 'f', head: 'freya', hair: 'plait', face: face('#fbd9c2', '#e07482', '#b98a4c', ['#4a92dc', '#163c78', '#c4ecff'], '#dca09a', .22, .72, .95), own: { gown: f('rose', '#14502f', '#fff8e6', '#f4ead2', G, '#fffaf0', '#5a3a22', '#fff4ea', '#7fe0a0'), dye: ['#9a6f34', '#ecc67e', '#fff0c4'], tiara: crownSet('stars') } },
  { id: 'arjun', name: 'Prince Arjun', level: 11, kind: 'm', head: 'arjun', hair: 'waves', face: face('#c68e64', '#b8685a', '#221512', ['#7a5226', '#2a180a', '#dcae60'], '#b07a58', 0, .36, .70), own: { gown: f('tails', '#7a1626', '#fff6ea', '#b8925e', G, '#2a1a16', '#201210', '#ffffff', '#ffe0a0'), dye: ['#0c0908', '#2a1c17', '#47322a'], tiara: crownSet('gold') } },
  { id: 'ines', name: 'Princess Ines', level: 13, kind: 'f', head: 'ines', hair: 'bun', face: face('#dda47c', '#cc4c5c', '#30201a', ['#a0702a', '#3a2008', '#f4cc78'], '#b87066', 0, .54, 1), own: { gown: f('habit', '#5f1230', '#fff0e2', '#c2a27a', G, '#3a1c18', '#2a1512', '#ffffff', '#ffd0e0'), dye: ['#1c100b', '#4a2c1e', '#7a5236'], tiara: crownSet('moon') } },
];
const HERS = [...KINDS, ...WARDROBE], ALL = new Map(HERS.flatMap(k => k.items.map((t, i) => [`${k.id}:${t.id}`, { ...t, kind: k.id, key: `${k.id}:${t.id}`, i }])));
export const find = key => ALL.get(key), plain = kind => HERS.find(k => k.id === kind).items[0], unicorn = id => UNICORNS.find(u => u.id === id), rider = id => RIDERS.find(r => r.id === id);
export const things = (kind, who) => HERS.find(k => k.id === kind).items.filter(t => !t.who || !who || t.who === who); // what there is of one kind, for a princess ('f') or a prince ('m')
// --- levels: they go up by riding, whatever is bought, and each one brings somebody new to the stable ------------------------------------------
export const need = level => 100 * (level - 1) * (level + 1), points = r => Object.values(r.xp).reduce((a, b) => a + b, 0), levelOf = n => Math.max(1, Math.floor(Math.sqrt(1 + n / 100) + 1e-9)), level = r => levelOf(points(r));
export const gain = (m, flowers) => Math.floor(m) + 2 * flowers, news = level => [...UNICORNS.map(u => ({ ...u, sort: 'uni' })), ...RIDERS.map(r => ({ ...r, sort: 'rider' }))].filter(x => x.level === level && level > 1), TOP = Math.max(...UNICORNS.map(u => u.level), ...RIDERS.map(r => r.level));
export const open = (r, x) => level(r) >= x.level;
// --- what one player has ----------------------------------------------------------------------------------------------------------
// got: stars earned, and xp: ground covered, each counted apart on every device, so that nothing is lost or counted twice when two of them
// meet; own: what has been bought; uni, rider: who goes out; wears: what each unicorn has on; dress: what each rider has on; at: when that
// was last changed; seen: the last level whose newcomers have been shown; best, bestKids: furthest runs, in metres. wear is Pearl's outfit
// again, for copies of the game from before there was a stable
export const fresh = name => ({ name, got: {}, xp: {}, own: [], uni: '', rider: '', wears: {}, dress: {}, wear: {}, seen: 1, at: 0, best: 0, bestKids: 0, runs: 0 });
const num = (x, top = 1e9) => Number.isFinite(x) && x > 0 ? Math.min(top, Math.floor(x)) : 0, total = o => Object.values(o).reduce((a, b) => a + b, 0), sorted = o => Object.fromEntries(Object.entries(o).sort(([x], [y]) => x < y ? -1 : 1));
export const tidyName = s => String(s ?? '').replace(/[\u0000-\u001f\u007f<>]/g, '').replace(/\s+/g, ' ').trim().slice(0, 16);
const tally = (o, to) => { for (const [k, v] of Object.entries(o || {}).slice(0, 500)) if (/^[a-z0-9]{1,16}$/.test(k) && num(v)) to[k] = num(v, 1e7); return sorted(to); };
// anything read back is checked: only what the stable and the wardrobe hold, only sensible numbers
export function clean(r) {
  const o = fresh(tidyName(r?.name)); if (!r || typeof r !== 'object') return o; o.got = tally(r.got, o.got); o.xp = tally(r.xp, o.xp); if (!r.xp && total(o.got)) o.xp.before = total(o.got) * 12; // from before there were levels: about as far as those stars took
  o.own = [...new Set(Array.isArray(r.own) ? r.own : [])].filter(k => typeof k === 'string' && ALL.has(k)).sort(); const worn = (kinds, w, who) => { const q = {}; for (const k of kinds) { const t = w?.[k.id], x = typeof t === 'string' && ALL.get(`${k.id}:${t}`); if (x && has(o, x.key) && (!x.who || x.who === who)) q[k.id] = t; } return q; };
  const wears = r.wears && typeof r.wears === 'object' ? r.wears : { pearl: r.wear }; for (const u of UNICORNS) { const w = worn(KINDS, wears[u.id]); if (Object.keys(w).length) o.wears[u.id] = w; } for (const x of RIDERS) { const d = r.dress?.[x.id], w = x.kind && worn(WARDROBE, x.kind === 'm' && d?.gown === 'night' ? { ...d, gown: 'late' } : d, x.kind); if (w && Object.keys(w).length) o.dress[x.id] = w; } o.wear = { ...o.wears.pearl };
  const u = unicorn(r.uni), x = rider(r.rider); if (u && open(o, u)) o.uni = u.id; if (x && open(o, x)) o.rider = x.id; o.seen = Math.max(1, num(r.seen, 99)); o.at = num(r.at, 4e12); for (const k of ['best', 'bestKids', 'runs']) o[k] = num(r[k], 1e6); return o;
}
export const has = (r, key) => { const t = ALL.get(key); return !!t && (!t.price || r.own.includes(key) || (!!t.with && r.own.includes(t.with))); }; // the midnight coat once shared its name with the midnight gown: whoever bought one has both
export const stars = r => Math.max(0, GIFT + total(r.got) - r.own.reduce((a, k) => a + (ALL.get(k)?.price || 0), 0));
// two copies of one player, from two devices, made into one
export function merge(a, b) {
  const o = clean(a), p = clean(b), late = p.at > o.at, n = late ? p : o, m = late ? o : p, most = (x, y) => { const q = { ...x }; for (const [k, v] of Object.entries(y)) q[k] = Math.max(v, q[k] || 0); return sorted(q); }; const w = { ...m.wears, ...n.wears }, d = { ...m.dress, ...n.dress };
  o.got = most(o.got, p.got); o.xp = most(o.xp, p.xp); o.own = [...new Set([...o.own, ...p.own])].sort(); o.wears = Object.fromEntries(UNICORNS.filter(u => w[u.id]).map(u => [u.id, w[u.id]])); o.dress = Object.fromEntries(RIDERS.filter(x => d[x.id]).map(x => [x.id, d[x.id]])); o.wear = { ...o.wears.pearl }; o.uni = n.uni || m.uni; o.rider = n.rider || m.rider; o.at = n.at; for (const k of ['best', 'bestKids', 'runs', 'seen']) o[k] = Math.max(o[k], p[k]); if (!o.name) o.name = p.name; return o;
}
// who goes out, and in what. An outfit names a thing of every kind; "own" is what they were born with
export const steed = r => unicorn(r.uni) || UNICORNS[0], ridden = r => rider(r.rider) || RIDERS[1];
export const outfit = (r, id = steed(r).id) => ({ uni: id, ...Object.fromEntries(KINDS.map(k => [k.id, r.wears?.[id]?.[k.id] || k.items[0].id])) });
export const attire = (r, id = ridden(r).id) => ({ rider: id, ...Object.fromEntries(WARDROBE.map(k => [k.id, r.dress?.[id]?.[k.id] || k.items[0].id])) });
// the same for the drawing: which shapes and colours. Nothing for no rider
export function look(on) {
  const x = rider(on.rider); if (!x?.kind) return null; const get = k => on[k] && on[k] !== 'own' ? ALL.get(`${k}:${on[k]}`)?.set : x.own[k], g = get('gown') || x.own.gown, t = get('tiara'), b = get('back'); return { kind: x.kind, head: x.head, hair: (on.style && on.style !== 'own' && ALL.get(`style:${on.style}`)?.set.hair) || x.hair, wear: g.shape, crown: t?.shape || '', back: b && { kit: b.kit, kind: b.kind, col: b.col, mantle: !!b.mantle }, pal: { gown: g.pal, crown: t?.pal || [], cape: b?.pal || [] }, face: x.face, dye: get('dye') || x.own.dye };
}
// a run's stars: one for every twenty metres, one for every four flowers, and a present for a new best. The page says so too: index.html
export const won = (m, flowers) => ({ way: Math.floor(m / 20), bunch: Math.floor(flowers / 4) });
export const reward = (m, flowers, record) => { const { way, bunch } = won(m, flowers), best = record ? 25 : 0; return { way, bunch, best, all: way + bunch + best }; };
