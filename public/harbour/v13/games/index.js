// The list of games, in the order they appear on the front page. ITEMS are the things in the pictures, with their names.
import next from './next.js';
import missing from './missing.js';
import odd from './odd.js';
import story from './story.js';
import captain from './captain.js';
import fair from './fair.js';
import size from './size.js';
import shape from './shape.js';
import sound from './sound.js';
import feel from './feel.js';
import floors from './floors.js';
import detective from './detective.js';
import lighthouse from './lighthouse.js';
import times from './times.js';
import crates from './crates.js';
import post from './post.js';
import again from './again.js';
import studio from './studio.js';
import choc from './choc.js';
import treasure from './treasure.js';
export const GAMES = [...[story, captain, floors, next, missing, odd, fair, size, shape, sound, feel].map(g => Object.assign(g, { side: 'little' })), choc, treasure, detective, lighthouse, times, crates, post, again, studio];
const FERRY = { id: 'ferry', name: 'Ferry', href: '../../ferry/' }, SHOP = { id: 'shop', name: 'Harbour Shop', href: '../../shop/' };
export const ELSEWHERE = [{ ...FERRY, side: 'little', about: 'One more, one less, quick look' }, { ...SHOP, side: 'little', about: 'Fetch things, and decorate' }, { ...FERRY, side: 'big', about: 'Adding and taking away' }, { ...SHOP, side: 'big', about: 'Work the till, and decorate' }];
/** Treasures to win, one after each game. The pictures are the shop's decorations. */
export const GEMS = { uni: 'A white unicorn', unir: 'A rainbow unicorn', carousel: 'A unicorn carousel', globe: 'A unicorn snow globe', castle: 'A fairy castle', crown: 'A gold crown', crownp: 'A pink sparkly crown', crownr: 'A rainbow star crown', crownice: 'An ice crown', tiara: 'A silver tiara', flowers_w: 'A crown of flowers', horn: 'A unicorn horn', bow: 'A big pink bow', boppers: 'Bobbing stars', party: 'A party hat', wings: 'Fairy wings', wand: 'A magic wand', jewels: 'A jewellery box', pearl: 'A shell with a pearl', crystals: 'Pink crystals', roses: 'Pink roses', cupcakes: 'A tower of cupcakes', sundae: 'An ice cream sundae', lollies: 'A pot of lollipops', teapot: 'A pink teapot', lantern: 'A pink lantern', rainbow: 'A rainbow', moon: 'A sleepy moon', stars: 'Glitter stars', hearts: 'Sparkly hearts', balloons: 'Heart balloons', butterflies: 'Butterflies', mirror: 'A pink glitter ball', wreath: 'A heart of roses', pompoms: 'Paper pompoms', ring: 'A pink lifebuoy' };
import { NAMES } from './names.js';
const CLEAR = { duck: 'a yellow duck', croissant: 'a tasty croissant', jug: 'a milk jug', book: 'some books', pear: 'some pears', ladder: 'a tall ladder' }; // the voice says these more clearly than the bare word
const cap = t => t[0].toUpperCase() + t.slice(1);
/** Said in every game. */
export const CORE = { ...Object.fromEntries(Object.entries(GEMS).map(([k, t]) => ['g.' + k, t + '.'])), 'c.keep': 'It’s yours to keep!', 'c.gems': 'Look at all your treasures!', 'c.nogems': 'Finish a game to win your first treasure!', 'c.yes0': 'Yes!', 'c.yes1': 'That’s it!', 'c.yes2': 'Well done!', 'c.yes3': 'You got it!', 'c.yes4': 'Good looking!', 'c.yes5': 'Lovely!', 'c.not0': 'Not that one. Have another look.', 'c.not1': 'Nearly. Try again.', 'c.lamp': 'You remembered! A harbour light comes on.', 'c.end': 'All done. Well done!', 'c.up': 'You are ready for harder ones!', 'c.why': 'How did you know? Tell a grown-up!', 't.ferry': 'Ferry!', 't.shop': 'Harbour Shop!', 'c.gift': 'Choose a treasure to keep!', ...Object.fromEntries(Object.entries(NAMES).map(([k, n]) => ['i.' + k, cap(CLEAR[k] || (k.startsWith('flag_') || /s$/.test(n) ? n : (/^[aeiou]/.test(n) ? 'an ' : 'a ') + n)) + '.'])), ...Object.fromEntries(GAMES.map(g => ['t.' + g.id, g.name.replace(/[?!]?$/, m => m || '!')])) };
