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
export const GAMES = [story, captain, floors, next, missing, odd, fair, size, shape, sound, feel];
export const ELSEWHERE = [{ id: 'ferry', name: 'Ferry', about: 'One more, quick look, make ten', href: '../../ferry/' }, { id: 'shop', name: 'Harbour Shop', about: 'Fetch things, or work the till', href: '../../shop/' }];
import { NAMES } from './names.js';
const CLEAR = { duck: 'a yellow duck', croissant: 'a tasty croissant', jug: 'a milk jug', book: 'some books', pear: 'some pears', ladder: 'a tall ladder' }; // the voice says these more clearly than the bare word
const cap = t => t[0].toUpperCase() + t.slice(1);
/** Said in every game. */
export const CORE = { 'c.yes0': 'Yes!', 'c.yes1': 'That’s it!', 'c.yes2': 'Well done!', 'c.yes3': 'You got it!', 'c.yes4': 'Good looking!', 'c.yes5': 'Lovely!', 'c.not0': 'Not that one. Have another look.', 'c.not1': 'Nearly. Try again.', 'c.lamp': 'You remembered! A harbour light comes on.', 'c.end': 'All done. Well done!', 'c.up': 'You are ready for harder ones!', 'c.why': 'How did you know? Tell a grown-up!', 't.ferry': 'Ferry!', 't.shop': 'Harbour Shop!', ...Object.fromEntries(Object.entries(NAMES).map(([k, n]) => ['i.' + k, cap(CLEAR[k] || (k.startsWith('flag_') || /s$/.test(n) ? n : (/^[aeiou]/.test(n) ? 'an ' : 'a ') + n)) + '.'])), ...Object.fromEntries(GAMES.map(g => ['t.' + g.id, g.name.replace(/[?!]?$/, m => m || '!')])) };
