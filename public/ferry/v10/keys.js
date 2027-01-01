// The keyboard, for playing on a Mac. Anything that can be tapped and shows a number or a letter can be typed: number pads,
// answers with a number on, spelling tiles, the till. Return means the tick, and Delete rubs out. Shared by all three apps.
const seen = e => { if (e.disabled || !e.getClientRects().length || e.closest('[inert]')) return false; const c = getComputedStyle(e); return c.visibility === 'visible' && c.pointerEvents !== 'none'; }, words = b => b.textContent.trim();
const hit = b => { if (!b) return false; b.classList.add('typed'); setTimeout(() => b.classList.remove('typed'), 130); b.click(); return true; };
/** `root()` is the part of the page that is being played on now. Something in it with data-key may take keys for itself. */
export function keyboard(root) {
  let typed = '', wait, last = 0; const clear = () => { typed = ''; clearTimeout(wait); wait = 0; };
  addEventListener('click', e => { if (e.detail) e.target.closest?.('button')?.blur(); }); // after a click, Return must not press the same button again
  addEventListener('keydown', e => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return; const a = document.activeElement; if (a?.matches?.('input,textarea,select')) return; const R = root(); if (!R) return; const k = /^Numpad\d$/.test(e.code) ? e.code[6] : e.key;
    for (const o of R.querySelectorAll('[data-key]')) if (o.key && seen(o) && o.key(k)) return e.preventDefault();
    const B = [...R.querySelectorAll('button')].filter(seen), find = s => B.find(b => b.matches(s)), plain = () => B.filter(b => /^£?\d+([.:]\d+)?p?$/.test(words(b)) && !b.querySelector('.fr') && !b.matches('.dish5,.pile')).map(b => [words(b).replace(/[£p]/g, ''), b]);
    if (k === 'Enter' || k === ' ') { if (a?.matches?.('button,a')) return; e.preventDefault(); if (e.repeat) return; if (typed) { const x = plain().find(x => x[0] === typed); clear(); if (x) return hit(x[1]); } if (k === 'Enter') hit(find('.keyb.ok,.enter') || find('.done,.onward,.turn') || find('#bell.ready') || (R.id === 'title' && find('.go'))); return; }
    if (k === 'Backspace' || k === 'Delete') { e.preventDefault(); clear(); hit(find('.del,.back')); return; }
    if (e.repeat) return;
    if (/^[\d.:]$/.test(k)) { const pad = B.find(b => b.matches('.keyb,.keys button,#payF button') && words(b) === k); if (pad) { e.preventDefault(); return hit(pad); } const P = plain(); if (!P.length) return; e.preventDefault(); if (Date.now() - last > 2500) clear(); last = Date.now(); const go = t => { const x = P.find(x => x[0] === t), more = P.some(x => x[0] !== t && x[0].startsWith(t)); clearTimeout(wait); if (x && !more) { clear(); hit(x[1]); return true; } if (!more) return false; typed = t; if (x) wait = setTimeout(() => { clear(); if (seen(x[1])) hit(x[1]); }, 700); return true; }; if (!go(typed + k)) { clear(); go(k); } return; }
    if (/^[a-z'’]$/i.test(k)) { const c = k === "'" ? '’' : k.toLowerCase(), b = B.find(b => words(b).toLowerCase() === c); if (b) { e.preventDefault(); hit(b); } }
  });
}
