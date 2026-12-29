/* Fingers into moves: swipe up to jump, swipe right to dash. No drawing and no clock of its own, so it can be tested by itself.
   A swipe counts as soon as its direction is clear, while the finger is still moving; the move is told how long ago the stroke began, so
   that no time is lost. Every finger is followed by itself, so a thumb resting on the glass gets in nobody's way. One stroke is one move,
   unless it turns a clear corner (up and then right, or right and then up) or stops and starts again. CSS pixels and milliseconds. */
const Touch = (() => {
  const GO = 13, NEXT = 40, REST = 130; // how far a stroke must go to count, how far after turning a corner, and how long a pause ends it
  return on => { // on.jump(age), on.dash(age)
    const F = new Map(), begin = (f, t) => { f.ax = f.x; f.ay = f.y; f.at = t; };
    return {
      down(id, x, y, t) { const f = { x, y, pt: t, did: null }; begin(f, t); F.set(id, f); },
      move(id, x, y, t) {
        const f = F.get(id), mx = f && x - f.x, my = f && y - f.y; if (!f || (!mx && !my)) return;
        if (t - f.pt > REST) { begin(f, f.pt = t); f.did = null; } // it had stopped: a new stroke starts here
        f.x = x; f.y = y; f.pt = t; const right = mx > 0 && mx >= Math.abs(my), up = my < 0 && -my > Math.abs(mx);
        if (f.did === 'dash' ? !up : f.did === 'jump' ? !right : !(mx > 0 || my < 0)) { if (f.did || !right && !up) begin(f, t); return; } // still the same move, or going nowhere useful
        const dx = x - f.ax, dy = y - f.ay, far = f.did ? NEXT : GO, sure = f.did ? 1.6 : 1;
        if (f.did !== 'dash' && dx >= far && dx >= Math.abs(dy) * sure) { f.did = 'dash'; on.dash(t - f.at); begin(f, t); }
        else if (f.did !== 'jump' && -dy >= far && -dy > Math.abs(dx) * sure) { f.did = 'jump'; on.jump(t - f.at); begin(f, t); }
      },
      up(id) { F.delete(id); }, clear() { F.clear(); }
    };
  };
})();
if (typeof module !== 'undefined') module.exports = Touch;
