// Testing mode, for grown-ups: try any game without touching anybody's progress. The harbour, Ferry and the shop share this file.
// While it is on, saves.js never opens the children's records or the login, and never calls the server. It keeps a pretend
// player in this tab instead. Switching it on or off always reloads the page, so the two kinds of record can never meet.
// It ends by itself when the tab is closed, or after half an hour without a touch.
const ON = 'play-testing', REST = 30 * 60e3, DATA = ['harbour-testing-v1', 'ferry-testing-v1', 'shop-testing-v1'];
const now = () => { try { const t = +sessionStorage.getItem(ON); return !!t && Date.now() - t < REST; } catch { return false; } };
const forget = () => { for (const k of [ON, ...DATA]) try { sessionStorage.removeItem(k); } catch {} };
export const TEST = now(); if (!TEST) forget();
const begin = () => { forget(); try { sessionStorage.setItem(ON, Date.now()); } catch {} if (now()) location.reload(); }, end = () => { forget(); location.reload(); };
/** The part of the grown-ups' page that switches it on and off. */
export const testing = () => TEST ? '<div class="testing on"><p><b>You are testing.</b> Every level is open, and nothing you do is saved or sent. The children’s scores and treasures are safe.</p><button id="testEnd">Stop testing</button></div>' : '<div class="testing"><p><b>Testing mode.</b> Try any game at any level. Scores, treasures and decorations stay as they are.</p><button id="testOn">Start testing</button></div>';
addEventListener('click', e => { const b = e.target.closest?.('#testOn,#testEnd,#testB'); if (b) b.id === 'testOn' ? begin() : end(); });
/** If this page and the switch ever disagree (another page changed it, or it ran out), start again before anything is played. */
const check = () => { if (now() !== TEST) { if (TEST) forget(); location.reload(); } }; addEventListener('pageshow', e => e.persisted && check()); document.addEventListener('visibilitychange', () => document.hidden || check()); setInterval(check, 30e3);
if (TEST) { addEventListener('pointerdown', e => { if (now()) { try { sessionStorage.setItem(ON, Date.now()); } catch {} } else { e.stopImmediatePropagation(); check(); } }, { capture: true }); document.documentElement.classList.add('testing-on'); const p = document.createElement('div'); p.id = 'testP'; p.innerHTML = '<b>Testing</b><button id="testB">Stop</button>'; document.body.append(p); }
