// Runs the solver off the main thread. Protocol: {id, op, args} -> {id, ok, value}
let X, mem;
const wasi = new Proxy({}, { get: (_, k) => (...a) => {
  if (k === 'proc_exit') throw new Error('solver stopped');
  if (k === 'fd_write') { new DataView(mem.buffer).setUint32(a[3], 0, true); return 0; }
  return 0;
}});
const ints = (p, n) => Array.from(new Int32Array(mem.buffer, p, n));
const floats = (p, n) => Array.from(new Float32Array(mem.buffer, p, n));

async function fetchBytes(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const rd = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
const unb64 = t => { const s = atob(t), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return b; };

const ops = {
  async init({ wasmUrl, valueUrls }) {
    let got = 0;
    const tick = n => { got += n; postMessage({ progress: got }); };
    const dec = new TextDecoder();
    const [w, ...v] = await Promise.all([fetchBytes(wasmUrl, tick), ...valueUrls.map(u => fetchBytes(u, tick))]);
    const text = b => dec.decode(b).trim();
    const { instance } = await WebAssembly.instantiate(unb64(text(w)), { wasi_snapshot_preview1: wasi });
    X = instance.exports;
    mem = X.memory;
    X._initialize?.();
    const chunks = v.map(b => unb64(text(b)));
    const n = chunks.reduce((s, c) => s + c.length, 0);
    const p = X.alloc(n);
    const heap = new Uint8Array(mem.buffer);
    let o = p;
    for (const c of chunks) { heap.set(c, o); o += c.length; }
    if (!X.init(n)) throw new Error('the solver\'s networks did not load');
    return true;
  },
  search({ iters, every }) { X.set_search(...iters, ...every); return true; },
  newGame({ seat, lo, hi }) { X.new_game(seat, lo, hi); return ops.state(); },
  state() { return ints(X.state(), 96); },
  think() {
    const t = performance.now(), before = X.solve_count();
    X.think();
    return { ms: performance.now() - t, solved: X.solve_count() > before, beliefs: floats(X.beliefs(), 5), ...ops.look() };
  },
  look() { const s = ops.state(); return { s, coach: s[14] === 0 ? floats(X.coach(), 8).slice(0, s[17]) : [] }; },
  act({ a }) { const flags = X.act(a); return { flags, ...ops.look() }; },
  bot() { const a = X.bot_choice(), flags = X.act(a); return { a, flags, ...ops.look() }; },
  reveal() { return ints(X.reveal(), 2); },
};
onmessage = async e => {
  const { id, op, args } = e.data;
  try { postMessage({ id, ok: true, value: await ops[op](args || {}) }); }
  catch (err) { postMessage({ id, ok: false, value: String(err && err.message || err) }); }
};
