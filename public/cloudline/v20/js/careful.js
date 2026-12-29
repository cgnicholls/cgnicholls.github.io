// The first start on a device that may not cope. Each thing is drawn by itself, and after each one the chip is asked whether it is still
// there. So if one of them is more than the chip can take, its name is known, and the next start leaves it out.
export const tag = m => { const s = m.vertexShader + m.fragmentShader; let h = 7; for (let i = 0; i < s.length; i++) h = Math.imul(h, 31) + s.charCodeAt(i) | 0; return (h >>> 0).toString(36).slice(-4); };
const meshes = scene => { const all = []; scene.traverseVisible(o => { if (o.isMesh) all.push(o); }); return all.sort((a, b) => a.renderOrder - b.renderOrder); };
export function slowly(r, after) {
  return (where, show, climb) => { // climb: a thing that is built up in steps, and what to call when a step has gone well
    const { render } = r; r.render = (scene, camera) => {
      const all = meshes(scene), one = (o, name) => { const to = r.getRenderTarget(); o.visible = true; render.call(r, scene, camera); o.visible = false; after(where, name); r.setRenderTarget(to); }; for (const o of all) o.visible = false;
      try { for (const o of all) { if (climb && o === climb.thing) for (let n = climb.from; n <= climb.to; n++) { o.material = climb.step(n); one(o, `${climb.name} ${n}`); climb.good(n); } else one(o, tag(o.material)); } } finally { for (const o of all) o.visible = true; }
    };
    try { show(); } finally { r.render = render; }
  };
}
export function without(scenes, bad) { if (bad.length) for (const scene of scenes) for (const o of meshes(scene)) if (bad.includes(tag(o.material))) o.parent.remove(o); }
