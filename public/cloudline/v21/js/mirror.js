// What a level, polished surface shows: everything above it, drawn once more as it looks from below, at half the size. Whoever draws the
// surface picks this up at the same spot of the screen, a little blurred.
import * as THREE from '../lib/three.module.min.js';
export class Mirror {
  constructor(r, world) { this.r = r; this.world = world; const c = this.cam = new THREE.Camera(); c.matrixAutoUpdate = c.matrixWorldAutoUpdate = false; this.flip = new THREE.Matrix4(); this.edge = new THREE.Vector4(); this.far = new THREE.Vector4(); this.was = new THREE.Vector3(); }
  // y: how high the surface lies; hide: what is not to be seen in it
  draw(cam, res, y, hide) {
    const U = this.world.U, w = Math.max(2, res.w >> 1), h = Math.max(2, res.h >> 1), t = this.rt ||= new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter }); if (t.width !== w || t.height !== h) { t.dispose(); t.setSize(w, h); }
    const m = this.cam, P = m.projectionMatrix, was = this.was.copy(U.uCam.value), her = U.uHer.value.w; this.flip.set(1, 0, 0, 0, 0, -1, 0, 2 * y, 0, 0, 1, 0, 0, 0, 0, 1); m.matrixWorldInverse.multiplyMatrices(cam.matrixWorldInverse, this.flip); m.matrixWorld.copy(m.matrixWorldInverse).invert(); P.copy(cam.projectionMatrix); U.uInvVP.value.multiplyMatrices(P, m.matrixWorldInverse).invert();
    { const c = this.edge, q = this.far, e = m.matrixWorldInverse.elements, a = P.elements, n = [e[4], e[5], e[6]], d = -(n[0] * (e[4] * y + e[12]) + n[1] * (e[5] * y + e[13]) + n[2] * (e[6] * y + e[14])); c.set(n[0], n[1], n[2], d + .004); q.set((Math.sign(c.x) + a[8]) / a[0], (Math.sign(c.y) + a[9]) / a[5], -1, (1 + a[10]) / a[14]); c.multiplyScalar(2 / c.dot(q)); a[2] = c.x; a[6] = c.y; a[10] = c.z + 1; a[14] = c.w; m.projectionMatrixInverse.copy(P).invert(); } // nothing below the surface may show
    const M = this.world.main.children, off = []; for (const o of hide) if (o.visible) { o.visible = false; off.push(o); } U.uCam.value.set(was.x, 2 * y - was.y, was.z); U.uHer.value.w = 0; for (const o of M) o.matrixWorld.elements[0] = -1; /* turned over, so what faced away now faces the eye */
    this.world.begin(t); this.r.render(this.world.main, m); for (const o of M) o.matrixWorld.elements[0] = 1; for (const o of off) o.visible = true; U.uCam.value.copy(was); U.uHer.value.w = her; return t.texture;
  }
}
