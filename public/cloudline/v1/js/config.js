// Shared dimensions, in metres. x right, y up, the unicorn runs towards -z.
// "s" is distance along the line; an object at s is drawn at z = -(s - origin).
export const LANE = 3.4, ROOF = 3.75, CAR = 16, GAP = 0.62, PITCH = CAR + GAP, HALFW = 1.42;
export const VALLEY = 0, HALLS = 1, CAVE = 2, DUSK = 3, VEIL = 4;
export const NAMES = ['Blossom Valley', 'Cloud Halls', 'Crystal Cave', 'Sunset Isles', 'The Veil'];
export const MODULE = [24, 24, 18, 24, 24];
const dir = (az, el) => { const a = az * Math.PI / 180, e = el * Math.PI / 180; return [Math.sin(a) * Math.cos(e), Math.sin(e), -Math.cos(a) * Math.cos(e)]; };
export const SUNS = [dir(62, 40), dir(24, 8)];              // morning light from the side, a low sun ahead at dusk
export const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
export const lerp = (a, b, t) => a + (b - a) * t;
export const damp = (a, b, k, dt) => b + (a - b) * Math.exp(-k * dt);
export const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
// small seeded generator, so a run can be replayed exactly
export function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export const hash = n => { n = Math.imul(n ^ 0x9E3779B9, 0x85EBCA6B); n ^= n >>> 13; n = Math.imul(n, 0xC2B2AE35); return ((n ^ n >>> 16) >>> 0) / 4294967296; };
// light by place: from above, the sides, ahead, behind, below; the sun; the air and its glow towards the sun; how thick the air is
export const LIGHT = {
  AU: [[2.9, 3.5, 4.5], [3.3, 3.8, 4.8], [.95, .80, 1.45], [1.55, 1.25, 1.95], [3.4, 3.3, 3.5]], AS: [[2.5, 2.8, 3.2], [3.1, 3.4, 4.0], [.85, .68, 1.25], [1.75, 1.20, 1.55], [3.2, 3.0, 3.2]], AF: [[2.6, 3.0, 3.5], [3.2, 3.6, 4.2], [1.15, .92, 1.45], [3.6, 2.10, 1.60], [3.3, 3.1, 3.3]], AB: [[2.3, 2.6, 3.1], [2.9, 3.2, 3.8], [.75, .62, 1.20], [1.70, 1.34, 1.95], [3.1, 3.0, 3.2]], AD: [[1.5, 1.8, 1.15], [2.6, 2.75, 3.0], [.60, .42, .95], [1.50, .95, 1.15], [3.0, 2.8, 3.0]],
  SUN: [[9.4, 8.5, 7.0], [9.6, 8.8, 7.4], [6.5, 5.2, 7.5], [10.5, 5.6, 2.7], [3.0, 2.7, 2.5]], FOG: [[.62, .82, 1.08], [.92, 1.04, 1.22], [.20, .13, .34], [.78, .50, .62], [1.55, 1.42, 1.50]], GLOW: [[.55, .46, .30], [.62, .50, .32], [.16, .10, .20], [1.65, .82, .34], [.45, .36, .26]], FD: [.0030, .0028, .0110, .0024, .040], COV: [1, 1, .16, 1, 1],
};
