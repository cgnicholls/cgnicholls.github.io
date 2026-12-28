// Shared dimensions, in metres. x right, y up, the runner travels towards -z.
// "s" is distance along the line; an object at s is drawn at z = -(s - origin).
export const LANE = 3.4, OUTER = 9.3, ROOF = 3.75, CAR = 16, GAP = 0.62, PITCH = CAR + GAP;
export const STATION = 0, BRICK = 1, TUNNEL = 2, BRIDGE = 3;
export const MODULE = [24, 24, 18, 24];
export const ABUT = 14, SPAN = 240, SIDE = 96;
const sa = 27 * Math.PI / 180, se = 12.9 * Math.PI / 180;
export const SUN = [Math.sin(sa) * Math.cos(se), Math.sin(se), -Math.cos(sa) * Math.cos(se)];
export const ROUTES = ['HARBOUR LOOP', 'MARBLE HEIGHTS', 'HILLCREST EXPRESS', 'OLD FOUNDRY', 'ORCHARD PARK', 'NORTH QUAY', 'LANTERN SQ', 'NOT IN SERVICE'];
export const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
export const lerp = (a, b, t) => a + (b - a) * t;
export const damp = (a, b, k, dt) => b + (a - b) * Math.exp(-k * dt);
export const smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
// small seeded generator, so a run can be replayed exactly
export function rng(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
export const hash = n => { n = Math.imul(n ^ 0x9E3779B9, 0x85EBCA6B); n ^= n >>> 13; n = Math.imul(n, 0xC2B2AE35); return ((n ^ n >>> 16) >>> 0) / 4294967296; };
