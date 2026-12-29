// Small easing helpers shared by the animation code. All map 0..1 to 0..1.

export const clamp01 = (t) => Math.min(1, Math.max(0, t));

export const lerp = (a, b, t) => a + (b - a) * t;

export const smoothstep = (t) => {
  const k = clamp01(t);
  return k * k * (3 - 2 * k);
};

export const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - ((-2 * t + 2) ** 3) / 2);

/** easeInOutCubic squeezed into the part of 0..1 between `from` and `to`. */
export const easeWithin = (t, from, to) => easeInOutCubic(clamp01((t - from) / (to - from)));

/**
 * Ease to 1 by `settleFrom`, then lift back by `lift` and come to rest: the
 * cover lands, the paper springs up a touch, and it relaxes flat. The motion
 * never passes 1, because the card cannot open beyond flat.
 */
export function easeWithSettle(t, settleFrom, lift) {
  if (t < settleFrom) return easeInOutCubic(t / settleFrom);
  const u = (t - settleFrom) / (1 - settleFrom);
  return 1 - lift * Math.sin(Math.PI * u) ** 2;
}
