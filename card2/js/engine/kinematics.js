// Sliceform pop-up kinematics.
//
// Pure functions with no three.js dependency, so the same code drives the
// renderer and tools/check_kinematics.mjs.
//
// Frames (millimetres):
//   world  : origin at the centre of the fold, +X toward the right page,
//            +Y out of the open card, +Z toward the bottom edge / the viewer.
//            The right page (back cover) lies fixed in the plane y = 0.
//   hinge  : the world frame rotated about Z so that +Y is the bisector of
//            the two pages. The pop-up lives in this frame.
//   lattice: (p, q, h). p runs along slice family A, q along family B,
//            h up the slot axes. Family A slices are planes q = offset with
//            in-slice coordinate s = p; family B slices are planes
//            p = offset with s = -q. With that choice every slice faces the
//            viewer and +s always points toward world +X.

/** Clamp a page angle (radians) to the range the card can physically reach. */
export function clampTheta(theta, thetaMin) {
  return Math.min(Math.PI, Math.max(thetaMin, theta));
}

/**
 * Lattice state for page angle theta (radians, PI = flat open).
 * d is the distance of the two attachment corners from the fold (= sqrt(2) * m).
 */
export function latticeState(theta, d) {
  const half = theta / 2;
  const sinA = Math.sin(half) / Math.SQRT2;
  const alpha = Math.asin(sinA);
  return { theta, half, alpha, sinA, cosA: Math.cos(alpha), z0: d * Math.cos(half) };
}

/** Rotations about the fold (world Z) of the hinge frame and of the left page. */
export function hingeAngles(theta) {
  return { hinge: (theta - Math.PI) / 2, leftPage: theta - Math.PI };
}

/** Hinge-frame placement of a slice's anchor point (s = 0, h = 0). */
export function sliceTransform(state, family, offset) {
  return {
    x: (family === 'A' ? -offset : offset) * state.sinA,
    y: state.z0,
    z: -offset * state.cosA,
    rotY: family === 'A' ? Math.PI / 2 - state.alpha : state.alpha - Math.PI / 2,
  };
}

/** Lattice (p, q) of the point at in-slice coordinate s. */
export function sliceToLattice(family, offset, s) {
  return family === 'A' ? [s, offset] : [offset, -s];
}

/** Hinge-frame position of lattice point (p, q, h). */
export function latticePoint(state, p, q, h) {
  return [(p - q) * state.sinA, state.z0 + h, -(p + q) * state.cosA];
}

/** Hinge frame -> world frame. */
export function hingeToWorld(theta, [x, y, z]) {
  const phi = (theta - Math.PI) / 2;
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  return [x * c - y * s, x * s + y * c, z];
}

/**
 * Lowest h at lattice (p, q) that stays between the pages at this angle.
 * Negative or zero wherever |p - q| <= 2m, i.e. everywhere except past the
 * left and right attachment corners.
 */
export function minClearHeight(state, p, q, m) {
  return ((Math.abs(p - q) - 2 * m) * Math.cos(state.half)) / Math.SQRT2;
}
