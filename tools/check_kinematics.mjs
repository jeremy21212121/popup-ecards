// Invariants of the pop-up mechanism, checked without a browser.
// Usage: node tools/check_kinematics.mjs [--card card2]   (default card1, or $CARD)
//
// The geometry comes from <card>/js/cards/<card>.json and, for each slice
// texture that has been built, from <card>/assets/manifest.json, which records
// where the paper actually is (see lib/alpha.py: paper_extent).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const cardArg = process.argv.indexOf('--card');
const cardName = cardArg >= 0 ? process.argv[cardArg + 1] : (process.env.CARD || 'card1');
const {
  latticeState, sliceToLattice, latticePoint, hingeToWorld, minClearHeight, sliceTransform,
} = await import(`../${cardName}/js/engine/kinematics.js`);

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const geo = JSON.parse(readFileSync(join(root, `${cardName}/js/cards/${cardName}.json`), 'utf8'));
let manifest = { textures: {} };
try {
  manifest = JSON.parse(readFileSync(join(root, `${cardName}/assets/manifest.json`), 'utf8'));
} catch { /* no assets built yet */ }

const DEG = Math.PI / 180;
const m = geo.lattice.m;
const d = Math.SQRT2 * m;
const page = geo.page.width ?? geo.page.size;        // fold to outer edge
const pageHeight = geo.page.height ?? geo.page.size; // along the fold
const thetaMin = geo.theta.minDeg * DEG;
const EPS = 1e-6;
const CLEARANCE_TOLERANCE = 0.45; // mm; matches lint_chamfer in lib/alpha.py

let failures = 0;
const fail = (msg) => { failures += 1; console.error('FAIL  ' + msg); };
const ok = (msg) => console.log('ok    ' + msg);
const note = (msg) => console.log('note  ' + msg);

// --- 1. Fully open: families square to each other, base on the card. -------
{
  const st = latticeState(Math.PI, d);
  if (Math.abs(st.alpha - Math.PI / 4) > EPS) fail(`alpha at 180° is ${st.alpha / DEG}°, expected 45°`);
  else if (Math.abs(st.z0) > EPS) fail(`z0 at 180° is ${st.z0}, expected 0`);
  else ok('open: alpha = 45°, base height = 0');
}

// --- 2. Attachment corners stay on their pages for every angle. -----------
{
  let worst = 0;
  for (let deg = geo.theta.minDeg; deg <= 180; deg += 0.5) {
    const theta = deg * DEG;
    const st = latticeState(theta, d);
    const left = hingeToWorld(theta, latticePoint(st, -m, m, 0));
    const right = hingeToWorld(theta, latticePoint(st, m, -m, 0));
    // Right page is the fixed plane y = 0; the corner sits d from the fold.
    worst = Math.max(worst, Math.hypot(right[0] - d, right[1], right[2]));
    // Left page is the right page rotated about the fold by (theta - PI).
    const a = theta - Math.PI;
    const expected = [-d * Math.cos(a), -d * Math.sin(a), 0];
    worst = Math.max(worst, Math.hypot(left[0] - expected[0], left[1] - expected[1], left[2]));
  }
  if (worst > 1e-9) fail(`attachment corners drift off the pages by up to ${worst} mm`);
  else ok('attachment corners lie on their pages across the sweep');
}

// --- 3. sliceTransform agrees with latticePoint. -------------------------
{
  let worst = 0;
  for (const deg of [3, 30, 90, 150, 180]) {
    const st = latticeState(deg * DEG, d);
    for (const sl of geo.slices) {
      const t = sliceTransform(st, sl.family, sl.offset);
      for (const s of [-20, 0, 13]) {
        const viaTransform = [t.x + s * Math.cos(t.rotY), t.y + 5, t.z - s * Math.sin(t.rotY)];
        const [p, q] = sliceToLattice(sl.family, sl.offset, s);
        const direct = latticePoint(st, p, q, 5);
        worst = Math.max(worst, Math.hypot(...viaTransform.map((v, i) => v - direct[i])));
      }
    }
  }
  if (worst > 1e-9) fail(`sliceTransform and latticePoint disagree by ${worst} mm`);
  else ok('slice transforms match the lattice mapping');
}

// --- 4. Where each piece of paper is, in its slice's (s, h) frame. ---------
// Returns { sMin, sMax, hMax, columns: [{ s, floor }] }: `floor` is the lowest
// paper in a narrow column at s. Unbuilt textures fall back to their canvas
// rectangle, which is the worst case.
function paperOf(name, flipS, sOffset, hOffset) {
  const built = manifest.textures?.[name]?.paper;
  const columns = [];
  let sMin; let sMax; let hMax; let exact;
  if (built) {
    ({ sMin, sMax, hMax } = built);
    built.floor.h.forEach((h, i) => {
      if (h !== null) columns.push({ s: built.floor.s0 + (i + 0.5) * built.floor.step, floor: h });
    });
    exact = true;
  } else {
    const b = geo.textures[name];
    if (!b) throw new Error(`no bounds for texture "${name}"`);
    ({ sMin, sMax, hMax } = b);
    for (let s = sMin; s <= sMax; s += 0.5) columns.push({ s, floor: b.hMin ?? 0 });
    exact = false;
  }
  const sign = flipS ? -1 : 1;
  return {
    exact,
    sMin: (flipS ? -sMax : sMin) + sOffset,
    sMax: (flipS ? -sMin : sMax) + sOffset,
    hMax: hMax + hOffset,
    columns: columns.map((c) => ({ s: sign * c.s + sOffset, floor: c.floor + hOffset })),
  };
}

const pieces = [];
for (const sl of geo.slices) {
  pieces.push({ id: sl.id, sl, ...paperOf(sl.texture, sl.flipS, sl.sShift ?? 0, 0) });
  for (const c of sl.children ?? []) {
    pieces.push({ id: `${sl.id}/${c.id}`, sl, ...paperOf(c.texture, c.flipS, c.s, c.h) });
  }
}
const unbuilt = [...new Set(pieces.filter((p) => !p.exact).map((p) => p.id))];
if (unbuilt.length) note(`no built texture yet, using canvas bounds: ${unbuilt.join(', ')}`);

// --- 5. Nothing is pressed into a page as the card closes. ----------------
// Beyond the glued square the pages close in on the sculpture, so paper there
// must hang high enough. The requirement is greatest with the card shut.
{
  const shut = latticeState(thetaMin, d);
  let tightest = { margin: Infinity };
  for (const piece of pieces) {
    let worst = { short: 0 };
    for (const col of piece.columns) {
      const [p, q] = sliceToLattice(piece.sl.family, piece.sl.offset, col.s);
      const need = minClearHeight(shut, p, q, m);
      if (need <= 0) continue;
      const margin = col.floor - need;
      if (margin < tightest.margin) tightest = { margin, id: piece.id, s: col.s };
      if (-margin > worst.short) worst = { short: -margin, s: col.s, need, floor: col.floor };
    }
    if (worst.short > CLEARANCE_TOLERANCE) {
      fail(`${piece.id}: paper at s = ${worst.s.toFixed(1)} mm reaches down to h = ${worst.floor.toFixed(1)} mm ` +
        `but must stay above ${worst.need.toFixed(1)} mm to clear the page when the card is shut`);
    }
  }
  if (Number.isFinite(tightest.margin)) {
    ok(`fold clearance: tightest spot is ${tightest.id} at s = ${tightest.s.toFixed(1)} mm, ` +
      `${tightest.margin.toFixed(1)} mm to spare`);
  } else {
    ok('fold clearance: no paper lies beyond the glued square');
  }
}

// --- 6. The shut sculpture fits inside the card. --------------------------
{
  const shut = latticeState(thetaMin, d);
  let reach = { v: 0 };
  let along = { v: 0 };
  for (const piece of pieces) {
    for (const s of [piece.sMin, piece.sMax]) {
      const [p, q] = sliceToLattice(piece.sl.family, piece.sl.offset, s);
      const top = latticePoint(shut, p, q, piece.hMax);
      if (top[1] > reach.v) reach = { v: top[1], id: piece.id };
      if (Math.abs(top[2]) > along.v) along = { v: Math.abs(top[2]), id: piece.id };
    }
  }
  if (reach.v > page - 3) fail(`shut, ${reach.id} reaches ${reach.v.toFixed(1)} mm from the fold; the page is ${page} mm`);
  else ok(`shut, the sculpture reaches ${reach.v.toFixed(1)} mm from the fold (${reach.id}; page ${page} mm)`);
  if (along.v > pageHeight / 2 - 3) fail(`shut, ${along.id} extends ${along.v.toFixed(1)} mm along the fold; half the page is ${pageHeight / 2} mm`);
  else ok(`shut, the sculpture extends ±${along.v.toFixed(1)} mm along the fold (${along.id}; half page ${pageHeight / 2} mm)`);
}

// --- 7. The card never closes to coplanar. -------------------------------
if (thetaMin <= 0) fail('theta.minDeg must be positive so the closed card is never coplanar');

console.log(failures ? `\n${failures} check(s) failed` : '\nall kinematic checks passed');
process.exit(failures ? 1 : 0);
