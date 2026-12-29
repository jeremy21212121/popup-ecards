// Everything about this particular card that is not geometry: where its files
// live, how it is lit and framed, how long things take, and what it says.
// Geometry (page size, slice list, texture bounds) lives in card2.json.
// Lengths are millimetres in the world frame described in engine/kinematics.js.

/** The eight corners of an axis-aligned box, for view framing. */
function box([x0, y0, z0], [x1, y1, z1]) {
  const corners = [];
  for (const x of [x0, x1]) for (const y of [y0, y1]) for (const z of [z0, z1]) corners.push([x, y, z]);
  return corners;
}

const PAGE = 127;      // fold to outer edge
const HALF = 178 / 2;  // half the card's height (along the fold)
const TREE = 81;       // top of the star above the open card
const SPREAD = box([-PAGE, 0, -HALF], [PAGE, 0, HALF]);
// The sculpture: the fence square stands corner-on to the fold, the
// characters outside it reach about 58 mm, the tree's star TREE.
const REACH = 47;
const POPUP = [
  ...[0, 58].flatMap((y) => [[-REACH, y, 0], [REACH, y, 0], [0, y, -REACH], [0, y, REACH]]),
  [0, TREE, 0],
];

export const card = {
  geometryUrl: new URL('./card2.json', import.meta.url).href,
  assetsUrl: new URL('../../assets/', import.meta.url).href,
  // A still of the open card for browsers that cannot draw it in 3D.
  posterFile: 'poster.jpg',
  posterAlt: 'The card standing open: a snowy paper Christmas tree inside a white picket fence, '
    + 'with Santa, a reindeer, a penguin and a gingerbread man around it, between two handwritten pages.',

  // Manifest names of the flat textures.
  textures: {
    pageLeft: 'page_left',
    pageRight: 'page_right',
    coverFront: 'cover_front',
    coverBack: 'cover_back',
  },

  colors: {
    paper: '#F1E4D6',       // stands in for a missing page texture
    cover: '#F3F1EB',       // cover stock: slab edges, spine, missing cover textures
  },

  // Behind the card: a dark, warm table with a pool of light around
  // (centre x, z) that is full strength within `inner` and gone by `outer`,
  // and a vignette closing in on the corners of the picture (radii in
  // half-screens: 1 reaches the middle of each edge).
  backdrop: {
    tableColor: '#33261c',
    vignetteColor: '#060d0a',
    pool: { centre: [30, 0], inner: 150, outer: 800 },
    vignette: { from: 0.45, to: 1.4, strength: 0.94 },
  },

  // A warm key from the upper right front, and a fill that is cool from
  // above and behind the viewer and warm from below.
  // The key comes from the right, as in the photographs: the pop-up's shadow
  // then falls on the empty top of the left page rather than across the
  // right-hand note, and the cover does not shade the pop-up as it lifts.
  // It is only about 30 degrees round from the viewer, so the sheets that
  // face front-left still catch some of it. The fill leans towards the
  // viewer and `paperGlow` (see engine/popup.js) lets the slices show some of
  // their own colour unlit, so those sheets keep their printed colours
  // rather than going dull. Intensities are balanced so that a lit, level surface
  // shows its texture at about face value and one in shadow at about half
  // that.
  lighting: {
    key: { color: '#fff0dc', intensity: 2.4, direction: [0.31, 0.79, 0.53] },
    fill: { sky: '#e4edff', ground: '#8a7a60', intensity: 2.1, direction: [0, 0.5, 0.87] },
    shadow: { radius: 3, biasMm: 1.2 },
    paperGlow: 0.16,
  },

  camera: {
    fov: 35,
    near: 20,
    far: 6000,
    margin: 0.04, // share of the usable viewport kept clear on every side
    // Limits for free look once the card is open.
    orbit: {
      homeView: 'open',
      minElevationDeg: 12,
      maxElevationDeg: 76,   // just above the note views; from straight overhead the sculpture is only lines
      coverClearance: 215,   // closing from nearer than this, the camera backs off first to let the cover past
      maxAzimuthDeg: 75,
      minDistance: 120,
      maxZoomOut: 1.35, // times the home view's fitted distance
    },
    // Idle drift of the landing view.
    sway: { azimuthDeg: 2.2, elevationDeg: 1.1, period: 9 },
  },

  // Named views. `frame` lists the points that must stay in the viewport; the
  // camera distance is solved from them for the current aspect ratio.
  views: {
    cover: { azimuthDeg: 0, elevationDeg: 66, margin: 0.07, frame: box([0, 0, -HALF], [PAGE, 9, HALF]) },
    open: { azimuthDeg: 0, elevationDeg: 40, frame: [...SPREAD, ...box([-10, TREE, -10], [10, TREE, 10])] },
    top: { azimuthDeg: 0, elevationDeg: 90, frame: SPREAD },
    // The note views frame the handwriting rather than the whole page, so it
    // is as large as it can be on a phone.
    left: { azimuthDeg: 0, elevationDeg: 74, frame: box([-PAGE, 0, -30], [-4, 0, HALF]) },
    right: { azimuthDeg: 0, elevationDeg: 74, frame: box([4, 0, -HALF], [PAGE, 0, 40]) },
    closeup: { azimuthDeg: -10, elevationDeg: 30, frame: POPUP },
    // The half-closed card, theta about 100 degrees: the back cover flat,
    // the front cover standing, the pop-up mid-collapse between them.
    half: {
      azimuthDeg: 38,
      elevationDeg: 42,
      frame: [...box([0, 0, -HALF], [PAGE, 0, HALF]), [-22, 125, -HALF], [-22, 125, HALF]],
    },
  },
  landingView: 'cover',
  openView: 'open',

  // Seconds, except where named otherwise.
  timings: {
    open: 3.2,
    close: 1.8,
    view: 0.9,
    settleFrom: 0.8,  // share of the opening after which the cover settles
    settleDeg: 3,     // how far it lifts back before lying flat
    cameraLead: 0.2,  // share of an opening or closing the camera runs ahead of (or behind) the cover
    crossFade: 0.25,  // reduced motion: fade through black instead of moving
  },

  // Soft flakes over the closed card; gone by the time it is `fadeDeg` open.
  snow: {
    count: 110,
    volume: [[-230, -5, -260], [380, 360, 240]],
    fall: [12, 30],  // mm per second
    size: [3.5, 9],  // mm across
    drift: 9,        // mm of sideways wander
    color: '#fff7e6',
    opacity: 0.85,
    fadeDeg: 28,
  },

  // The two handwritten notes, typed out. Empty strings are paragraph breaks.
  message: {
    heading: 'The message',
    notes: [
      {
        label: 'Left page',
        lines: [
          'Merry Christmas & a joyous New Year!',
          'Wishing you the happiest of holidays.',
          'Sending you so much love!',
          '',
          'Your kindness, support & love is the best gift every holiday season.',
          '',
          'Hoping to spend next Christmas together. Always missing you ☺',
          '— Kassia',
        ],
      },
      {
        label: 'Right page',
        lines: [
          'Merry Xmas',
          'Mom & Lloyd',
          '',
          'Sending you love and warm wishes this holiday season',
          '',
          'xoxo',
          'Jeremy',
          '',
          'P.S. Happy New Year!',
        ],
      },
    ],
  },
};
