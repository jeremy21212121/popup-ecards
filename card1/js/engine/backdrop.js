// The backdrop: a dark, matte table that receives the card's shadow, and a
// vignette that closes in from the corners of the picture. Both are drawn
// before the card, so neither ever dims the card itself.
import * as THREE from 'three';

const TABLE_SPAN = 3;   // table radius, in units of the light pool's outer radius
const TABLE_RINGS = 72;

/**
 * A disc whose vertex colours carry a pool of light: `color` within `inner`
 * of (centre x, z), easing to `edgeColor` by `outer`.
 */
function createTable({ y, color, edgeColor, pool }) {
  const geometry = new THREE.RingGeometry(0, pool.outer * TABLE_SPAN, 96, TABLE_RINGS);
  const { position } = geometry.attributes;
  const colors = new Float32Array(position.count * 3);
  const shade = new THREE.Color();
  for (let i = 0; i < position.count; i += 1) {
    const radius = Math.hypot(position.getX(i), position.getY(i));
    shade.lerpColors(color, edgeColor, THREE.MathUtils.smoothstep(radius, pool.inner, pool.outer));
    shade.toArray(colors, i * 3);
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(pool.centre[0], y, pool.centre[1]);
  // Dithering keeps the long dark gradient from banding.
  const mesh = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ vertexColors: true, dithering: true }));
  mesh.receiveShadow = true;
  return mesh;
}

const VIGNETTE_VERTEX = /* glsl */ `
  varying vec2 vScreen;
  void main() {
    vScreen = position.xy;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const VIGNETTE_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;   // display (sRGB) values: it is blended as drawn
  uniform vec3 uShape;   // radius where it starts, radius where it is full, strength
  varying vec2 vScreen;
  void main() {
    float amount = smoothstep(uShape.x, uShape.y, length(vScreen)) * uShape.z;
    // Premultiplied output, so this dither survives the blend and the
    // gradient does not band.
    float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    gl_FragColor = vec4(uColor * amount + grain / 255.0, amount);
  }
`;

/**
 * A screen-filling sheet that fades the picture's corners to `color`. Radii
 * are in half-screens: 1 touches the middle of each edge, about 1.41 is the
 * corner.
 */
function createVignette({ color, from, to, strength }) {
  const material = new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: color.clone().convertLinearToSRGB() },
      uShape: { value: new THREE.Vector3(from, to, strength) },
    },
    vertexShader: VIGNETTE_VERTEX,
    fragmentShader: VIGNETTE_FRAGMENT,
    // Blended, yet not flagged transparent: that keeps it in the opaque
    // pass, where it can be ordered between the table and the card.
    blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneMinusSrcAlphaFactor,
    depthTest: false,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  mesh.frustumCulled = false;
  return mesh;
}

/**
 * settings: { tableColor, vignetteColor, pool: { centre: [x, z], inner, outer },
 *             vignette: { from, to, strength } }
 * `y` is the height of the table top.
 * Returns { object, rimColor }: the group to add to the scene and the table's
 * colour at its rim, which the scene's clear colour has to continue.
 */
export function createBackdrop(settings, y) {
  const rimColor = new THREE.Color(settings.vignetteColor);
  const table = createTable({ y, color: new THREE.Color(settings.tableColor), edgeColor: rimColor, pool: settings.pool });
  const vignette = createVignette({ color: rimColor, ...settings.vignette });
  // Draw order: table, then vignette, then (at the default order) the card.
  table.renderOrder = -2;
  vignette.renderOrder = -1;
  const object = new THREE.Group();
  object.add(table, vignette);
  return { object, rimColor };
}
