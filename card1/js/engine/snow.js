// A light fall of soft flakes. Positions are animated in the vertex shader
// from a single time uniform, so a frame costs one draw call and no uploads.
import * as THREE from 'three';

const VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uPixelsPerTan; // drawing-buffer pixels per unit of tan(view angle)
  uniform float uFloor;
  uniform float uDepth;        // height of the volume the flakes wrap around in
  uniform float uDrift;
  attribute vec3 aFlake;       // fall speed, phase, size
  varying float vFade;

  void main() {
    vec3 p = position;
    float fallen = mod(position.y - uFloor - aFlake.x * uTime, uDepth);
    p.y = uFloor + fallen;
    p.x += sin(uTime * 0.31 + aFlake.y) * uDrift;
    p.z += cos(uTime * 0.23 + aFlake.y * 1.7) * uDrift;
    // Fade in at the top and out at the bottom so wrapping is never seen.
    float level = fallen / uDepth;
    vFade = smoothstep(0.0, 0.12, level) * (1.0 - smoothstep(0.88, 1.0, level));
    vec4 viewPosition = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    gl_PointSize = aFlake.z * uPixelsPerTan / -viewPosition.z;
  }
`;

const FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  varying float vFade;

  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float soft = 1.0 - smoothstep(0.0, 1.0, d);
    gl_FragColor = vec4(uColor, soft * soft * uOpacity * vFade);
    #include <colorspace_fragment>
  }
`;

/** Small deterministic generator, so stills and reloads look the same. */
function seededRandom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/**
 * settings: { count, volume: [min, max], fall: [min, max], size: [min, max],
 *             drift, color, opacity }
 * Returns { object, advance(dt), setStrength(0..1), setViewport(heightPx, fovDeg) }.
 */
export function createSnow(settings) {
  const [min, max] = settings.volume;
  const random = seededRandom(20261225);
  const between = (a, b) => a + (b - a) * random();
  const positions = new Float32Array(settings.count * 3);
  const flakes = new Float32Array(settings.count * 3);
  for (let i = 0; i < settings.count; i += 1) {
    positions.set([between(min[0], max[0]), between(min[1], max[1]), between(min[2], max[2])], i * 3);
    flakes.set([between(...settings.fall), between(0, 2 * Math.PI), between(...settings.size)], i * 3);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('aFlake', new THREE.BufferAttribute(flakes, 3));

  const uniforms = {
    uTime: { value: 0 },
    uPixelsPerTan: { value: 1 },
    uFloor: { value: min[1] },
    uDepth: { value: max[1] - min[1] },
    uDrift: { value: settings.drift },
    uColor: { value: new THREE.Color(settings.color) },
    uOpacity: { value: 0 },
  };
  const material = new THREE.ShaderMaterial({
    uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, depthWrite: false,
  });
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false; // the shader moves the flakes, so the static bounds are wrong
  points.renderOrder = 1;       // over every other blended thing in the scene
  points.visible = false;

  return {
    object: points,

    advance(dt) {
      uniforms.uTime.value += dt;
    },

    /** 0 hides the snow entirely; 1 is the full fall. */
    setStrength(strength) {
      uniforms.uOpacity.value = settings.opacity * strength;
      points.visible = strength > 0;
    },

    get visible() {
      return points.visible;
    },

    setViewport(heightPx, fovDeg) {
      uniforms.uPixelsPerTan.value = heightPx / (2 * Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2));
    },
  };
}
