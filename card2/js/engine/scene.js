// The stage: renderer, lights, shadow set-up and the backdrop. Everything
// behind the card is drawn inside WebGL, so that alpha-to-coverage edges
// never blend against whatever is behind the canvas.
import * as THREE from 'three';
import { createBackdrop } from './backdrop.js';

const UP = new THREE.Vector3(0, 1, 0);
const SMALL_SCREEN_PX = 600; // shorter viewport side below which shadows drop a size

/** True if this browser can provide the WebGL 2 context the renderer needs. */
export function webglAvailable() {
  try {
    return Boolean(document.createElement('canvas').getContext('webgl2'));
  } catch {
    return false;
  }
}

/**
 * Creates the renderer and the lit scene, empty but for the backdrop.
 *   lighting: { key: { color, intensity, direction }, fill: { sky, ground, intensity, direction },
 *               shadow: { radius, biasMm } }   (directions point from the scene towards the light)
 *   backdrop: see createBackdrop; tableY is the height of the table top.
 * Throws if a WebGL context cannot be created.
 */
export function createStage({ canvas, lighting, backdrop, tableY, onContextRestored }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  // The shadow map is redrawn only when something that casts has moved.
  renderer.shadowMap.autoUpdate = false;

  const scene = new THREE.Scene();

  // The fill's "sky" may lean towards the viewer, so that the faces of the
  // pop-up turned away from the key light are not left dull.
  const fill = new THREE.HemisphereLight(lighting.fill.sky, lighting.fill.ground, lighting.fill.intensity);
  fill.position.set(...lighting.fill.direction).normalize();
  scene.add(fill);

  const key = new THREE.DirectionalLight(lighting.key.color, lighting.key.intensity);
  const toLight = new THREE.Vector3(...lighting.key.direction).normalize();
  const smallScreen = Math.min(window.innerWidth, window.innerHeight) < SMALL_SCREEN_PX;
  key.castShadow = true;
  key.shadow.mapSize.setScalar(smallScreen ? 1024 : 2048);
  key.shadow.radius = lighting.shadow.radius;
  key.shadow.normalBias = 0; // would push the wrong way on the back of a double-sided sheet
  scene.add(key, key.target);

  const { object: backdropObject, rimColor } = createBackdrop(backdrop, tableY);
  scene.add(backdropObject);
  // Beyond the table's rim the clear colour takes over, so make it exactly
  // what the lit rim looks like: albedo times the irradiance on a level surface.
  const levelLight = new THREE.Color()
    .lerpColors(fill.groundColor, fill.color, 0.5 + 0.5 * fill.position.y)
    .multiplyScalar(fill.intensity)
    .add(new THREE.Color().copy(key.color).multiplyScalar(key.intensity * toLight.y))
    .multiplyScalar(1 / Math.PI);
  scene.background = rimColor.clone().multiply(levelLight);

  // A lost context is only given back to a page that asks to keep it.
  canvas.addEventListener('webglcontextlost', (event) => event.preventDefault());
  canvas.addEventListener('webglcontextrestored', () => {
    // three.js rebuilds its GPU state on the next render; the shadow map
    // has to be asked for explicitly because auto-update is off.
    renderer.shadowMap.needsUpdate = true;
    onContextRestored();
  });

  return {
    renderer,
    scene,
    alphaToCoverage: renderer.capabilities.samples > 0,

    setSize(width, height) {
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(width, height, false);
    },

    /**
     * Aim the key light at `box` (a THREE.Box3 holding everything that casts,
     * at every page angle) and fit its shadow camera tightly around it.
     */
    fitShadows(box) {
      const centre = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      key.target.position.copy(centre);
      key.position.copy(centre).addScaledVector(toLight, size.length());
      const toLightSpace = new THREE.Matrix4().lookAt(key.position, centre, UP).invert();
      const extent = new THREE.Box3();
      const corner = new THREE.Vector3();
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          for (const z of [box.min.z, box.max.z]) {
            extent.expandByPoint(corner.set(x, y, z).sub(key.position).applyMatrix4(toLightSpace));
          }
        }
      }
      const camera = key.shadow.camera;
      camera.left = extent.min.x;
      camera.right = extent.max.x;
      camera.bottom = extent.min.y;
      camera.top = extent.max.y;
      camera.near = -extent.max.z;
      // A shadow thrown from the top of the box lands this much further on.
      camera.far = -extent.min.z + size.y / toLight.y;
      camera.updateProjectionMatrix();
      key.shadow.bias = -lighting.shadow.biasMm / (camera.far - camera.near);
      renderer.shadowMap.needsUpdate = true;
    },

    invalidateShadows() {
      renderer.shadowMap.needsUpdate = true;
    },

    render(camera) {
      renderer.render(scene, camera);
    },
  };
}
