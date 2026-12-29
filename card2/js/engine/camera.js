// Camera rig: named views fitted to the viewport, blending between poses,
// and constrained free look once the card is open.
//
// A pose is { target, azimuth, elevation, distance }: the camera sits
// `distance` from `target` (a THREE.Vector3), `elevation` radians above the
// table and `azimuth` radians round from the +Z axis towards +X.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { lerp } from './ease.js';

const DEG = Math.PI / 180;
const FIT_PASSES = 4;
// Just short of straight down, where "up" on screen would be undefined.
const MAX_ELEVATION = 89.9 * DEG;

/** Unit vectors of a camera looking at its target from (azimuth, elevation). */
function basis(azimuth, elevation) {
  const toCamera = new THREE.Vector3(
    Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation),
  );
  const right = new THREE.Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth));
  const up = new THREE.Vector3().crossVectors(toCamera, right);
  return { toCamera, right, up };
}

/**
 * settings: { fov, near, far, margin, orbit: { homeView, minElevationDeg,
 *             maxElevationDeg, maxAzimuthDeg, minDistance, maxZoomOut } }
 * views:    { name: { azimuthDeg, elevationDeg, frame: [[x, y, z], ...], margin? } }
 */
export function createCameraRig({ canvas, settings, views }) {
  const camera = new THREE.PerspectiveCamera(settings.fov, 1, settings.near, settings.far);
  const tanHalfFov = Math.tan((settings.fov * DEG) / 2);

  const controls = new OrbitControls(camera, canvas);
  controls.enabled = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.rotateSpeed = 0.6;
  // Seen from straight above, paper standing on edge is only a line.
  controls.minPolarAngle = (90 - (settings.orbit.maxElevationDeg ?? 90)) * DEG;
  controls.maxPolarAngle = (90 - settings.orbit.minElevationDeg) * DEG;
  controls.minAzimuthAngle = -settings.orbit.maxAzimuthDeg * DEG;
  controls.maxAzimuthAngle = settings.orbit.maxAzimuthDeg * DEG;
  controls.minDistance = settings.orbit.minDistance;
  // Zoom towards what is under the fingers or the pointer, so pinching on a
  // note enlarges the note rather than the middle of the card.
  controls.zoomToCursor = true;

  // Viewport in CSS pixels; insets are the strips covered by the page's UI.
  const viewport = { width: 1, height: 1, insets: { top: 0, right: 0, bottom: 0, left: 0 } };

  /** Half-extents of the usable area, in units of tan(view angle). */
  function usable(margin) {
    const { width, height, insets } = viewport;
    const keep = 1 - 2 * margin;
    const pxPerTan = height / (2 * tanHalfFov);
    return {
      halfX: Math.max(1, (width - insets.left - insets.right) * keep) / (2 * pxPerTan),
      halfY: Math.max(1, (height - insets.top - insets.bottom) * keep) / (2 * pxPerTan),
    };
  }

  /**
   * The pose that shows a named view as large as the usable viewport allows.
   * The direction is the view's; the distance and the aim point are solved
   * so its frame points fit, centred, inside the insets and margin.
   */
  function fit(name) {
    const view = views[name];
    if (!view) throw new Error(`Unknown view "${name}"`);
    return solve(view.azimuthDeg * DEG, Math.min(view.elevationDeg * DEG, MAX_ELEVATION),
      view.frame.map((p) => new THREE.Vector3(...p)), view.margin ?? settings.margin);
  }

  /** The closest pose looking along (azimuth, elevation) that keeps `points` in the usable area. */
  function solve(azimuth, elevation, points, margin) {
    const { toCamera, right, up } = basis(azimuth, elevation);
    const { halfX, halfY } = usable(margin);
    const target = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
    const relative = new THREE.Vector3();
    /** The frame points in camera axes about the target: x right, y up, z towards the camera. */
    const seen = () => points.map((p) => {
      relative.subVectors(p, target);
      return { x: relative.dot(right), y: relative.dot(up), z: relative.dot(toCamera) };
    });
    /** The nearest the camera can be and still have every point in the usable area. */
    const nearest = (local) => Math.max(
      ...local.map((p) => p.z + Math.max(Math.abs(p.x) / halfX, Math.abs(p.y) / halfY)),
    );
    const middle = (values) => (Math.min(...values) + Math.max(...values)) / 2;

    let distance = nearest(seen());
    // Perspective couples distance and centring, so refine them alternately.
    for (let pass = 0; pass < FIT_PASSES; pass += 1) {
      const local = seen();
      target.addScaledVector(right, middle(local.map((p) => p.x / (distance - p.z))) * distance);
      target.addScaledVector(up, middle(local.map((p) => p.y / (distance - p.z))) * distance);
      distance = nearest(seen());
    }
    return { target, azimuth, elevation, distance };
  }

  /**
   * Free look glides on after the viewer lets go. Spend whatever glide is
   * left at once, so it cannot go on to nudge a pose applied afterwards.
   */
  function stopGlide() {
    // The undamped update would also carry the camera on by the glide that
    // was left, a visible jump; so put the camera back where it is now.
    const position = camera.position.clone();
    const quaternion = camera.quaternion.clone();
    const target = controls.target.clone();
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    camera.position.copy(position);
    camera.quaternion.copy(quaternion);
    controls.target.copy(target);
  }

  /**
   * `pose`, pulled back and re-centred just enough that the `extra` points
   * are in the usable area too. Unchanged when they already are.
   */
  function contain(pose, extra) {
    const elevation = Math.min(pose.elevation, MAX_ELEVATION);
    const { right, up } = basis(pose.azimuth, elevation);
    const { halfX, halfY } = usable(settings.margin);
    const points = extra.map((p) => new THREE.Vector3(...p));
    // What the pose shows now: the usable rectangle at the depth of its target.
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        points.push(pose.target.clone()
          .addScaledVector(right, sx * halfX * pose.distance)
          .addScaledVector(up, sy * halfY * pose.distance));
      }
    }
    return solve(pose.azimuth, elevation, points, settings.margin);
  }

  function apply(pose) {
    if (controls.enabled) stopGlide();
    const { toCamera } = basis(pose.azimuth, Math.min(pose.elevation, MAX_ELEVATION));
    camera.position.copy(pose.target).addScaledVector(toCamera, pose.distance);
    camera.lookAt(pose.target);
    controls.target.copy(pose.target);
  }

  return {
    camera,
    fit,
    contain,
    apply,

    /** The pose the camera is in now, wherever free look has taken it. */
    current() {
      const offset = new THREE.Vector3().subVectors(camera.position, controls.target);
      const distance = offset.length();
      return {
        target: controls.target.clone(),
        azimuth: Math.atan2(offset.x, offset.z),
        elevation: Math.asin(THREE.MathUtils.clamp(offset.y / distance, -1, 1)),
        distance,
      };
    },

    /** The pose a fraction t of the way from a to b. */
    mix(a, b, t) {
      return {
        target: new THREE.Vector3().lerpVectors(a.target, b.target, t),
        azimuth: lerp(a.azimuth, b.azimuth, t),
        elevation: lerp(a.elevation, b.elevation, t),
        distance: lerp(a.distance, b.distance, t),
      };
    },

    setViewport(width, height, insets) {
      Object.assign(viewport, { width, height, insets });
      camera.aspect = width / height;
      // Shift the picture so the camera's aim point lands in the middle of
      // the area the UI leaves free, not the middle of the window.
      const shiftX = (insets.right - insets.left) / 2;
      const shiftY = (insets.bottom - insets.top) / 2;
      if (shiftX || shiftY) camera.setViewOffset(width, height, shiftX, shiftY, width, height);
      else camera.clearViewOffset();
      camera.updateProjectionMatrix();
      controls.maxDistance = fit(settings.orbit.homeView).distance * settings.orbit.maxZoomOut;
    },

    /** Hand the camera to the viewer (drag to look around, pinch or wheel to zoom), or take it back. */
    setFreeLook(enabled) {
      if (controls.enabled && !enabled) stopGlide();
      controls.enabled = enabled;
    },

    /** Advance free-look damping. Returns true while the camera is still moving. */
    update() {
      return controls.enabled && controls.update();
    },

    /** `listener` runs whenever free look moves the camera; `onGrab` when the viewer takes hold. */
    onFreeLook(listener, onGrab) {
      controls.addEventListener('change', listener);
      controls.addEventListener('start', onGrab);
    },
  };
}
