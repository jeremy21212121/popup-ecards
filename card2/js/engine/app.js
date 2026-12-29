// Puts the pieces together and runs the card: loading, the phase machine
// (loading -> closed -> opening -> open -> closing -> closed), the single
// piece of state everything follows (theta, the angle between the pages),
// and an on-demand render loop that sleeps whenever nothing is moving.
import * as THREE from 'three';
import { clampTheta } from './kinematics.js';
import { createCameraRig } from './camera.js';
import { createCard } from './card.js';
import { debugRequested, installDebug } from './debug.js';
import { clamp01, easeInOutCubic, easeWithSettle, easeWithin, lerp, smoothstep } from './ease.js';
import { createPopup } from './popup.js';
import { createStage } from './scene.js';
import { createSnow } from './snow.js';
import { createTextureStore, loadManifest } from './textures.js';
import { createUi } from './ui.js';

const DEG = Math.PI / 180;
// A page angle within this of the minimum counts as closed.
const CLOSED_TOLERANCE = 0.5 * DEG;
// The most animation time one frame may cover: after a stall, things pick up
// where they were instead of jumping ahead.
const MAX_FRAME_SECONDS = 0.1;

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

/**
 * Starts the card described by `card` (see cards/card2.js) on `canvas`.
 * Resolves once the first frame is on screen; rejects if the card cannot be
 * shown at all, so the caller can fall back.
 */
export async function start(card, canvas) {
  const [geometry, manifest] = await Promise.all([
    fetchJson(card.geometryUrl),
    loadManifest(new URL('manifest.json', card.assetsUrl)),
  ]);
  const thetaMin = geometry.theta.minDeg * DEG;
  const thetaMax = geometry.theta.maxDeg * DEG;
  const { thickness } = geometry.page;
  const width = geometry.page.width ?? geometry.page.size;   // fold to outer edge
  const height = geometry.page.height ?? geometry.page.size; // along the fold
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // --- scene -----------------------------------------------------------
  const stage = createStage({
    canvas,
    lighting: card.lighting,
    backdrop: card.backdrop,
    tableY: -thickness,
    onContextRestored: () => requestRender(),
  });
  const textures = createTextureStore({ renderer: stage.renderer, manifest, assetsUrl: card.assetsUrl });
  const [paper, popup] = await Promise.all([
    createCard({ geometry, textures, names: card.textures, colors: card.colors }),
    createPopup({ geometry, textures, alphaToCoverage: stage.alphaToCoverage, glow: card.lighting.paperGlow }),
  ]);
  const snow = createSnow(card.snow);
  stage.scene.add(paper.object, popup.object, snow.object);
  // Everything that casts stays inside the volume the left cover sweeps.
  stage.fitShadows(new THREE.Box3(
    new THREE.Vector3(-width, -thickness, -height / 2),
    new THREE.Vector3(width, width, height / 2),
  ));

  const rig = createCameraRig({ canvas, settings: card.camera, views: card.views });
  // Where the front cover's free edge passes while the card opens or closes.
  const coverArc = [];
  for (let deg = 15; deg <= 165; deg += 15) {
    for (const z of [-height / 2, height / 2]) coverArc.push([width * Math.cos(deg * DEG), width * Math.sin(deg * DEG), z]);
  }

  // --- state -----------------------------------------------------------
  let phase = 'loading';
  let theta = thetaMin;
  let view = card.landingView;
  let motion = null;    // the animation in progress, if any
  let roaming = false;  // the viewer has taken the camera off the named view
  let swayTime = 0;     // seconds the landing view has been drifting
  let frozen = false;   // debug stills: nothing moves by itself
  let frameQueued = false;
  let asleep = true;    // no frame queued and none wanted

  const ui = createUi({
    canvas,
    message: card.message,
    actions: { open, close, view: showView, fold, layoutChanged: resize },
  });

  function setPhase(next) {
    phase = next;
    if (next !== 'open') roaming = false;
    ui.setPhase(next);
    rig.setFreeLook(next === 'open' && !frozen);
  }

  function setTheta(next) {
    theta = clampTheta(next, thetaMin);
    paper.setTheta(theta);
    popup.setTheta(theta);
    stage.invalidateShadows();
    ui.setFold((theta - thetaMin) / (thetaMax - thetaMin));
  }

  /** The closed card is on show and allowed to move: the camera drifts and snow falls. */
  const landingIsLive = () => phase === 'closed' && !frozen && !reducedMotion.matches;

  /** The landing view, drifting gently around its fitted pose. */
  function swayedLandingPose() {
    const pose = rig.fit(card.landingView);
    const { azimuthDeg, elevationDeg, period } = card.camera.sway;
    const phaseAngle = (2 * Math.PI * swayTime) / period;
    const amount = smoothstep(swayTime / period); // ease in from rest
    pose.azimuth += amount * azimuthDeg * DEG * Math.sin(phaseAngle);
    pose.elevation += amount * elevationDeg * DEG * Math.sin(phaseAngle * 0.7);
    return pose;
  }

  /** Snow belongs to the landing: it thins out as the card opens. */
  function snowStrength() {
    if (frozen || reducedMotion.matches || phase === 'open' || phase === 'loading') return 0;
    return 1 - smoothstep((theta - thetaMin) / (card.snow.fadeDeg * DEG));
  }

  // --- render loop -----------------------------------------------------
  const timer = new THREE.Timer();
  timer.connect(document);

  function requestRender() {
    if (frameQueued) return;
    frameQueued = true;
    // Waking up: do not count the time spent asleep as a time step.
    if (asleep) timer.reset();
    asleep = false;
    requestAnimationFrame(frame);
  }

  function draw() {
    snow.setStrength(snowStrength());
    stage.render(rig.camera);
  }

  function frame(timestamp) {
    frameQueued = false;
    timer.update(timestamp);
    const dt = THREE.MathUtils.clamp(timer.getDelta(), 0, MAX_FRAME_SECONDS);
    let moving = false;

    if (motion) {
      motion.elapsed += dt;
      const t = clamp01(motion.elapsed / motion.duration);
      if (motion.toTheta !== undefined) setTheta(lerp(motion.fromTheta, motion.toTheta, motion.easeTheta(t)));
      // The destination is fitted afresh each frame, so a resize in mid-flight is harmless.
      let pose = rig.mix(motion.fromPose, rig.fit(motion.toView), motion.easePose(t));
      if (motion.room) {
        // Make room for the swinging cover: ease towards a pose that also
        // holds the whole arc its free edge sweeps, and back as it lands.
        const [rise, hold, fall] = motion.room;
        pose = rig.mix(pose, rig.contain(pose, coverArc), easeWithin(t, 0, rise) * (1 - easeWithin(t, hold, fall)));
      }
      if (motion.clearDistance) {
        // Closing from a close-up: back away first, so that the rising cover
        // does not sweep through the lens.
        pose.distance += Math.max(0, motion.clearDistance - pose.distance) * smoothstep(t / card.timings.cameraLead);
      }
      rig.apply(pose);
      if (t >= 1) {
        const { done } = motion;
        motion = null;
        done();
      }
      moving = true;
    } else if (landingIsLive()) {
      swayTime += dt;
      rig.apply(swayedLandingPose());
      moving = true;
    }
    if (rig.update()) moving = true;
    if (snow.visible) {
      snow.advance(dt);
      moving = true;
    }

    draw();
    if (moving) requestRender();
    else asleep = true;
  }

  /**
   * Animate the camera to a named view and, if `toTheta` is given, the page
   * angle with it. The eases map progress 0..1 to 0..1. `room` = [rise, hold,
   * fall] are the shares of the animation by which the camera has made room
   * for the swinging cover, starts to close in again, and is back.
   * `clearDistance` is how far from its target the camera first backs off.
   */
  function play({
    duration, toView, easePose = easeInOutCubic, toTheta, easeTheta = easeInOutCubic, room, clearDistance, done,
  }) {
    motion = {
      elapsed: 0, duration, fromPose: rig.current(), toView, easePose, fromTheta: theta, toTheta, easeTheta, room,
      clearDistance, done,
    };
    requestRender();
  }

  /** Jump straight to a page angle and a named view. */
  function jump(nextTheta, nextView) {
    motion = null;
    setTheta(nextTheta);
    view = nextView;
    rig.apply(rig.fit(nextView));
    ui.setView(nextView);
    requestRender();
  }

  // --- actions ---------------------------------------------------------
  async function open() {
    if (phase !== 'closed') return;
    setPhase('opening');
    if (reducedMotion.matches) {
      await ui.fadeThrough(card.timings.crossFade, () => jump(thetaMax, card.openView));
      setPhase('open');
      return;
    }
    const { settleFrom, settleDeg, cameraLead } = card.timings;
    play({
      duration: card.timings.open,
      toTheta: thetaMax,
      easeTheta: (t) => easeWithSettle(t, settleFrom, (settleDeg * DEG) / (thetaMax - thetaMin)),
      toView: card.openView,
      // The camera gets there first, so the cover swings open inside the frame.
      easePose: (t) => easeWithin(t, 0, settleFrom - cameraLead),
      room: [0.2, 0.5, 0.8],
      done() {
        view = card.openView;
        ui.setView(view);
        setPhase('open');
      },
    });
  }

  async function close() {
    if (phase !== 'open') return;
    setPhase('closing');
    ui.setView(null);
    swayTime = 0;
    if (reducedMotion.matches) {
      await ui.fadeThrough(card.timings.crossFade, () => jump(thetaMin, card.landingView));
      setPhase('closed');
      return;
    }
    play({
      duration: card.timings.close,
      toTheta: thetaMin,
      toView: card.landingView,
      // And it holds back here, until the cover is on its way down.
      easePose: (t) => easeWithin(t, card.timings.cameraLead, 1),
      room: [0.36, 0.76, 1],
      clearDistance: card.camera.orbit.coverClearance,
      done() {
        view = card.landingView;
        setPhase('closed');
      },
    });
  }

  /** Glide to a named view while the card is open. */
  function showView(name) {
    if (phase !== 'open') return;
    roaming = false;
    view = name;
    ui.setView(name);
    if (reducedMotion.matches || frozen) {
      rig.apply(rig.fit(name));
      requestRender();
      return;
    }
    rig.setFreeLook(false);
    play({ duration: card.timings.view, toView: name, done: () => rig.setFreeLook(phase === 'open') });
  }

  /** The fold slider: 0 is closed, 1 is flat open. */
  function fold(fraction) {
    if (phase !== 'open') return;
    setTheta(lerp(thetaMin, thetaMax, clamp01(fraction)));
    requestRender();
  }

  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    stage.setSize(width, height);
    rig.setViewport(width, height, ui.insets());
    snow.setViewport(stage.renderer.domElement.height, card.camera.fov);
    // Animations re-fit their destination every frame; at rest, re-fit here,
    // unless the viewer has chosen their own angle, which is theirs to keep.
    if (!motion && !(phase === 'open' && roaming)) {
      rig.apply(landingIsLive() ? swayedLandingPose() : rig.fit(view));
      if (phase === 'open') ui.setView(view);
    }
    // Resizing clears the canvas, so draw now rather than a frame later.
    draw();
    requestRender();
  }

  rig.onFreeLook(requestRender, () => {
    roaming = true;
    ui.setView(null);
  });
  new ResizeObserver(resize).observe(canvas);
  reducedMotion.addEventListener('change', requestRender);

  // --- first frame -----------------------------------------------------
  setTheta(thetaMin);
  resize();
  draw();

  let markReady = () => {};
  if (debugRequested()) {
    ({ markReady } = installDebug({
      renderer: stage.renderer,
      state: () => ({ theta, view, phase }),
      /** Freeze the card at a page angle and view, and draw it right now. */
      still({ theta: nextTheta = theta, view: nextView = view, showOverlay }) {
        frozen = true;
        ui.setStill(showOverlay);
        jump(nextTheta, nextView);
        setPhase(theta - thetaMin < CLOSED_TOLERANCE ? 'closed' : 'open');
        draw();
      },
    }));
  }

  setPhase('closed');
  requestRender();
  await ui.revealed();
  markReady();
}
