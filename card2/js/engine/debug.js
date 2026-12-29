// The hook tools/shoot.mjs drives, installed only when the URL has ?debug=1.
//
//   window.__card.ready                              true once loaded and drawn
//   window.__card.setState({ thetaDeg, view, ui })   apply at once, no animation
//   window.__card.info()                             renderer and state summary
import * as THREE from 'three';

const DEG = Math.PI / 180;

export const debugRequested = () => new URLSearchParams(window.location.search).get('debug') === '1';

const nextFrame = () => new Promise((resolve) => { requestAnimationFrame(resolve); });

/**
 * app: { renderer, state(), still({ theta, view, showOverlay }) } where
 * state() returns { theta, view, phase } and still() freezes the card in the
 * given state and renders it.
 */
export function installDebug(app) {
  window.__card = {
    ready: false,

    async setState({ thetaDeg, view, ui } = {}) {
      app.still({
        theta: thetaDeg === undefined ? undefined : thetaDeg * DEG,
        view,
        showOverlay: ui !== false,
      });
      await nextFrame();
      await nextFrame();
    },

    info() {
      const { renderer } = app;
      const gl = renderer.getContext();
      const names = gl.getExtension('WEBGL_debug_renderer_info');
      const { theta, view, phase } = app.state();
      return {
        three: THREE.REVISION,
        renderer: gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER),
        samples: renderer.capabilities.samples,
        maxTextureSize: renderer.capabilities.maxTextureSize,
        thetaDeg: theta / DEG,
        view,
        phase,
      };
    },
  };
  return {
    markReady() {
      window.__card.ready = true;
    },
  };
}
