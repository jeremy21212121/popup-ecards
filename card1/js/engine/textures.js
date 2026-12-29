// Loads the textures listed in assets/manifest.json. A texture the manifest
// does not list has a stand-in, so the card can be worked on while its art is
// still being made: null for flat textures (the caller uses a plain colour)
// and a labelled placeholder for pop-up slices. A manifest or a listed file
// that will not load is an error instead: a recipient should get the
// fallback, never a card with stand-ins in it.
import * as THREE from 'three';

const PLACEHOLDER_PX_PER_MM = 8;

/** The manifest's texture table. Rejects if the manifest cannot be fetched. */
export async function loadManifest(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return (await response.json()).textures ?? {};
}

/**
 * A coloured, labelled sheet with a few holes, sized to the slice's bounds.
 * Its lower corners are cut away beyond |s| = chamferFrom, as real slice art
 * must be to stay clear of the pages while the card folds.
 */
function placeholderCanvas(name, bounds, chamferFrom) {
  const k = PLACEHOLDER_PX_PER_MM;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round((bounds.sMax - bounds.sMin) * k);
  canvas.height = Math.round((bounds.hMax - bounds.hMin) * k);
  const ctx = canvas.getContext('2d');
  const hue = [...name].reduce((sum, ch) => sum + ch.charCodeAt(0) * 37, 0) % 360;
  ctx.fillStyle = `hsl(${hue} 55% 48%)`;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.globalCompositeOperation = 'destination-out';
  for (let i = 0; i < 6; i += 1) {
    ctx.beginPath();
    ctx.arc(canvas.width * (0.2 + 0.12 * i), canvas.height * (0.35 + 0.08 * (i % 3)), canvas.height * 0.05, 0, 2 * Math.PI);
    ctx.fill();
  }
  for (const [end, inward] of [[bounds.sMin, 1], [bounds.sMax, -1]]) {
    const overhang = Math.abs(end) - chamferFrom;
    if (overhang <= 0) continue;
    const x = (end - bounds.sMin) * k;
    ctx.beginPath();
    ctx.moveTo(x, canvas.height);
    ctx.lineTo(x + inward * overhang * k, canvas.height);
    ctx.lineTo(x, canvas.height - (overhang / Math.SQRT2) * k);
    ctx.fill();
  }
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = '#fff';
  ctx.font = `${Math.max(12, canvas.height * 0.12)}px sans-serif`;
  ctx.fillText(name, 6, canvas.height * 0.2);
  return canvas;
}

export function createTextureStore({ renderer, manifest, assetsUrl }) {
  const loader = new THREE.TextureLoader();
  const anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const cache = new Map();

  function prepare(texture) {
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = anisotropy;
    // Upload now, behind the loading screen, rather than on the first frame.
    renderer.initTexture(texture);
    return texture;
  }

  /**
   * The texture for a manifest entry, or null if the manifest has none.
   * Rejects if the file will not load even at a second attempt.
   */
  async function load(name) {
    const entry = manifest[name];
    if (!entry) return null;
    const url = new URL(entry.file, assetsUrl).href;
    const texture = await loader.loadAsync(url)
      .catch(() => loader.loadAsync(url))
      .catch(() => { throw new Error(`${url} could not be loaded`); });
    return prepare(texture);
  }

  async function loadSlice(name, bounds, chamferFrom) {
    const texture = await load(name);
    if (!texture) {
      return {
        texture: prepare(new THREE.CanvasTexture(placeholderCanvas(name, bounds, chamferFrom))),
        width: bounds.sMax - bounds.sMin,
        height: bounds.hMax - bounds.hMin,
        anchorX: -bounds.sMin,
        anchorY: bounds.hMax,
      };
    }
    const { pxPerMm, anchorPx } = manifest[name];
    return {
      texture,
      width: texture.image.width / pxPerMm,
      height: texture.image.height / pxPerMm,
      anchorX: anchorPx[0] / pxPerMm,
      anchorY: anchorPx[1] / pxPerMm,
    };
  }

  /** One load per texture name, however many meshes use it. */
  function once(key, start) {
    if (!cache.has(key)) cache.set(key, start());
    return cache.get(key);
  }

  return {
    /** An opaque page or cover texture, or null if there is none. */
    flat: (name) => once(`flat:${name}`, () => load(name)),

    /**
     * Slice art and its placement in millimetres: { texture, width, height,
     * anchorX, anchorY }, where the anchor is the slice origin (s = 0, h = 0)
     * measured from the image's top-left corner. `bounds` (the slice's entry
     * in the geometry contract) and `chamferFrom` shape the placeholder.
     */
    slice: (name, bounds, chamferFrom) => once(`slice:${name}`, () => loadSlice(name, bounds, chamferFrom)),
  };
}
