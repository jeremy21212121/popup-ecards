// The pop-up sculpture: one alpha-tested quad per paper slice, placed by the
// sliceform kinematics every time the page angle changes.
import * as THREE from 'three';
import { hingeAngles, latticeState, sliceTransform } from './kinematics.js';

/**
 * A quad whose local origin is the slice point (s = 0, h = 0), with +x = +s
 * and +y = +h. flipS mirrors the art about s = 0.
 */
function sliceGeometry(art, flipS) {
  const left = flipS ? art.anchorX - art.width : -art.anchorX;
  const geometry = new THREE.PlaneGeometry(art.width, art.height);
  geometry.translate(left + art.width / 2, art.anchorY - art.height / 2, 0);
  if (flipS) {
    const uv = geometry.attributes.uv;
    for (let i = 0; i < uv.count; i += 1) uv.setX(i, 1 - uv.getX(i));
  }
  return geometry;
}

/**
 * Builds the sculpture described by geometry.slices. `glow` is the share of
 * each slice's own colour it shows regardless of lighting (0 = none).
 * Returns { object, setTheta(theta) }; `object` is the hinge group, whose +Y
 * axis bisects the two pages.
 */
export async function createPopup({ geometry, textures, alphaToCoverage, glow = 0 }) {
  const hinge = new THREE.Group();
  const cornerDistance = Math.SQRT2 * geometry.lattice.m;
  const materials = new Map();

  // Slices cross one another, so they are alpha-tested and never blended.
  // Thin card lets some light through: `glow` adds that share of a slice's
  // own colour whatever the lighting, so sheets turned away from the key
  // light stay the colour of their paper instead of going dull.
  function materialFor(name, texture) {
    if (!materials.has(name)) {
      materials.set(name, new THREE.MeshLambertMaterial({
        map: texture, side: THREE.DoubleSide, alphaTest: 0.5, alphaToCoverage,
        emissive: 0xffffff, emissiveMap: texture, emissiveIntensity: glow,
      }));
    }
    return materials.get(name);
  }

  async function quad({ texture: name, flipS }) {
    const art = await textures.slice(name, geometry.textures[name], geometry.lattice.m);
    const mesh = new THREE.Mesh(sliceGeometry(art, flipS), materialFor(name, art.texture));
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  const slices = await Promise.all(geometry.slices.map(async (def) => {
    const group = new THREE.Group();
    const sheet = await quad(def);
    sheet.position.x = def.sShift ?? 0;
    group.add(sheet);
    // Children are separate pieces glued onto this slice, in its (s, h) frame.
    for (const child of def.children ?? []) {
      const piece = await quad(child);
      piece.position.set(child.s, child.h, child.normalOffset ?? 0);
      group.add(piece);
    }
    hinge.add(group);
    return { def, group };
  }));

  return {
    object: hinge,
    setTheta(theta) {
      const state = latticeState(theta, cornerDistance);
      hinge.rotation.z = hingeAngles(theta).hinge;
      for (const { def, group } of slices) {
        const t = sliceTransform(state, def.family, def.offset);
        group.position.set(t.x, t.y, t.z);
        group.rotation.y = t.rotY;
      }
    },
  };
}
