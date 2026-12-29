// The card itself: two thin cover slabs joined at the fold, and the soft
// shadow where it rests on the table. The right-hand slab (the back cover)
// lies still with its inside face in the plane y = 0; the left-hand slab
// (the front cover) turns about the fold.
import * as THREE from 'three';
import { hingeAngles } from './kinematics.js';

// BoxGeometry material slots: +x, -x, +y, -y, +z, -z.
const INSIDE_SLOT = 2;
const OUTSIDE_SLOT = 3;
// The contact shadow: how far it spreads past the card's edge (in page
// lengths), how dark it is at the edge, and how finely its corners are rounded.
const CONTACT_REACH = 0.1;
const CONTACT_STRENGTH = 0.6;
const CONTACT_CORNER_STEPS = 6;
// It spreads under the front cover over the last part of that cover's descent.
const CONTACT_LANDING = Math.PI / 6;

/**
 * One cover: a slab spanning x in [x0, x0 + width], y in [-thickness, 0]
 * and z in [-height / 2, height / 2].
 * The page texture goes on the +y face and the cover texture on the -y face,
 * both mapped so the image top is the card's top edge (-z) and each reads
 * normally when looked at from its own side.
 */
function coverSlab({ x0, width, height, thickness, inside, outside, edge }) {
  const geometry = new THREE.BoxGeometry(width, thickness, height);
  geometry.translate(x0 + width / 2, -thickness / 2, 0);
  const { position, normal, uv } = geometry.attributes;
  for (let i = 0; i < position.count; i += 1) {
    const ny = normal.getY(i);
    if (ny === 0) continue;
    const across = (position.getX(i) - x0) / width;
    // Seen from outside, the slab is seen from below, so left and right swap.
    uv.setXY(i, ny > 0 ? across : 1 - across, 0.5 - position.getZ(i) / height);
  }
  const materials = [edge, edge, edge, edge, edge, edge];
  materials[INSIDE_SLOT] = inside;
  materials[OUTSIDE_SLOT] = outside;
  const mesh = new THREE.Mesh(geometry, materials);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Rounds off the spine. While the card is partly open the two slabs leave a
 * wedge-shaped gap along the outside of the fold; half a tube turning at half
 * the page angle always spans it, and hides inside the slabs otherwise.
 */
function spineCap(length, thickness, material) {
  const geometry = new THREE.CylinderGeometry(thickness, thickness, length, 10, 1, true, -Math.PI / 2, Math.PI);
  geometry.rotateX(Math.PI / 2);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  return mesh;
}

/**
 * A soft dark rim on the table around the card's footprint: the shading a
 * sheet lying flat picks up where the table cannot see the light past it.
 * The light itself throws no visible shadow from something this thin.
 * Geometry: a strip along each side and a fan round each corner, opaque at
 * the footprint and clear `reach` away. Returns { mesh, setFootprint }.
 */
function contactShadow(reach, y) {
  const perCorner = CONTACT_CORNER_STEPS + 2; // the corner itself, then the arc
  const positions = new Float32Array(4 * perCorner * 3);
  const colors = new Float32Array(4 * perCorner * 4);
  const index = [];
  for (let corner = 0; corner < 4; corner += 1) {
    const first = corner * perCorner;
    const next = ((corner + 1) % 4) * perCorner;
    colors[first * 4 + 3] = 1; // black everywhere; only the footprint corners are opaque
    for (let step = 1; step <= CONTACT_CORNER_STEPS; step += 1) index.push(first, first + step, first + step + 1);
    // The strip from the end of this corner's arc to the start of the next one's.
    index.push(first, first + perCorner - 1, next + 1, first, next + 1, next);
  }
  // And the footprint itself: the table under the card is in its shade too,
  // which shows for a moment under the cover as it lands.
  index.push(0, perCorner, 2 * perCorner, 0, 2 * perCorner, 3 * perCorner);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 4));
  geometry.setIndex(index);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: CONTACT_STRENGTH, depthWrite: false, side: THREE.DoubleSide,
  }));
  mesh.frustumCulled = false; // the footprint changes as the card folds

  return {
    mesh,
    /** Lay the rim round the rectangle x0..x1 by z0..z1. */
    setFootprint(x0, x1, z0, z1) {
      // Corners in order of the quadrant their arc sweeps: +x+z, -x+z, -x-z, +x-z.
      const corners = [[x1, z1], [x0, z1], [x0, z0], [x1, z0]];
      corners.forEach(([x, z], corner) => {
        const first = corner * perCorner;
        positions.set([x, y, z], first * 3);
        for (let step = 0; step <= CONTACT_CORNER_STEPS; step += 1) {
          const angle = (corner + step / CONTACT_CORNER_STEPS) * (Math.PI / 2);
          positions.set([x + reach * Math.cos(angle), y, z + reach * Math.sin(angle)], (first + 1 + step) * 3);
        }
      });
      geometry.attributes.position.needsUpdate = true;
    },
  };
}

/**
 * Builds the card. `names` gives the manifest names of the four flat
 * textures and `colors` the fallbacks for missing ones.
 * Returns { object, setTheta(theta) }.
 */
export async function createCard({ geometry, textures, names, colors }) {
  // A page is `width` from the fold to its outer edge and `height` along the
  // fold; a square card may give just `size`.
  const { thickness } = geometry.page;
  const width = geometry.page.width ?? geometry.page.size;
  const height = geometry.page.height ?? geometry.page.size;
  const [pageLeft, pageRight, coverFront, coverBack] = await Promise.all(
    [names.pageLeft, names.pageRight, names.coverFront, names.coverBack].map((name) => textures.flat(name)),
  );
  const face = (map, fallback) => new THREE.MeshLambertMaterial(map ? { map } : { color: fallback });
  const edge = new THREE.MeshLambertMaterial({ color: colors.cover });

  const object = new THREE.Group();
  object.add(coverSlab({
    x0: 0, width, height, thickness, edge,
    inside: face(pageRight, colors.paper),
    outside: face(coverBack, colors.cover),
  }));

  const leftPivot = new THREE.Group();
  leftPivot.add(coverSlab({
    x0: -width, width, height, thickness, edge,
    inside: face(pageLeft, colors.paper),
    outside: face(coverFront, colors.cover),
  }));
  object.add(leftPivot);

  const spine = spineCap(height, thickness, edge);
  object.add(spine);

  // Just above the table top, and so hidden under the card itself.
  const contact = contactShadow(Math.max(width, height) * CONTACT_REACH, -thickness * 0.9);
  object.add(contact.mesh);

  return {
    object,
    setTheta(theta) {
      const angles = hingeAngles(theta);
      leftPivot.rotation.z = angles.leftPage;
      spine.rotation.z = angles.hinge;
      // The back cover always rests on the table; the front cover only at the end.
      const landed = THREE.MathUtils.smoothstep(theta, Math.PI - CONTACT_LANDING, Math.PI);
      contact.setFootprint(-width * landed, width, -height / 2, height / 2);
    },
  };
}
