// RoomFit editor: open a reconstructed room and move its furniture around.
//
// The scene bundle (scenes/<name>/) holds the room (a point cloud, and a Gaussian splat when the
// splat stage has run) and one mesh per piece, each
// stored about a pivot at the centre of its base with its yaw taken out, so a piece's whole
// pose is one position and one angle:  world = Ry(yaw) * local + position.  Metres, +Y up,
// floor at height 0.
//
// Pieces that were never in the room can be added (Add piece): any piece of another scene, which
// already has its real size, or a mesh file imported with one real dimension typed in. An added
// piece is stored the same way and behaves like any other.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { SplatBackground } from './splat.js';

const $ = (id) => document.getElementById(id);
const ACCENT = 0x58a6ff, WARN = 0xf2a93b;
const RAISED = 0.15;          // a base this far above the floor means the piece sits on something
const DRAG_PIXELS = 4;
const SRGB_TO_LINEAR = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); });

// ---------------------------------------------------------------------------------------------
// Renderer, camera, controls
// ---------------------------------------------------------------------------------------------
const canvas = $('canvas');
const viewport = $('viewport');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x121418);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 500);
const hemi = new THREE.HemisphereLight(0xffffff, 0xb0b0b0, 2.6);
const sun = new THREE.DirectionalLight(0xffffff, 1.1);
sun.position.set(3, 8, 5);
scene.add(hemi, sun);

let needsRender = true;
const invalidate = () => { needsRender = true; };

// Our pointer handlers are registered before OrbitControls so they can switch it off for a drag.
canvas.addEventListener('pointerdown', onPointerDown);
canvas.addEventListener('pointermove', onPointerMove);
canvas.addEventListener('pointerup', onPointerUp);
canvas.addEventListener('pointercancel', onPointerUp);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.maxPolarAngle = Math.PI * 0.62;
controls.addEventListener('change', invalidate);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------
let bundle = null;            // scene.json
let sceneName = null;
const objects = new Map();    // id -> piece
let roomPoints = null, floorMesh = null, grid = null, cameraMarks = null;
let splat = null;             // SplatBackground, when the bundle has one
const world = new THREE.Group();          // everything that belongs to the loaded scene
scene.add(world);
let selected = null;
let tool = 'select';
let history = [], cursor = 0, savedCursor = 0, originalState = null;
let comparing = false, stateBeforeCompare = null;
let drag = null;
const tweens = [];
const measurements = [];
let pendingMeasure = null;
let copyCounter = 0;
let catalog = null;                       // pieces that can be added: other scenes' pieces and imported files
const addedRecords = new Map();           // record key -> record of a piece added from outside this scene
let placing = null;                       // { piece }: a new piece following the pointer until it is put down
let occupancy = null;                     // where the room's own points are, for the fit check
let seenFloor = null;                     // floor cells the photos saw
const openOriginal = new URLSearchParams(location.search).has('original');

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
const fmt = (m) => `${m.toFixed(2)} m`;
const fmtBoth = (m) => `${m.toFixed(2)} m  ·  ${(m / 0.0254).toFixed(1)} in`;
const titleCase = (s) => { const t = s.replace(/_/g, ' '); return t.charAt(0).toUpperCase() + t.slice(1); };
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function toast(message, ms = 2200) {
  const el = $('toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, ms);
}

// world <-> a piece's local floor coordinates
function toLocalXZ(piece, x, z) {
  const dx = x - piece.group.position.x, dz = z - piece.group.position.z;
  const c = Math.cos(piece.group.rotation.y), s = Math.sin(piece.group.rotation.y);
  return [c * dx - s * dz, s * dx + c * dz];
}
function fromLocalXZ(piece, lx, lz) {
  const c = Math.cos(piece.group.rotation.y), s = Math.sin(piece.group.rotation.y);
  return [piece.group.position.x + c * lx + s * lz, piece.group.position.z - s * lx + c * lz];
}
const active = () => [...objects.values()].filter((p) => !p.deleted);

// One mesh out of a buffer laid out as float32 positions, uint8 colours (padded to 4), uint32 indices.
function meshGeometry(buffer, offset, nv, nt) {
  const colorBytes = nv * 3 + ((4 - ((nv * 3) % 4)) % 4);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, offset, nv * 3), 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(linearColors(new Uint8Array(buffer, offset + nv * 12, nv * 3)), 3));
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, offset + nv * 12 + colorBytes, nt * 3), 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------
async function fetchBuffer(url, expected, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get('Content-Length')) || expected || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) onProgress(received / total);
  }
  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.length; }
  return out.buffer;
}

// Floor cells (0.2 m) that hold near-floor room points, closed over gaps up to about a metre.
function floorFootprint(positions, count, min, max) {
  const cell = 0.2, margin = 1.0;
  const x0 = min.x - margin, z0 = min.z - margin;
  const nx = Math.ceil((max.x - min.x + 2 * margin) / cell), nz = Math.ceil((max.z - min.z + 2 * margin) / cell);
  let grid = new Uint8Array(nx * nz);
  for (let i = 0; i < count; i++) {
    const y = positions[3 * i + 1];
    if (y > 0.25 || y < -0.25) continue;
    const ix = Math.floor((positions[3 * i] - x0) / cell), iz = Math.floor((positions[3 * i + 2] - z0) / cell);
    if (ix >= 0 && ix < nx && iz >= 0 && iz < nz) grid[iz * nx + ix] = 1;
  }
  const morph = (source, grow) => {
    const out = new Uint8Array(source.length);
    for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
      let value = grow ? 0 : 1;
      for (let dz = -1; dz <= 1 && value === (grow ? 0 : 1); dz++) for (let dx = -1; dx <= 1; dx++) {
        const jx = ix + dx, jz = iz + dz;
        const neighbour = jx >= 0 && jx < nx && jz >= 0 && jz < nz ? source[jz * nx + jx] : 0;
        if (grow ? neighbour : !neighbour) { value = grow ? 1 : 0; break; }
      }
      out[iz * nx + ix] = value;
    }
    return out;
  };
  for (let i = 0; i < 3; i++) grid = morph(grid, true);
  for (let i = 0; i < 2; i++) grid = morph(grid, false);
  const vertices = [];
  for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) {
    if (!grid[iz * nx + ix]) continue;
    const xa = x0 + ix * cell, xb = xa + cell, za = z0 + iz * cell, zb = za + cell;
    vertices.push(xa, 0, za, xa, 0, zb, xb, 0, zb, xa, 0, za, xb, 0, zb, xb, 0, za);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(vertices), 3));
  seenFloor = { x0, z0, nx, nz, cell, grid };   // also the fit check's idea of where the floor was photographed
  return geometry;
}
// Share of a piece's footprint that stands on floor the photos saw.
function floorShare(piece) {
  if (!seenFloor) return 1;
  const { x0, z0, nx, nz, cell, grid } = seenFloor;
  let on = 0, all = 0;
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
    const [x, z] = fromLocalXZ(piece, (i / 4 - 0.5) * piece.size.w, (j / 4 - 0.5) * piece.size.d);
    const ix = Math.floor((x - x0) / cell), iz = Math.floor((z - z0) / cell);
    all += 1;
    if (ix >= 0 && ix < nx && iz >= 0 && iz < nz && grid[iz * nx + ix]) on += 1;
  }
  return on / all;
}

function linearColors(bytes) {
  const out = new Float32Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) out[i] = SRGB_TO_LINEAR[bytes[i]];
  return out;
}

function setLoading(text, fraction) {
  $('loading').style.display = text ? 'flex' : 'none';
  if (text) { $('loading-text').textContent = text; $('loading-bar').style.width = `${Math.round((fraction || 0) * 100)}%`; }
}

function disposeWorld() {
  placing = null;
  select(null);
  addedRecords.clear();
  occupancy = seenFloor = null;
  clearMeasurements();
  if (splat) { splat.dispose(); splat = null; }
  world.traverse((node) => {
    if (node.geometry) node.geometry.dispose();
    if (node.material) (Array.isArray(node.material) ? node.material : [node.material]).forEach((m) => m.dispose());
  });
  world.clear();
  objects.clear();
  roomPoints = floorMesh = grid = cameraMarks = null;
  tweens.length = 0;
}

const meshMaterial = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0, side: THREE.DoubleSide });

async function loadScene(name) {
  setLoading('Loading scene', 0);
  disposeWorld();
  sceneName = name;
  const base = `scenes/${name}/`;
  bundle = await (await fetch(`${base}scene.json`, { cache: 'no-store' })).json();
  document.title = `RoomFit · ${bundle.title}`;
  window.history.replaceState(null, '', `?scene=${name}`);

  const pointBuffer = await fetchBuffer(base + bundle.points.file, bundle.points.count * 15, (f) => setLoading('Loading room point cloud', f * (bundle.splat ? 0.3 : 0.5)));
  const count = bundle.points.count;
  const pointGeometry = new THREE.BufferGeometry();
  pointGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pointBuffer, 0, count * 3), 3));
  pointGeometry.setAttribute('color', new THREE.BufferAttribute(linearColors(new Uint8Array(pointBuffer, count * 12, count * 3)), 3));
  pointGeometry.computeBoundingSphere();
  const min = new THREE.Vector3(...bundle.bounds.min), max = new THREE.Vector3(...bundle.bounds.max);
  const spacing = Math.sqrt(((max.x - min.x) * (max.z - min.z) * 3) / Math.max(count, 1));
  const pointSize = Math.min(0.06, Math.max(0.012, spacing * 1.7));
  $('point-size').value = pointSize;
  const pointMaterial = new THREE.PointsMaterial({ size: pointSize, vertexColors: true, sizeAttenuation: true });
  // Keep points near the camera from turning into large squares, and far ones from vanishing.
  const maxPixels = (7 * renderer.getPixelRatio()).toFixed(1), minPixels = (1.2 * renderer.getPixelRatio()).toFixed(1);
  pointMaterial.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace('#include <logdepthbuf_vertex>', `gl_PointSize = clamp(gl_PointSize, ${minPixels}, ${maxPixels});\n#include <logdepthbuf_vertex>`);
  };
  roomPoints = new THREE.Points(pointGeometry, pointMaterial);
  world.add(roomPoints);
  occupancy = buildOccupancy(pointGeometry.attributes.position.array, count, min, max);

  // The Gaussian-splat background replaces the dots when the bundle has one; the dots stay available.
  $('show-splat-row').hidden = $('splat-cull-row').hidden = !bundle.splat;
  if (bundle.splat) {
    const splatBuffer = await fetchBuffer(base + bundle.splat.file, bundle.splat.count * bundle.splat.bytes_per_splat, (f) => setLoading('Loading room splat', 0.3 + f * 0.2));
    splat = new SplatBackground(splatBuffer, bundle.splat.count, invalidate);
    splat.cull = $('splat-cull').checked;
    splat.target = controls.target;
    world.add(splat.mesh);
  }
  setBackground(bundle.splat ? 'splat' : 'points');

  // A floor under the cloud wherever the room was seen, so the holes left where furniture stood are not see-through.
  const floorColor = new THREE.Color().setRGB(...bundle.floor_color.map((v) => (v / 255) * 0.82), THREE.SRGBColorSpace);
  floorMesh = new THREE.Mesh(floorFootprint(pointGeometry.attributes.position.array, count, min, max), new THREE.MeshBasicMaterial({ color: floorColor }));
  floorMesh.position.y = -0.012;
  floorMesh.visible = $('show-floor').checked;
  world.add(floorMesh);
  const cells = Math.ceil(Math.max(max.x - min.x, max.z - min.z) + 4);
  grid = new THREE.GridHelper(cells, cells, 0xffffff, 0xffffff);
  grid.material.transparent = true;
  grid.material.opacity = 0.13;
  grid.material.depthWrite = false;
  grid.position.set(Math.round((min.x + max.x) / 2), 0.004, Math.round((min.z + max.z) / 2));
  grid.visible = $('show-grid').checked;
  world.add(grid);

  const meshBuffer = await fetchBuffer(base + bundle.meshes.file, bundle.meshes.bytes, (f) => setLoading('Loading furniture meshes', 0.5 + f * 0.45));
  setLoading('Building scene', 0.97);
  await new Promise((resolve) => setTimeout(resolve, 0));
  for (const record of bundle.objects) {
    record.geometry = meshGeometry(meshBuffer, record.offset, record.vertices, record.triangles);
    clearOwnCells(createPiece(record.name, record, record.label));
  }

  // Where each photo was taken.
  cameraMarks = new THREE.Group();
  const markMaterial = new THREE.LineBasicMaterial({ color: 0xe6c229 });
  const path = [];
  for (const cam of bundle.cameras) {
    const p = new THREE.Vector3(...cam.position), f = new THREE.Vector3(...cam.forward).normalize();
    path.push(p);
    cameraMarks.add(new THREE.ArrowHelper(f, p, 0.25, 0xe6c229, 0.09, 0.06));
  }
  if (path.length > 1) cameraMarks.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(path), markMaterial));
  cameraMarks.visible = $('show-cameras').checked;
  world.add(cameraMarks);

  originalState = snapshot();
  history = [originalState];
  cursor = savedCursor = 0;
  comparing = false;
  copyCounter = 0;
  try {
    // ?original in the address opens the room as captured, ignoring a saved layout (used by the scripted checks).
    const layout = openOriginal ? null : await (await fetch(`api/layout?scene=${name}`, { cache: 'no-store' })).json();
    if (layout && Array.isArray(layout.objects)) {
      setLoading('Loading added pieces', 0.98);
      const lost = await ensureAdded(layout.objects);
      if (lost) console.warn(`${lost} added piece(s) in the saved layout could not be loaded`);
      applyState(layout.objects, false);
      history.push(snapshot());
      cursor = savedCursor = 1;
      toast(`Loaded your saved layout (${layout.saved_at || 'saved earlier'})`);
    }
  } catch (error) { /* opened without the server: no saved layout */ }

  buildPhotoStrip();
  refreshAll();
  $('scene-stats').textContent = `${bundle.photo_count} photos → ${bundle.objects.length} pieces`;
  setView('3d', false);
  setLoading(null);
}

function createPiece(id, record, label) {
  const group = new THREE.Group();
  const mesh = new THREE.Mesh(record.geometry, meshMaterial);
  mesh.userData.pieceId = id;
  group.add(mesh);
  group.position.set(...record.position);
  group.rotation.y = record.yaw;
  world.add(group);
  const piece = {
    id, record, label, kind: record.kind, group, mesh,
    size: { w: record.size[0], h: record.size[1], d: record.size[2] },
    deleted: false, hidden: false, absent: false, support: null, copy: id !== record.name, added: !!record.from,
  };
  objects.set(id, piece);
  return piece;
}

// ---------------------------------------------------------------------------------------------
// Layout state, history
// ---------------------------------------------------------------------------------------------
function snapshot() {
  return [...objects.values()].filter((p) => !p.absent && !(placing && placing.piece === p)).map((p) => ({
    id: p.id, source: p.record.name, label: p.label,
    position: [p.group.position.x, p.group.position.y, p.group.position.z].map((v) => +v.toFixed(4)),
    yaw: +p.group.rotation.y.toFixed(5), deleted: p.deleted, hidden: p.hidden,
    ...(p.record.from ? { from: p.record.from } : {}),   // where an added piece's mesh comes from
  }));
}

function applyState(state, animate) {
  const seen = new Set();
  const records = new Map(bundle.objects.map((r) => [r.name, r]));
  for (const entry of state) {
    let piece = objects.get(entry.id);
    if (!piece) {
      const record = records.get(entry.source) || addedRecords.get(entry.source);
      if (!record) continue;
      piece = createPiece(entry.id, record, entry.label || `${record.label} (copy)`);
    }
    seen.add(entry.id);
    piece.absent = false;
    piece.deleted = !!entry.deleted;
    piece.hidden = !!entry.hidden;
    piece.group.visible = !piece.deleted && !piece.hidden;
    const target = new THREE.Vector3(...entry.position);
    if (animate && piece.group.visible && (piece.group.position.distanceTo(target) > 1e-4 || Math.abs(wrapAngle(piece.group.rotation.y - entry.yaw)) > 1e-4)) {
      const from = piece.group.position.clone(), fromYaw = piece.group.rotation.y, delta = wrapAngle(entry.yaw - fromYaw);
      tweens.push({ start: performance.now(), duration: 380, step: (t) => { piece.group.position.lerpVectors(from, target, t); piece.group.rotation.y = fromYaw + delta * t; } });
    } else {
      piece.group.position.copy(target);
      piece.group.rotation.y = entry.yaw;
    }
  }
  for (const piece of objects.values()) {
    if (!seen.has(piece.id)) { piece.absent = true; piece.deleted = true; piece.group.visible = false; }   // a copy made after this state
  }
  if (selected && selected.deleted) select(null);
  invalidate();
}

function commit(message) {
  history.length = cursor + 1;
  history.push(snapshot());
  cursor = history.length - 1;
  refreshAll();
  if (message) toast(message);
}

function undo() {
  cancelPlacing();
  if (comparing || cursor === 0) return;
  cursor -= 1;
  applyState(history[cursor], true);
  setTimeout(refreshAll, 400);
  refreshAll();
}
function redo() {
  cancelPlacing();
  if (comparing || cursor >= history.length - 1) return;
  cursor += 1;
  applyState(history[cursor], true);
  setTimeout(refreshAll, 400);
  refreshAll();
}

function toggleCompare() {
  if (!bundle) return;
  cancelPlacing();
  comparing = !comparing;
  if (comparing) {
    stateBeforeCompare = snapshot();
    select(null);
    applyState(originalState, true);
  } else {
    applyState(stateBeforeCompare, true);
  }
  $('compare').textContent = comparing ? 'Show my layout' : 'Show original';
  $('compare').classList.toggle('active', comparing);
  $('banner').hidden = !comparing;
  $('banner').textContent = 'Original capture — editing is paused';
  setTimeout(refreshAll, 400);
  refreshAll();
}

// ---------------------------------------------------------------------------------------------
// What rests on what
// ---------------------------------------------------------------------------------------------
function computeSupports() {
  const pieces = active();
  for (const a of pieces) {
    a.support = null;
    if (a.group.position.y < RAISED) continue;
    let bestGap = Infinity;
    for (const b of pieces) {
      if (b === a || b.size.w * b.size.d < a.size.w * a.size.d) continue;
      const gap = a.group.position.y - (b.group.position.y + b.size.h);
      if (gap < -0.3 || gap > 0.15) continue;
      const [lx, lz] = toLocalXZ(b, a.group.position.x, a.group.position.z);
      if (Math.abs(lx) > b.size.w / 2 + 0.05 || Math.abs(lz) > b.size.d / 2 + 0.05) continue;
      if (Math.abs(gap) < bestGap) { bestGap = Math.abs(gap); a.support = b; }
    }
  }
}
function carriedBy(piece) {
  const out = [];
  const queue = [piece];
  while (queue.length) {
    const parent = queue.shift();
    for (const p of active()) if (p.support === parent && !out.includes(p) && p !== piece) { out.push(p); queue.push(p); }
  }
  return out;
}

// Footprint overlap between two pieces (oriented rectangles on the floor, plus height ranges).
function footprint(piece) {
  const hw = piece.size.w / 2, hd = piece.size.d / 2;
  return [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]].map(([x, z]) => fromLocalXZ(piece, x, z));
}
function overlaps(a, b) {
  const a0 = a.group.position.y, b0 = b.group.position.y;
  if (a0 + a.size.h < b0 + 0.02 || b0 + b.size.h < a0 + 0.02) return false;
  const pa = footprint(a), pb = footprint(b);
  for (const poly of [pa, pb]) {
    for (let i = 0; i < 2; i++) {
      const ax = poly[i + 1][0] - poly[i][0], az = poly[i + 1][1] - poly[i][1];
      const project = (pts) => { const v = pts.map(([x, z]) => x * ax + z * az); return [Math.min(...v), Math.max(...v)]; };
      const [amin, amax] = project(pa), [bmin, bmax] = project(pb);
      if (amax < bmin + 0.01 * Math.hypot(ax, az) || bmax < amin + 0.01 * Math.hypot(ax, az)) return false;
    }
  }
  return true;
}
function overlapsOf(piece) {
  const mine = new Set(carriedBy(piece));
  return active().filter((p) => p !== piece && !p.hidden && !mine.has(p) && p !== piece.support && overlaps(piece, p));
}

// Does it fit: the room itself ----------------------------------------------------------------
// The room's points (walls, doors, curtains, anything that is not a piece) binned into 5 cm floor
// cells and 25 cm height bands from 15 cm up. A cell and band with a few points in it is solid.
const CELL = 0.05, BAND = 0.25, BAND_BASE = 0.15, BANDS = 8, SOLID = 3, REACH = 0.6;
const VOXEL_Y = 0.125, INSET = 0.04;
function buildOccupancy(positions, count, min, max) {
  const x0 = min.x - 1, z0 = min.z - 1;
  const nx = Math.ceil((max.x - min.x + 2) / CELL), nz = Math.ceil((max.z - min.z + 2) / CELL);
  const counts = new Uint8Array(nx * nz * BANDS);
  for (let i = 0; i < count; i++) {
    const band = Math.floor((positions[3 * i + 1] - BAND_BASE) / BAND);
    if (band < 0 || band >= BANDS) continue;
    const ix = Math.floor((positions[3 * i] - x0) / CELL), iz = Math.floor((positions[3 * i + 2] - z0) / CELL);
    if (ix < 0 || ix >= nx || iz < 0 || iz >= nz) continue;
    const at = (iz * nx + ix) * BANDS + band;
    if (counts[at] < 255) counts[at] += 1;
  }
  return { x0, z0, nx, nz, counts, raw: counts.slice() };   // raw: before the pieces' own leftovers are cleared
}
// The cells a piece's own surface fills, in its local frame: every triangle sampled a few centimetres apart.
// inset pulls each cell that far toward the piece's vertical axis, so touching a wall is not being inside it.
function pieceVoxels(record, inset = INSET) {
  const cached = inset === INSET ? 'voxels' : 'voxelsOuter';
  if (record[cached]) return record[cached];
  const position = record.geometry.attributes.position.array, index = record.geometry.index.array;
  const seen = new Set(), out = [];
  const add = (x, y, z) => {
    const r = Math.hypot(x, z), k = r > 1e-6 ? Math.max(0, 1 - inset / r) : 1;
    const ix = Math.round((x * k) / CELL), iy = Math.floor(y / VOXEL_Y), iz = Math.round((z * k) / CELL);
    const key = ((ix + 1024) * 2048 + (iz + 1024)) * 64 + iy;
    if (iy < 0 || iy >= 64 || seen.has(key)) return;
    seen.add(key);
    out.push(ix * CELL, (iy + 0.5) * VOXEL_Y, iz * CELL);
  };
  for (let t = 0; t < index.length; t += 3) {
    const a = 3 * index[t], b = 3 * index[t + 1], c = 3 * index[t + 2];
    const ax = position[a], ay = position[a + 1], az = position[a + 2];
    const ux = position[b] - ax, uy = position[b + 1] - ay, uz = position[b + 2] - az;
    const vx = position[c] - ax, vy = position[c + 1] - ay, vz = position[c + 2] - az;
    const n = Math.min(40, Math.max(1, Math.ceil(Math.max(Math.hypot(ux, uy, uz), Math.hypot(vx, vy, vz), Math.hypot(ux - vx, uy - vy, uz - vz)) / 0.04)));
    for (let i = 0; i <= n; i++) for (let j = 0; i + j <= n; j++) add(ax + (ux * i + vx * j) / n, ay + (uy * i + vy * j) / n, az + (uz * i + vz * j) / n);
  }
  record[cached] = new Float32Array(out);
  return record[cached];
}
// A piece that was captured in this room left some of its own points in the room cloud, and whatever
// touches it (a curtain, the wall behind it) reaches into its box. Clear the cells its surface fills
// where it was captured, so those points are not mistaken for the room when it, or anything else, is moved.
function clearOwnCells(piece) {
  const { x0, z0, nx, nz, counts } = occupancy;
  const voxels = pieceVoxels(piece.record, 0);
  const [px, py, pz] = piece.record.position, c = Math.cos(piece.record.yaw), s = Math.sin(piece.record.yaw);
  for (let i = 0; i < voxels.length; i += 3) {
    const ix = Math.floor((px + c * voxels[i] + s * voxels[i + 2] - x0) / CELL), iz = Math.floor((pz - s * voxels[i] + c * voxels[i + 2] - z0) / CELL);
    const y = py + voxels[i + 1];
    const bandA = Math.floor((y - 0.07 - BAND_BASE) / BAND), bandB = Math.floor((y + 0.07 - BAND_BASE) / BAND);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) {
      const jx = ix + dx, jz = iz + dz;
      if (jx < 0 || jx >= nx || jz < 0 || jz >= nz) continue;
      for (let band = Math.max(0, bandA); band <= Math.min(BANDS - 1, bandB); band++) counts[(jz * nx + jx) * BANDS + band] = 0;
    }
  }
}
// For one piece where it stands now: how many of its surface cells are in solid room cells, and the gap
// from its box to the nearest solid cell outside the box. method 'box' is the first version, kept for
// comparison: every solid cell inside the bounding box counts, own leftovers included.
function roomCheck(piece, method = 'surface') {
  if (!occupancy) return { hits: 0, gap: Infinity };
  const { x0, z0, nx, nz } = occupancy;
  const counts = method === 'box' ? occupancy.raw : occupancy.counts;
  const hw = piece.size.w / 2, hd = piece.size.d / 2, base = piece.group.position.y;
  const px = piece.group.position.x, pz = piece.group.position.z;
  const firstBand = Math.max(0, Math.floor((base + 0.1 - BAND_BASE) / BAND)), lastBand = Math.min(BANDS - 1, Math.floor((base + piece.size.h - 0.05 - BAND_BASE) / BAND));
  let hits = 0, gap = Infinity;
  if (method !== 'box') {
    const voxels = pieceVoxels(piece.record), c = Math.cos(piece.group.rotation.y), s = Math.sin(piece.group.rotation.y);
    for (let i = 0; i < voxels.length; i += 3) {
      const band = Math.floor((base + voxels[i + 1] - BAND_BASE) / BAND);
      if (band < 0 || band >= BANDS) continue;
      const ix = Math.floor((px + c * voxels[i] + s * voxels[i + 2] - x0) / CELL), iz = Math.floor((pz - s * voxels[i] + c * voxels[i + 2] - z0) / CELL);
      if (ix < 0 || ix >= nx || iz < 0 || iz >= nz) continue;
      if (counts[(iz * nx + ix) * BANDS + band] >= SOLID) hits += 1;
    }
  }
  if (lastBand < firstBand) return { hits, gap };
  const radius = Math.hypot(hw, hd) + REACH;
  const ixa = Math.max(0, Math.floor((px - radius - x0) / CELL)), ixb = Math.min(nx - 1, Math.floor((px + radius - x0) / CELL));
  const iza = Math.max(0, Math.floor((pz - radius - z0) / CELL)), izb = Math.min(nz - 1, Math.floor((pz + radius - z0) / CELL));
  for (let iz = iza; iz <= izb; iz++) for (let ix = ixa; ix <= ixb; ix++) {
    let solid = false;
    const at = (iz * nx + ix) * BANDS;
    for (let band = firstBand; band <= lastBand; band++) if (counts[at + band] >= SOLID) { solid = true; break; }
    if (!solid) continue;
    const [lx, lz] = toLocalXZ(piece, x0 + (ix + 0.5) * CELL, z0 + (iz + 0.5) * CELL);
    const dx = Math.abs(lx) - hw, dz = Math.abs(lz) - hd;
    if (dx < -0.04 && dz < -0.04) { if (method === 'box') hits += 1; }
    else if (dx >= 0 || dz >= 0) gap = Math.min(gap, Math.hypot(Math.max(dx, 0), Math.max(dz, 0)));
  }
  return { hits, gap };
}
// Gap between two pieces' footprints (0 when they overlap); Infinity when one is wholly above the other.
function pieceGap(a, b) {
  const a0 = a.group.position.y, b0 = b.group.position.y;
  if (a0 + a.size.h < b0 + 0.02 || b0 + b.size.h < a0 + 0.02) return Infinity;
  if (overlaps(a, b)) return 0;
  const pa = footprint(a), pb = footprint(b);
  let best = Infinity;
  const toSegment = ([px, pz], [ax, az], [bx, bz]) => {
    const ex = bx - ax, ez = bz - az;
    const t = Math.max(0, Math.min(1, ((px - ax) * ex + (pz - az) * ez) / (ex * ex + ez * ez || 1)));
    return Math.hypot(px - ax - t * ex, pz - az - t * ez);
  };
  for (const [points, polygon] of [[pa, pb], [pb, pa]]) for (const point of points) for (let i = 0; i < 4; i++) best = Math.min(best, toSegment(point, polygon[i], polygon[(i + 1) % 4]));
  return best;
}
function nearestPiece(piece) {
  const mine = new Set(carriedBy(piece));
  let best = null, gap = Infinity;
  for (const other of active()) {
    if (other === piece || other.hidden || mine.has(other) || other === piece.support) continue;
    if (Math.hypot(other.group.position.x - piece.group.position.x, other.group.position.z - piece.group.position.z) > 6) continue;
    const g = pieceGap(piece, other);
    if (g < gap) { gap = g; best = other; }
  }
  return { piece: best, gap };
}
// Surface cells of a piece that may sit in solid room cells before it counts as running into the room (a few stray points do not).
const ROOM_HITS = 6;

// ---------------------------------------------------------------------------------------------
// Adding pieces that were never in this room
// ---------------------------------------------------------------------------------------------
const recordKey = (from) => (from.library ? `@library/${from.library}` : `@${from.scene}/${from.name}`);
async function getCatalog(refresh = false) {
  if (!catalog || refresh) catalog = await (await fetch('api/catalog', { cache: 'no-store' })).json();
  return catalog;
}
function catalogEntry(from) {
  if (!catalog) return null;
  if (from.library) return catalog.library.find((item) => item.id === from.library) || null;
  const source = catalog.scenes.find((item) => item.name === from.scene);
  return (source && source.pieces.find((item) => item.name === from.name)) || null;
}
async function loadAddedRecord(from) {
  const key = recordKey(from);
  if (addedRecords.has(key)) return addedRecords.get(key);
  await getCatalog();
  const entry = catalogEntry(from) || (await getCatalog(true), catalogEntry(from));
  if (!entry) throw new Error(`${key} is no longer available`);
  const query = from.library ? `library=${encodeURIComponent(from.library)}` : `scene=${encodeURIComponent(from.scene)}&name=${encodeURIComponent(from.name)}`;
  const response = await fetch(`api/piece?${query}`);
  if (!response.ok) throw new Error(`${key}: ${response.status}`);
  const buffer = await response.arrayBuffer();
  const origin = from.library ? `imported from ${entry.source_file || 'a file'}` : `from ${catalog.scenes.find((item) => item.name === from.scene).title}`;
  const record = {
    name: key, label: entry.label, kind: entry.kind, size: entry.size, position: [0, 0, 0], yaw: 0,
    vertices: entry.vertices, triangles: entry.triangles, from, origin, scaledBy: entry.scaled_by || null,
    geometry: meshGeometry(buffer, 0, entry.vertices, entry.triangles),
  };
  addedRecords.set(key, record);
  return record;
}
// A saved layout may hold added pieces: fetch their meshes before the layout is applied. Returns how many were lost.
async function ensureAdded(entries) {
  let lost = 0;
  for (const entry of entries) {
    if (!entry.from || entry.deleted || addedRecords.has(entry.source)) continue;
    try { await loadAddedRecord(entry.from); } catch (error) { lost += 1; }
  }
  return lost;
}

// A new piece follows the pointer over the floor until a click puts it down.
function startPlacing(record) {
  if (comparing) toggleCompare();
  cancelPlacing();
  tool = 'select';
  let n = 1, id = `${record.name}__add${n}`;
  while (objects.has(id)) { n += 1; id = `${record.name}__add${n}`; }
  const already = [...objects.values()].filter((p) => p.record === record && !p.absent).length;
  const piece = createPiece(id, record, already ? `${record.label} (${already + 1})` : record.label);
  const start = planePointFromScreenCentre() || controls.target;
  piece.group.position.set(start.x, 0, start.z);
  placing = { piece };
  $('add-panel').hidden = true;
  select(piece);
  refreshAll();
}
function finishPlacing() {
  const piece = placing.piece;
  placing = null;
  settle(piece, [], false);
  commit(`Added ${piece.label}`);
}
function cancelPlacing() {
  if (!placing) return;
  const piece = placing.piece;
  placing = null;
  select(null);
  world.remove(piece.group);
  objects.delete(piece.id);
  refreshAll();
}

function refreshAddPanel() {
  if (!catalog) return;
  const picker = $('add-source');
  const wanted = picker.value;
  picker.textContent = '';
  const options = [['@library', `Imported files (${catalog.library.length})`], ...catalog.scenes.map((item) => [item.name, `${item.title}${item.name === sceneName ? ' (this room)' : ''} (${item.pieces.length})`])];
  for (const [value, text] of options) { const option = document.createElement('option'); option.value = value; option.textContent = text; picker.appendChild(option); }
  const firstOther = catalog.scenes.find((item) => item.name !== sceneName);
  picker.value = options.some(([value]) => value === wanted) ? wanted : (catalog.library.length ? '@library' : (firstOther ? firstOther.name : '@library'));
  refreshAddList();
}
function refreshAddList() {
  const list = $('add-list');
  list.textContent = '';
  if (!catalog) return;
  const source = $('add-source').value, query = $('add-search').value.trim().toLowerCase();
  const entries = source === '@library'
    ? catalog.library.map((item) => ({ from: { library: item.id }, item }))
    : ((catalog.scenes.find((s) => s.name === source) || { pieces: [] }).pieces.map((item) => ({ from: { scene: source, name: item.name }, item })));
  const shown = entries.filter(({ item }) => !query || item.label.toLowerCase().includes(query) || (item.kind || '').toLowerCase().includes(query));
  if (!shown.length) {
    const empty = document.createElement('div');
    empty.className = 'muted';
    empty.textContent = source === '@library' && !query ? 'No imported files yet. Import one below.' : 'Nothing matches.';
    list.appendChild(empty);
  }
  for (const { from, item } of shown) {
    const row = document.createElement('div');
    row.className = 'row';
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = item.label;
    name.title = `${titleCase(item.kind || 'piece')}: click, then click the floor where it should stand`;
    const dim = document.createElement('span');
    dim.className = 'dim';
    dim.textContent = `${item.size[0].toFixed(2)} × ${item.size[2].toFixed(2)} × ${item.size[1].toFixed(2)}`;
    dim.title = 'Width × depth × height, metres';
    row.append(name, dim);
    row.onclick = async () => {
      try { startPlacing(await loadAddedRecord(from)); } catch (error) { toast(`Could not load ${item.label}: ${error.message}`, 4000); }
    };
    list.appendChild(row);
  }
}
async function openAddPanel() {
  if (!bundle) return;
  const panel = $('add-panel');
  if (!panel.hidden) { panel.hidden = true; return; }
  $('display-panel').hidden = true;
  try { await getCatalog(true); } catch (error) { toast('Adding pieces needs the editor server: start it with serve_editor.py', 4000); return; }
  refreshAddPanel();
  panel.hidden = false;
}
const TO_METRES = { m: 1, cm: 0.01, in: 0.0254 };
async function importFile() {
  const file = $('add-file').files[0];
  if (!file) { toast('Choose a mesh file first'); return; }
  const dimension = $('add-dimension').value;
  const value = parseFloat($('add-value').value) * TO_METRES[$('add-unit').value];
  if (dimension && !(value > 0)) { toast('Type the real size, or choose “already in metres”'); return; }
  const query = new URLSearchParams({ filename: file.name, label: $('add-label').value.trim(), kind: $('add-kind').value.trim(), up: $('add-up').value });
  if (dimension) { query.set('dimension', dimension); query.set('value', String(value)); }
  $('add-import').disabled = true;
  toast(`Importing ${file.name}…`, 120000);
  try {
    const response = await fetch(`api/import?${query}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file });
    const record = await response.json();
    if (!response.ok) throw new Error(record.error || String(response.status));
    await getCatalog(true);
    $('add-source').value = '@library';
    refreshAddPanel();
    $('add-file').value = '';
    toast(`Imported ${record.label}: ${record.size[0].toFixed(2)} × ${record.size[2].toFixed(2)} × ${record.size[1].toFixed(2)} m. Click the floor to place it.`, 5000);
    startPlacing(await loadAddedRecord({ library: record.id }));
  } catch (error) {
    toast(`Import failed: ${error.message}`, 6000);
  } finally {
    $('add-import').disabled = false;
  }
}

// ---------------------------------------------------------------------------------------------
// Selection, gizmo
// ---------------------------------------------------------------------------------------------
const selectionBox = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: ACCENT, depthTest: false, transparent: true, opacity: 0.95 }));
selectionBox.renderOrder = 10;
const gizmo = new THREE.Group();
const ring = new THREE.LineLoop(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: ACCENT, depthTest: false, transparent: true, opacity: 0.8 }));
const knob = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({ color: ACCENT, depthTest: false }));
const knobStem = new THREE.Line(new THREE.BufferGeometry(), ring.material);
ring.renderOrder = knobStem.renderOrder = 10;
knob.renderOrder = 11;
gizmo.add(ring, knobStem, knob);
gizmo.visible = false;
scene.add(gizmo);

function select(piece) {
  if (selected === piece) return;
  if (selected) selected.group.remove(selectionBox);
  selected = piece && !piece.deleted ? piece : null;
  if (selected) {
    const { w, h, d } = selected.size;
    const box = new THREE.BoxGeometry(w, h, d);
    box.translate(0, h / 2, 0);
    selectionBox.geometry.dispose();
    selectionBox.geometry = new THREE.EdgesGeometry(box);
    box.dispose();
    selected.group.add(selectionBox);
    const radius = Math.hypot(w, d) / 2 + 0.12;
    const circle = [];
    for (let i = 0; i < 64; i++) circle.push(new THREE.Vector3(Math.cos((i / 64) * 2 * Math.PI) * radius, 0, Math.sin((i / 64) * 2 * Math.PI) * radius));
    ring.geometry.dispose();
    ring.geometry = new THREE.BufferGeometry().setFromPoints(circle);
    knobStem.geometry.dispose();
    knobStem.geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, d / 2), new THREE.Vector3(0, 0, radius)]);
    knob.position.set(0, 0, radius);
  }
  refreshAll();
}

function updateGizmo() {
  gizmo.visible = !!selected && !comparing && tool === 'select' && selected.group.visible;
  if (!gizmo.visible) return;
  gizmo.position.copy(selected.group.position);
  gizmo.position.y += 0.02;
  gizmo.rotation.y = selected.group.rotation.y;
  const distance = camera.position.distanceTo(gizmo.position);
  knob.scale.setScalar(Math.max(0.035, distance * 0.012));
}

// ---------------------------------------------------------------------------------------------
// UI: list, inspector, buttons
// ---------------------------------------------------------------------------------------------
const collapsed = new Set();
function movedFromOriginal(piece) {
  if (piece.copy) return true;
  const [x, y, z] = piece.record.position;
  return Math.hypot(piece.group.position.x - x, piece.group.position.y - y, piece.group.position.z - z) > 0.005 || Math.abs(wrapAngle(piece.group.rotation.y - piece.record.yaw)) > 0.005;
}

function refreshList() {
  const query = $('search').value.trim().toLowerCase();
  const list = $('object-list');
  list.textContent = '';
  const kinds = new Map();
  for (const piece of objects.values()) {
    if (piece.absent) continue;
    if (query && !piece.label.toLowerCase().includes(query) && !piece.kind.toLowerCase().includes(query)) continue;
    const key = piece.deleted ? '~removed' : piece.kind;
    if (!kinds.has(key)) kinds.set(key, []);
    kinds.get(key).push(piece);
  }
  const order = [...kinds.keys()].sort((a, b) => (a === '~removed') - (b === '~removed') || kinds.get(b).length - kinds.get(a).length || a.localeCompare(b));
  for (const key of order) {
    const pieces = kinds.get(key);
    const head = document.createElement('div');
    head.className = 'kind';
    head.innerHTML = `<span></span><span>${pieces.length}</span>`;
    head.firstChild.textContent = `${collapsed.has(key) ? '▸' : '▾'} ${key === '~removed' ? 'Removed' : titleCase(key)}`;
    head.onclick = () => { collapsed.has(key) ? collapsed.delete(key) : collapsed.add(key); refreshList(); };
    list.appendChild(head);
    if (collapsed.has(key)) continue;
    for (const piece of pieces) {
      const row = document.createElement('div');
      row.className = `row${piece === selected ? ' selected' : ''}${piece.hidden ? ' hidden' : ''}`;
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = piece.label;
      row.appendChild(name);
      if (piece.deleted) {
        const restore = document.createElement('button');
        restore.textContent = 'Restore';
        restore.onclick = (event) => { event.stopPropagation(); if (comparing) return; piece.deleted = false; piece.group.visible = !piece.hidden; commit(`Restored ${piece.label}`); select(piece); };
        row.appendChild(restore);
      } else {
        if (movedFromOriginal(piece)) { const dot = document.createElement('span'); dot.className = 'moved'; dot.title = 'Changed from the capture'; row.appendChild(dot); }
        const dim = document.createElement('span');
        dim.className = 'dim';
        dim.textContent = piece.hidden ? 'hidden' : `${piece.size.h.toFixed(2)} m`;
        dim.title = 'Height';
        row.appendChild(dim);
        row.onclick = () => { if (comparing) return; select(piece); focusOn(piece); };
      }
      list.appendChild(row);
      if (piece === selected) requestAnimationFrame(() => row.scrollIntoView({ block: 'nearest' }));
    }
  }
}

function refreshInspector() {
  $('inspector-empty').hidden = !!selected;
  $('inspector-body').hidden = !selected;
  if (!selected) return;
  const p = selected;
  $('i-name').textContent = p.label;
  $('i-kind').textContent = `${titleCase(p.kind)}${p.added ? ` · added, ${p.record.origin}` : (p.copy ? ' · copy' : '')}`;
  $('i-w').textContent = fmtBoth(p.size.w);
  $('i-d').textContent = fmtBoth(p.size.d);
  $('i-h').textContent = fmtBoth(p.size.h);
  const tape = p.record.tape && p.record.tape.height_m;
  $('i-tape').hidden = !tape;
  if (tape) { const error = ((p.size.h - tape) / tape) * 100; $('i-tape').textContent = `Tape measure: ${tape.toFixed(3)} m tall. RoomFit's mesh is ${p.size.h.toFixed(3)} m, ${Math.abs(error).toFixed(1)}% ${error < 0 ? 'short' : 'tall'}.`; }
  if (document.activeElement !== $('i-x')) $('i-x').value = p.group.position.x.toFixed(2);
  if (document.activeElement !== $('i-z')) $('i-z').value = p.group.position.z.toFixed(2);
  if (document.activeElement !== $('i-y')) $('i-y').value = p.group.position.y.toFixed(2);
  const degrees = Math.round(THREE.MathUtils.radToDeg(wrapAngle(p.group.rotation.y)));
  if (document.activeElement !== $('i-yaw')) $('i-yaw').value = degrees;
  $('i-yaw-range').value = degrees;
  const carried = carriedBy(p);
  const notes = [];
  if (p.support) notes.push(`Rests on ${p.support.label}.`);
  if (carried.length) notes.push(`Carries ${carried.map((c) => c.label).join(', ')}; they move with it.`);
  $('i-support').hidden = !notes.length;
  $('i-support').textContent = notes.join(' ');
  const hits = overlapsOf(p);
  $('i-overlap').hidden = !hits.length;
  $('i-overlap').textContent = hits.length ? `Bounding box overlaps ${hits.slice(0, 4).map((h) => h.label).join(', ')}${hits.length > 4 ? ` and ${hits.length - 4} more` : ''}.` : '';
  // Does it fit here: the room's own walls and fixtures, then the nearest other piece.
  const room = roomCheck(p), near = nearestPiece(p), onFloor = floorShare(p);
  const inRoom = room.hits >= ROOM_HITS, unseen = onFloor < 0.6 && p.group.position.y < RAISED;
  const blocked = inRoom || unseen;
  $('i-room').hidden = !blocked;
  $('i-room').textContent = inRoom ? 'Does not fit here: it runs into a wall or a fixed part of the room.' : unseen ? 'Outside the floor the photos saw: RoomFit cannot tell what is at this spot.' : '';
  const clear = [];
  if (!blocked) clear.push(room.gap === Infinity ? `more than ${REACH.toFixed(1)} m from the room's walls` : `${room.gap.toFixed(2)} m from the nearest wall or fixture`);
  if (near.piece && near.gap > 0 && near.gap < 3) clear.push(`${near.gap.toFixed(2)} m from ${near.piece.label}`);
  $('i-fit').hidden = !clear.length || (blocked && !clear.length);
  $('i-fit').textContent = clear.length ? `${hits.length || blocked ? 'Clearance' : 'Fits'}: ${clear.join(', ')}.` : '';
  p.fit = { roomHits: room.hits, roomGap: room.gap, blocked, inRoom, unseen, floorShare: onFloor, overlaps: hits.map((h) => h.id), nearest: near.piece ? near.piece.id : null, nearestGap: near.gap };
  selectionBox.material.color.setHex(hits.length || blocked ? WARN : ACCENT);
  $('i-hide').textContent = p.hidden ? 'Show' : 'Hide';
}

function refreshAll() {
  if (!bundle) return;
  computeSupports();
  refreshList();
  refreshInspector();
  $('undo').disabled = comparing || cursor === 0;
  $('redo').disabled = comparing || cursor >= history.length - 1;
  $('save').classList.toggle('dirty', cursor !== savedCursor);
  $('tool-select').classList.toggle('active', tool === 'select');
  $('tool-measure').classList.toggle('active', tool === 'measure');
  $('hint').textContent = comparing ? '' : placing ? 'Move the pointer to where it should stand · Q / E turn it · click to put it down · Esc cancels' : tool === 'measure'
    ? (pendingMeasure ? 'Click the second point' : 'Click two points to measure between them · Esc to finish')
    : (selected ? 'Drag to move · drag the round handle or Shift+drag to turn' : '');
  canvas.style.cursor = tool === 'measure' || placing ? 'crosshair' : 'default';
  invalidate();
}

// Edits on the selected piece -------------------------------------------------------------------
function editable() { return selected && !comparing && !placing; }

function movePieceTo(piece, x, z, yaw, carried) {
  piece.group.position.x = x;
  piece.group.position.z = z;
  piece.group.rotation.y = yaw;
  for (const c of carried) {
    const [cx, cz] = fromLocalXZ(piece, c.rel[0], c.rel[1]);
    c.piece.group.position.x = cx;
    c.piece.group.position.z = cz;
    c.piece.group.rotation.y = yaw + c.relYaw;
  }
  invalidate();
}
function carrySnapshot(piece) {
  return carriedBy(piece).map((c) => ({ piece: c, rel: toLocalXZ(piece, c.group.position.x, c.group.position.z), relYaw: c.group.rotation.y - piece.group.rotation.y }));
}

// After a move: let the piece come to rest on whatever is under it (or the floor).
function settle(piece, carried, hadSupport) {
  if (!$('snap-surface').checked) return;
  const wasRaised = piece.group.position.y >= RAISED;
  if (wasRaised && !hadSupport) return;    // wall-mounted or free-floating pieces keep their height
  const skip = new Set([piece, ...carried.map((c) => c.piece)]);
  const targets = active().filter((p) => !skip.has(p) && !p.hidden).map((p) => p.mesh);
  const origin = new THREE.Vector3(piece.group.position.x, piece.group.position.y + 0.5, piece.group.position.z);
  raycaster.set(origin, new THREE.Vector3(0, -1, 0));
  raycaster.far = origin.y + 0.5;
  const hit = raycaster.intersectObjects(targets, false)[0];
  raycaster.far = Infinity;
  const floorHeight = piece.record.position[1] < RAISED ? piece.record.position[1] : 0;
  const newY = hit && hit.point.y > 0.1 ? hit.point.y : floorHeight;
  const dy = newY - piece.group.position.y;
  if (Math.abs(dy) < 0.005) return;
  piece.group.position.y = newY;
  for (const c of carried) c.piece.group.position.y += dy;
}

function rotateSelected(deltaRadians) {
  if (placing) {   // still being placed: turn it, nothing to record yet
    const piece = placing.piece;
    movePieceTo(piece, piece.group.position.x, piece.group.position.z, wrapAngle(piece.group.rotation.y + deltaRadians), []);
    refreshInspector();
    return;
  }
  if (!editable()) return;
  const carried = carrySnapshot(selected);
  movePieceTo(selected, selected.group.position.x, selected.group.position.z, wrapAngle(selected.group.rotation.y + deltaRadians), carried);
  commit();
}
function nudgeSelected(dx, dz) {
  if (!editable()) return;
  // Arrow keys follow the screen: up is away from the camera.
  const forward = new THREE.Vector3().subVectors(controls.target, camera.position).setY(0);
  if (forward.lengthSq() < 1e-6) forward.set(0, 0, -1);
  forward.normalize();
  const right = new THREE.Vector3(-forward.z, 0, forward.x);
  const carried = carrySnapshot(selected), hadSupport = !!selected.support;
  const x = selected.group.position.x + right.x * dx + forward.x * dz, z = selected.group.position.z + right.z * dx + forward.z * dz;
  movePieceTo(selected, x, z, selected.group.rotation.y, carried);
  settle(selected, carried, hadSupport);
  commit();
}
function removeSelected() {
  if (!editable()) return;
  const piece = selected, carried = carriedBy(piece);
  for (const p of [piece, ...carried]) { p.deleted = true; p.group.visible = false; }
  select(null);
  commit(carried.length ? `Removed ${piece.label} and ${carried.length} piece${carried.length > 1 ? 's' : ''} on it` : `Removed ${piece.label}`);
}
function duplicateSelected() {
  if (!editable()) return;
  const source = selected;
  copyCounter += 1;
  let id = `${source.record.name}__copy${copyCounter}`;
  while (objects.has(id)) { copyCounter += 1; id = `${source.record.name}__copy${copyCounter}`; }
  const piece = createPiece(id, source.record, `${source.record.label} (copy ${copyCounter})`);
  const forward = new THREE.Vector3().subVectors(controls.target, camera.position).setY(0).normalize();
  const offset = Math.max(source.size.w, source.size.d) + 0.15;
  piece.group.position.set(source.group.position.x - forward.z * offset, source.group.position.y, source.group.position.z + forward.x * offset);
  piece.group.rotation.y = source.group.rotation.y;
  select(piece);
  commit(`Duplicated ${source.label}`);
}
function toggleHideSelected() {
  if (!editable()) return;
  const piece = selected;
  piece.hidden = !piece.hidden;
  piece.group.visible = !piece.hidden;
  commit();
}
function resetSelected() {
  if (!editable() || selected.copy) return;
  const piece = selected, carried = carrySnapshot(piece);
  const dy = piece.record.position[1] - piece.group.position.y;
  piece.group.position.y = piece.record.position[1];
  for (const c of carried) c.piece.group.position.y += dy;
  movePieceTo(piece, piece.record.position[0], piece.record.position[2], piece.record.yaw, carried);
  commit(`Put ${piece.label} back`);
}

function bindInspector() {
  // Only the field that was typed in changes: the others keep their exact values, not the rounded ones on screen.
  const apply = (field) => {
    if (!editable()) return;
    const value = parseFloat($(field).value);
    if (!Number.isFinite(value)) return;
    const carried = carrySnapshot(selected), position = selected.group.position;
    let x = position.x, z = position.z, yaw = selected.group.rotation.y;
    if (field === 'i-x') x = value;
    if (field === 'i-z') z = value;
    if (field === 'i-yaw') yaw = THREE.MathUtils.degToRad(value);
    if (field === 'i-y') {
      const dy = value - position.y;
      position.y = value;
      for (const c of carried) c.piece.group.position.y += dy;
    }
    movePieceTo(selected, x, z, yaw, carried);
    commit();
  };
  for (const id of ['i-x', 'i-z', 'i-y', 'i-yaw']) $(id).addEventListener('change', () => apply(id));
  let sliding = null;
  $('i-yaw-range').addEventListener('input', () => {
    if (!editable()) return;
    sliding = sliding || carrySnapshot(selected);
    movePieceTo(selected, selected.group.position.x, selected.group.position.z, THREE.MathUtils.degToRad(parseFloat($('i-yaw-range').value)), sliding);
    $('i-yaw').value = $('i-yaw-range').value;
  });
  $('i-yaw-range').addEventListener('change', () => { if (sliding) { sliding = null; commit(); } });
  $('i-rot-l').onclick = () => rotateSelected(Math.PI / 2);
  $('i-rot-r').onclick = () => rotateSelected(-Math.PI / 2);
  $('i-focus').onclick = () => selected && focusOn(selected);
  $('i-duplicate').onclick = duplicateSelected;
  $('i-hide').onclick = toggleHideSelected;
  $('i-reset').onclick = resetSelected;
  $('i-delete').onclick = removeSelected;
}

// ---------------------------------------------------------------------------------------------
// Pointer: pick, drag to move, drag the handle to turn, measure
// ---------------------------------------------------------------------------------------------
function setPointer(event) {
  const rect = canvas.getBoundingClientRect();
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
}
function pickPiece() {
  const meshes = active().filter((p) => p.group.visible).map((p) => p.mesh);
  const hit = raycaster.intersectObjects(meshes, false)[0];
  return hit ? { piece: objects.get(hit.object.userData.pieceId), point: hit.point } : null;
}
function planePoint(height) {
  const out = new THREE.Vector3();
  const ok = raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -height), out);
  return ok && out.distanceTo(camera.position) < 200 ? out : null;
}
function planePointFromScreenCentre() {
  raycaster.setFromCamera(pointer.set(0, 0), camera);
  return planePoint(0);
}

function onPointerDown(event) {
  if (!bundle || event.button !== 0) return;
  setPointer(event);
  drag = { x: event.clientX, y: event.clientY, moved: false, mode: null };
  if (placing || comparing || tool !== 'select' || !selected) return;
  const knobHit = gizmo.visible && raycaster.intersectObject(knob, false)[0];
  const hit = knobHit ? null : pickPiece();
  if (!knobHit && !(hit && hit.piece === selected)) return;
  const rotating = !!knobHit || event.shiftKey;
  const height = rotating ? selected.group.position.y : hit.point.y;
  const start = planePoint(height);
  if (!start) return;
  Object.assign(drag, {
    mode: rotating ? 'rotate' : 'move', height, piece: selected,
    offsetX: selected.group.position.x - start.x, offsetZ: selected.group.position.z - start.z,
    startAngle: Math.atan2(start.x - selected.group.position.x, start.z - selected.group.position.z),
    startYaw: selected.group.rotation.y, carried: carrySnapshot(selected), hadSupport: !!selected.support,
    snap: knobHit && event.shiftKey,
  });
  controls.enabled = false;
  canvas.setPointerCapture(event.pointerId);
}

function onPointerMove(event) {
  if (placing && !(drag && drag.moved)) {   // the piece being added follows the pointer over the floor
    if (drag && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) >= DRAG_PIXELS) { drag.moved = true; return; }
    setPointer(event);
    const point = planePoint(0);
    if (point) {
      const piece = placing.piece;
      piece.group.position.y = 0;
      movePieceTo(piece, point.x, point.z, piece.group.rotation.y, []);
      refreshInspector();
    }
    return;
  }
  if (!drag) return;
  if (!drag.moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < DRAG_PIXELS) return;
  drag.moved = true;
  if (!drag.mode) return;
  setPointer(event);
  const point = planePoint(drag.height);
  if (!point) return;
  const piece = drag.piece;
  if (drag.mode === 'move') {
    movePieceTo(piece, point.x + drag.offsetX, point.z + drag.offsetZ, piece.group.rotation.y, drag.carried);
  } else {
    const angle = Math.atan2(point.x - piece.group.position.x, point.z - piece.group.position.z);
    let yaw = drag.startYaw + (angle - drag.startAngle);
    if (event.altKey) yaw = Math.round(yaw / (Math.PI / 12)) * (Math.PI / 12);
    movePieceTo(piece, piece.group.position.x, piece.group.position.z, wrapAngle(yaw), drag.carried);
  }
  refreshInspector();
}

function onPointerUp(event) {
  if (!drag) return;
  const finished = drag;
  drag = null;
  controls.enabled = true;
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  if (finished.mode && finished.moved) {
    if (finished.mode === 'move') settle(finished.piece, finished.carried, finished.hadSupport);
    commit();
    return;
  }
  if (finished.moved || event.type === 'pointercancel') return;   // it was a camera drag
  setPointer(event);
  if (placing) { finishPlacing(); return; }
  if (tool === 'measure') { addMeasurePoint(); return; }
  if (comparing) return;
  const hit = pickPiece();
  select(hit ? hit.piece : null);
}

// ---------------------------------------------------------------------------------------------
// Measure tool
// ---------------------------------------------------------------------------------------------
const measureMaterial = new THREE.LineBasicMaterial({ color: WARN, depthTest: false });
const measureDot = new THREE.MeshBasicMaterial({ color: WARN, depthTest: false });
function measurePick() {
  const candidates = [];
  const pieceHit = pickPiece();
  if (pieceHit) candidates.push(pieceHit.point);
  // With the splat shown the dots are hidden, but they are still the surface a click lands on.
  if (roomPoints && (roomPoints.visible || (splat && splat.mesh.visible))) {
    raycaster.params.Points.threshold = Math.max(0.015, roomPoints.material.size * 0.6);
    const hit = raycaster.intersectObject(roomPoints, false)[0];
    if (hit) candidates.push(hit.point);
  }
  const floor = planePoint(0);
  if (floor) candidates.push(floor);
  candidates.sort((a, b) => a.distanceTo(camera.position) - b.distanceTo(camera.position));
  return candidates[0] || null;
}
function addDot(point) {
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 8), measureDot);
  dot.position.copy(point);
  dot.renderOrder = 12;
  scene.add(dot);
  return dot;
}
function addMeasurePoint() {
  const point = measurePick();
  if (!point) return;
  if (!pendingMeasure) {
    pendingMeasure = { a: point.clone(), dotA: addDot(point) };
  } else {
    const a = pendingMeasure.a, b = point.clone();
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), measureMaterial);
    line.renderOrder = 12;
    scene.add(line);
    const label = document.createElement('div');
    label.className = 'label measure';
    const distance = a.distanceTo(b);
    label.textContent = `${distance.toFixed(2)} m  ·  ${(distance / 0.0254).toFixed(1)} in`;
    $('labels').appendChild(label);
    measurements.push({ a, b, line, label, dots: [pendingMeasure.dotA, addDot(b)] });
    pendingMeasure = null;
  }
  refreshAll();
}
function clearMeasurements() {
  for (const m of measurements) { scene.remove(m.line, ...m.dots); m.line.geometry.dispose(); m.label.remove(); }
  measurements.length = 0;
  if (pendingMeasure) { scene.remove(pendingMeasure.dotA); pendingMeasure = null; }
  invalidate();
}
function setTool(next) {
  cancelPlacing();
  tool = next;
  if (tool === 'select' && pendingMeasure) { scene.remove(pendingMeasure.dotA); pendingMeasure = null; }
  refreshAll();
}

// ---------------------------------------------------------------------------------------------
// Camera moves
// ---------------------------------------------------------------------------------------------
function flyTo(position, target, fov, duration = 650) {
  const p0 = camera.position.clone(), t0 = controls.target.clone(), f0 = camera.fov;
  tweens.push({ start: performance.now(), duration, step: (t) => {
    camera.position.lerpVectors(p0, position, t);
    controls.target.lerpVectors(t0, target, t);
    if (fov) { camera.fov = f0 + (fov - f0) * t; camera.updateProjectionMatrix(); }
    controls.update();
  } });
}
function sceneFrame() {
  // Frame the furniture, not the whole cloud: stray far points would push the camera away.
  const box = new THREE.Box3();
  for (const p of active()) box.expandByPoint(p.group.position).expandByPoint(p.group.position.clone().add(new THREE.Vector3(0, p.size.h, 0)));
  if (box.isEmpty()) box.set(new THREE.Vector3(...bundle.bounds.min), new THREE.Vector3(...bundle.bounds.max));
  const center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(2.2, box.getSize(new THREE.Vector3()).length() / 2 + 0.8);
  return { center, radius };
}
function setView(kind, animate = true) {
  const { center, radius } = sceneFrame();
  const distance = radius / Math.tan(THREE.MathUtils.degToRad(25)) * 0.66;
  const target = new THREE.Vector3(center.x, Math.min(center.y, 0.6), center.z);
  let position;
  if (kind === 'top') {
    position = new THREE.Vector3(target.x, distance * 1.6, target.z + 0.01);
  } else {
    const first = bundle.cameras[0];
    const direction = first ? new THREE.Vector3(first.position[0] - center.x, 0, first.position[2] - center.z) : new THREE.Vector3(1, 0, 1);
    if (direction.lengthSq() < 0.01) direction.set(1, 0, 1);
    direction.normalize();
    position = new THREE.Vector3(target.x + direction.x * distance * 0.75, distance * 0.62, target.z + direction.z * distance * 0.75);
  }
  closePhotoView();
  if (animate) flyTo(position, target, 50);
  else { camera.position.copy(position); controls.target.copy(target); camera.fov = 50; camera.updateProjectionMatrix(); controls.update(); }
  invalidate();
}
function focusOn(piece) {
  const center = piece.group.position.clone().add(new THREE.Vector3(0, piece.size.h / 2, 0));
  const direction = new THREE.Vector3().subVectors(camera.position, controls.target);
  const distance = Math.max(2.4, Math.max(piece.size.w, piece.size.h, piece.size.d) * 3.2);
  if (direction.y / direction.length() < 0.3) direction.y = direction.length() * 0.45;
  direction.normalize().multiplyScalar(distance);
  flyTo(center.clone().add(direction), center);
}

function buildPhotoStrip() {
  const strip = $('photos');
  strip.textContent = '';
  if (!bundle.photos.length) return;
  const tag = document.createElement('span');
  tag.className = 'tag';
  tag.textContent = `Input photos (${bundle.photo_count})`;
  strip.appendChild(tag);
  for (const photo of bundle.photos) {
    const img = document.createElement('img');
    img.src = `scenes/${sceneName}/${photo.file}`;
    img.title = `Photo ${photo.view + 1}: view the 3D room from where it was taken`;
    img.onclick = () => {
      const cam = bundle.cameras[photo.view];
      if (!cam) return;
      const position = new THREE.Vector3(...cam.position);
      const target = position.clone().add(new THREE.Vector3(...cam.forward).normalize().multiplyScalar(2.5));
      // Show at least as much as the photo does: widen the view when the window is narrower than the photo.
      const photoAspect = img.naturalWidth && img.naturalHeight ? img.naturalWidth / img.naturalHeight : camera.aspect;
      const half = Math.tan(THREE.MathUtils.degToRad((cam.fov_y || 50) / 2));
      const fov = THREE.MathUtils.radToDeg(2 * Math.atan(half * Math.max(1, photoAspect / camera.aspect)));
      flyTo(position, target, Math.min(fov, 100), 900);
      strip.querySelectorAll('img').forEach((el) => el.classList.toggle('active', el === img));
      $('photo-view-img').src = img.src;
      $('photo-view-caption').textContent = `Photo ${photo.view + 1} of ${bundle.photo_count}, and the room from the same spot`;
      $('photo-view').hidden = false;
    };
    strip.appendChild(img);
  }
}
function closePhotoView() {
  $('photo-view').hidden = true;
  $('photos').querySelectorAll('img').forEach((el) => el.classList.remove('active'));
}

// ---------------------------------------------------------------------------------------------
// Save, export
// ---------------------------------------------------------------------------------------------
async function saveLayout() {
  cancelPlacing();
  if (comparing) toggleCompare();
  const body = JSON.stringify({ scene: sceneName, format: 'roomfit-layout-1', units: 'metres', objects: snapshot() });
  try {
    const response = await fetch(`api/layout?scene=${sceneName}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
    if (!response.ok) throw new Error(String(response.status));
    savedCursor = cursor;
    refreshAll();
    toast(`Layout saved to scenes/${sceneName}/layout.json`);
  } catch (error) {
    toast('Could not save: start the editor with serve_editor.py', 4000);
  }
}
function exportGlb() {
  const out = new THREE.Scene();
  out.name = `RoomFit ${sceneName}`;
  for (const piece of active()) {
    if (piece.hidden) continue;
    const mesh = new THREE.Mesh(piece.record.geometry, meshMaterial);
    mesh.name = piece.id;
    mesh.position.copy(piece.group.position);
    mesh.rotation.y = piece.group.rotation.y;
    out.add(mesh);
  }
  toast('Exporting…', 60000);
  new GLTFExporter().parse(out, (glb) => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([glb], { type: 'model/gltf-binary' }));
    link.download = `roomfit_${sceneName}_layout.glb`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    toast(`Exported ${out.children.length} pieces to ${link.download}`);
  }, (error) => toast(`Export failed: ${error}`, 5000), { binary: true });
}
// Room background: 'splat', 'points', or 'none'. B switches between the splat and the dots.
function setBackground(kind) {
  if (kind === 'splat' && !splat) kind = 'points';
  $('show-splat').checked = kind === 'splat';
  $('show-points').checked = kind === 'points';
  if (splat) splat.mesh.visible = kind === 'splat';
  if (roomPoints) roomPoints.visible = kind === 'points';
  invalidate();
}
function toggleBackground() {
  if (!splat) return;
  const next = splat.mesh.visible ? 'points' : 'splat';
  setBackground(next);
  toast(next === 'splat' ? 'Room: Gaussian splat' : 'Room: point cloud');
}
async function resetLayout() {
  cancelPlacing();
  if (comparing) toggleCompare();
  applyState(originalState, true);
  setTimeout(() => commit('Layout reset to the original capture'), 400);
}

// ---------------------------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------------------------
function bindUi() {
  $('tool-select').onclick = () => setTool('select');
  $('tool-measure').onclick = () => setTool('measure');
  $('view-3d').onclick = () => setView('3d');
  $('view-top').onclick = () => setView('top');
  $('undo').onclick = undo;
  $('redo').onclick = redo;
  $('compare').onclick = toggleCompare;
  $('save').onclick = saveLayout;
  $('export').onclick = exportGlb;
  $('reset-layout').onclick = resetLayout;
  $('search').addEventListener('input', refreshList);
  $('display-toggle').onclick = () => { $('add-panel').hidden = true; $('display-panel').hidden = !$('display-panel').hidden; };
  $('add-piece').onclick = openAddPanel;
  $('add-close').onclick = () => { $('add-panel').hidden = true; };
  $('add-source').onchange = refreshAddList;
  $('add-search').addEventListener('input', refreshAddList);
  $('add-import').onclick = importFile;
  $('add-dimension').onchange = () => { $('add-value').disabled = $('add-unit').disabled = !$('add-dimension').value; };
  $('add-file').onchange = () => { const file = $('add-file').files[0]; if (file && !$('add-label').value) $('add-label').value = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '); };
  $('show-points').onchange = (e) => { roomPoints.visible = e.target.checked; invalidate(); };
  $('show-splat').onchange = (e) => { if (splat) splat.mesh.visible = e.target.checked; invalidate(); };
  $('splat-cull').onchange = (e) => { if (splat) splat.cull = e.target.checked; invalidate(); };
  $('show-floor').onchange = (e) => { floorMesh.visible = e.target.checked; invalidate(); };
  $('show-grid').onchange = (e) => { grid.visible = e.target.checked; invalidate(); };
  $('show-cameras').onchange = (e) => { cameraMarks.visible = e.target.checked; invalidate(); };
  $('point-size').oninput = (e) => { roomPoints.material.size = parseFloat(e.target.value); invalidate(); };
  $('light').oninput = (e) => { const k = parseFloat(e.target.value); hemi.intensity = 2.6 * k; sun.intensity = 1.1 * k; invalidate(); };
  $('photo-view-close').onclick = closePhotoView;
  $('scene-select').onchange = (e) => {
    if (cursor !== savedCursor && !window.confirm('This layout has unsaved changes. Switch scenes anyway?')) { e.target.value = sceneName; return; }
    loadScene(e.target.value);
  };
  bindInspector();

  window.addEventListener('keydown', (event) => {
    if (event.target.matches('input, select, textarea')) return;
    const mod = event.metaKey || event.ctrlKey;
    const key = event.key.toLowerCase();
    if (mod && key === 'z') { event.preventDefault(); event.shiftKey ? redo() : undo(); return; }
    if (mod && key === 'y') { event.preventDefault(); redo(); return; }
    if (mod && key === 's') { event.preventDefault(); saveLayout(); return; }
    if (mod) return;
    const handled = {
      escape: () => { if (placing) cancelPlacing(); else if (!$('add-panel').hidden) $('add-panel').hidden = true; else if (pendingMeasure || tool === 'measure') { setTool('select'); } else select(null); },
      a: openAddPanel,
      delete: () => (placing ? cancelPlacing() : removeSelected()), backspace: () => (placing ? cancelPlacing() : removeSelected()),
      q: () => rotateSelected(Math.PI / 12), e: () => rotateSelected(-Math.PI / 12),
      d: duplicateSelected, h: toggleHideSelected, f: () => selected && focusOn(selected),
      m: () => setTool(tool === 'measure' ? 'select' : 'measure'), v: () => setTool('select'),
      t: () => setView('top'), 1: () => setView('3d'), o: toggleCompare,
      c: clearMeasurements, b: toggleBackground,
      arrowleft: () => nudgeSelected(-0.05, 0), arrowright: () => nudgeSelected(0.05, 0),
      arrowup: () => nudgeSelected(0, 0.05), arrowdown: () => nudgeSelected(0, -0.05),
    }[key];
    if (handled) { event.preventDefault(); handled(); }
  });
  window.addEventListener('beforeunload', (event) => { if (cursor !== savedCursor) { event.preventDefault(); event.returnValue = ''; } });
}

function resize() {
  const width = viewport.clientWidth, height = viewport.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  invalidate();
}
new ResizeObserver(resize).observe(viewport);

const projected = new THREE.Vector3();
function placeLabel(element, point) {
  projected.copy(point).project(camera);
  const visible = projected.z < 1 && Math.abs(projected.x) < 1.1 && Math.abs(projected.y) < 1.1;
  element.style.display = visible ? '' : 'none';
  if (visible) { element.style.left = `${((projected.x + 1) / 2) * viewport.clientWidth}px`; element.style.top = `${((1 - projected.y) / 2) * viewport.clientHeight}px`; }
}
const selectionLabel = document.createElement('div');
selectionLabel.className = 'label';
$('labels').appendChild(selectionLabel);

function frame(now) {
  requestAnimationFrame(frame);
  if (tweens.length) {
    for (let i = tweens.length - 1; i >= 0; i--) {
      const tween = tweens[i];
      const t = Math.min(1, (now - tween.start) / tween.duration);
      tween.step(easeInOut(t));
      if (t >= 1) tweens.splice(i, 1);
    }
    needsRender = true;
  }
  if (controls.update()) needsRender = true;
  if (!needsRender) return;
  needsRender = false;
  updateGizmo();
  if (selected && selected.group.visible && !comparing) {
    selectionLabel.textContent = `${selected.label}  ·  ${selected.size.w.toFixed(2)} × ${selected.size.d.toFixed(2)} × ${selected.size.h.toFixed(2)} m`;
    placeLabel(selectionLabel, selected.group.position.clone().add(new THREE.Vector3(0, selected.size.h + 0.12, 0)));
  } else selectionLabel.style.display = 'none';
  for (const m of measurements) placeLabel(m.label, m.a.clone().add(m.b).multiplyScalar(0.5));
  renderer.render(scene, camera);
}

async function start() {
  bindUi();
  resize();
  requestAnimationFrame(frame);
  let scenes = [];
  try { scenes = (await (await fetch('api/scenes', { cache: 'no-store' })).json()).scenes; } catch (error) { /* static hosting */ }
  const wanted = new URLSearchParams(location.search).get('scene');
  const picker = $('scene-select');
  for (const item of scenes) {
    const option = document.createElement('option');
    option.value = item.name;
    option.textContent = `${item.title} (${item.objects} pieces)`;
    picker.appendChild(option);
  }
  const name = wanted || (scenes[0] && scenes[0].name);
  if (!name) { setLoading('No scenes yet. Build one with: python roomfit.py --scene <name>', 0); return; }
  picker.value = name;
  try { await loadScene(name); } catch (error) { console.error(error); setLoading(`Could not load ${name}: ${error.message}`, 0); }
}

// A small handle for scripted checks and for the browser console.
window.roomfit = { get splat() { return splat; }, setBackground, invalidate, pieceVoxels, ROOM_HITS, getCatalog, loadAddedRecord, floorShare, startPlacing, finishPlacing, cancelPlacing, roomCheck, nearestPiece, overlapsOf, refreshInspector, get placing() { return placing; }, get occupancy() { return occupancy; }, objects, select: (id) => select(objects.get(id) || null), snapshot, undo, redo, setView, toggleCompare, saveLayout, get selected() { return selected; }, get ready() { return !!bundle && $('loading').style.display === 'none'; }, camera, controls };

start();
