// RoomFit editor: the Gaussian-splat room background.
//
// splat.bin (written by pipeline/export_editor_scene.py) holds, for N Gaussians in the leveled frame:
//   centres N x 3 float32 | covariances N x 6 float32 (xx xy xz yy yz zz) | facing N x 4 int8 | colours N x 4 uint8 (rgb, opacity)
//
// Each Gaussian is drawn as one screen-space quad: its 3D covariance is projected to a 2D ellipse
// in the vertex shader and the fragment shader fades it with exp(-r^2). Quads are blended back to
// front, so they are re-sorted by depth in a worker whenever the camera turns or moves. Depth is
// tested but not written: furniture meshes, which are opaque and drawn first, hide the splat behind
// them, and the splat in front of a mesh blends over it.
//
// The facing direction lets the editor hide what should not be seen from where the camera is, the
// way a dollhouse view does. At full length it is the Gaussian's normal: the Gaussian is hidden
// from behind (the near walls and the ceiling when looking into the room from outside). At half
// length it is the direction the Gaussian was photographed from, for Gaussians every photo saw
// edge-on: those are faded out as the view leaves that direction, where they would be streaks.
// The same switch cuts away what stands between the camera and what it looks at: Gaussians nearer
// the camera than a share of the distance to the orbit centre. That is the wall the camera looks
// over, whose Gaussians do not all have a normal good enough for the first rule.
import * as THREE from 'three';

const TEXTURE_WIDTH = 2048;
const NEAR_SHARE = 0.7;            // cut-away: this share of the distance from the camera to the orbit centre

const SORT_WORKER = `
let centers = null, count = 0, depth = null, keys = null;
const BINS = 65536;
self.onmessage = (event) => {
  const message = event.data;
  if (message.centers) { centers = message.centers; count = centers.length / 3; depth = new Float32Array(count); keys = new Uint16Array(count); return; }
  const [ax, ay, az] = message.row;                // view-space z of a point is ax*x + ay*y + az*z + const
  let low = Infinity, high = -Infinity;
  for (let i = 0, j = 0; i < count; i++, j += 3) {
    const z = ax * centers[j] + ay * centers[j + 1] + az * centers[j + 2];
    depth[i] = z;
    if (z < low) low = z;
    if (z > high) high = z;
  }
  // Counting sort, farthest (most negative view z) first.
  const scale = (BINS - 1) / Math.max(high - low, 1e-9);
  const starts = new Uint32Array(BINS + 1);
  for (let i = 0; i < count; i++) { const k = ((depth[i] - low) * scale) | 0; keys[i] = k; starts[k + 1]++; }
  for (let k = 0; k < BINS; k++) starts[k + 1] += starts[k];
  const order = new Float32Array(count);
  for (let i = 0; i < count; i++) order[starts[keys[i]]++] = i;
  self.postMessage({ order, ticket: message.ticket }, [order.buffer]);
};`;

const VERTEX = `
precision highp float;
precision highp int;
uniform highp sampler2D tCentre;   // x y z, facing.x
uniform highp sampler2D tCovA;     // xx xy xz, facing.y
uniform highp sampler2D tCovB;     // yy yz zz, facing.z
uniform highp sampler2D tColour;   // r g b opacity
uniform vec2 uViewport;            // drawing buffer, pixels
uniform vec2 uFocal;               // pixels
uniform float uCull;
uniform float uNear;               // metres: Gaussians nearer the camera than this are cut away (0 = off)
attribute float splatIndex;
varying vec4 vColour;
varying vec2 vOffset;

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);          // outside the clip volume unless set below
  int index = int(splatIndex);
  ivec2 texel = ivec2(index % ${TEXTURE_WIDTH}, index / ${TEXTURE_WIDTH});
  vec4 a = texelFetch(tCentre, texel, 0), b = texelFetch(tCovA, texel, 0), c = texelFetch(tCovB, texel, 0);
  vec3 centre = a.xyz;
  vec3 toCamera = normalize(cameraPosition - centre);
  float shown = 1.0;
  if (uCull > 0.5) {
    vec3 facing = vec3(a.w, b.w, c.w);
    float size = length(facing), cosine = dot(facing, toCamera) / max(size, 1e-6);
    if (size > 0.75) { shown = smoothstep(0.02, 0.15, cosine); if (shown <= 0.0) return; }   // a normal: hidden from behind, faded when seen edge-on
    else { shown = smoothstep(0.25, 0.65, cosine); if (shown <= 0.0) return; }   // seen edge-on: only near where it was photographed from
    if (uNear > 0.0) { shown *= smoothstep(0.75 * uNear, uNear, distance(cameraPosition, centre)); if (shown <= 0.0) return; }
  }

  vec4 view = modelViewMatrix * vec4(centre, 1.0);
  if (view.z > -0.05) return;
  vec4 clip = projectionMatrix * view;
  if (abs(clip.x) > 1.3 * clip.w || abs(clip.y) > 1.3 * clip.w) return;

  // Projection Jacobian in three's camera space (looking down -z, y up), in pixels.
  float inverseZ = 1.0 / view.z;
  vec2 limit = 1.3 * 0.5 * uViewport / uFocal;
  vec2 ratio = clamp(view.xy * -inverseZ, -limit, limit) * -view.z;
  mat3 jacobian = mat3(
    -uFocal.x * inverseZ, 0.0, 0.0,
    0.0, -uFocal.y * inverseZ, 0.0,
    uFocal.x * ratio.x * inverseZ * inverseZ, uFocal.y * ratio.y * inverseZ * inverseZ, 0.0);
  mat3 covariance = mat3(b.x, b.y, b.z,  b.y, c.x, c.y,  b.z, c.y, c.z);
  mat3 transform = jacobian * mat3(modelViewMatrix);
  mat3 projected = transform * covariance * transpose(transform);
  float xx = projected[0][0] + 0.3, yy = projected[1][1] + 0.3, xy = projected[0][1];   // +0.3: one-pixel low-pass, as in training

  float mid = 0.5 * (xx + yy), radius = length(vec2(0.5 * (xx - yy), xy));
  float major = mid + radius, minor = mid - radius;
  if (minor <= 0.0) return;
  vec2 axis = abs(xy) < 1e-6 ? (xx >= yy ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(xy, major - xx));
  vec2 majorAxis = min(sqrt(2.0 * major), 1024.0) * axis;
  vec2 minorAxis = min(sqrt(2.0 * minor), 1024.0) * vec2(axis.y, -axis.x);
  // Whatever still draws as a long thin line from here is a streak, not a surface: fade it.
  if (uCull > 0.5) {
    float majorPixels = sqrt(2.0 * major), minorPixels = sqrt(2.0 * minor);
    shown *= 1.0 - smoothstep(4.0, 8.0, majorPixels / minorPixels) * smoothstep(12.0, 30.0, majorPixels);
    if (shown <= 0.0) return;
  }

  vColour = texelFetch(tColour, texel, 0);
  vColour.a *= shown;
  vOffset = position.xy;                            // quad corners at +-2: the ellipse out to 2.8 sigma
  vec2 centreNdc = clip.xy / clip.w;
  gl_Position = vec4(centreNdc + (position.x * majorAxis + position.y * minorAxis) * 2.0 / uViewport, clip.z / clip.w, 1.0);
}`;

const FRAGMENT = `
precision highp float;
varying vec4 vColour;
varying vec2 vOffset;
void main() {
  float r2 = dot(vOffset, vOffset);
  if (r2 > 4.0) discard;
  float alpha = vColour.a * exp(-r2);
  if (alpha < 0.004) discard;
  gl_FragColor = vec4(vColour.rgb, alpha);          // colours were trained in sRGB and are blended in sRGB
}`;

function floatTexture(data, height) {
  const texture = new THREE.DataTexture(data, TEXTURE_WIDTH, height, THREE.RGBAFormat, THREE.FloatType);
  texture.needsUpdate = true;
  return texture;
}

export class SplatBackground {
  // buffer: the bytes of splat.bin; count: Gaussians in it; onSorted: called when a new depth order is in place.
  constructor(buffer, count, onSorted) {
    this.count = count;
    this.onSorted = onSorted;
    const height = Math.ceil(count / TEXTURE_WIDTH);
    const size = TEXTURE_WIDTH * height * 4;
    const centres = new Float32Array(buffer, 0, count * 3);
    const cov = new Float32Array(buffer, count * 12, count * 6);
    const normals = new Int8Array(buffer, count * 36, count * 4);
    const colours = new Uint8Array(buffer, count * 40, count * 4);
    const centreData = new Float32Array(size), covA = new Float32Array(size), covB = new Float32Array(size);
    const colourData = new Uint8Array(size);
    for (let i = 0; i < count; i++) {
      const o = i * 4, p = i * 3, q = i * 6;
      centreData[o] = centres[p]; centreData[o + 1] = centres[p + 1]; centreData[o + 2] = centres[p + 2]; centreData[o + 3] = normals[o] / 127;
      covA[o] = cov[q]; covA[o + 1] = cov[q + 1]; covA[o + 2] = cov[q + 2]; covA[o + 3] = normals[o + 1] / 127;
      covB[o] = cov[q + 3]; covB[o + 1] = cov[q + 4]; covB[o + 2] = cov[q + 5]; covB[o + 3] = normals[o + 2] / 127;
    }
    colourData.set(colours);
    this.textures = [floatTexture(centreData, height), floatTexture(covA, height), floatTexture(covB, height)];
    const colourTexture = new THREE.DataTexture(colourData, TEXTURE_WIDTH, height, THREE.RGBAFormat, THREE.UnsignedByteType);
    colourTexture.needsUpdate = true;
    this.textures.push(colourTexture);

    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-2, -2, 0, 2, -2, 0, 2, 2, 0, -2, 2, 0]), 3));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    const order = new Float32Array(count);
    for (let i = 0; i < count; i++) order[i] = i;
    this.order = new THREE.InstancedBufferAttribute(order, 1);
    this.order.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('splatIndex', this.order);
    geometry.instanceCount = count;

    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: {
        tCentre: { value: this.textures[0] }, tCovA: { value: this.textures[1] }, tCovB: { value: this.textures[2] }, tColour: { value: colourTexture },
        uViewport: { value: new THREE.Vector2(1, 1) }, uFocal: { value: new THREE.Vector2(1, 1) }, uCull: { value: 1 }, uNear: { value: 0 },
      },
      transparent: true, depthTest: true, depthWrite: false, blending: THREE.NormalBlending,
      side: THREE.DoubleSide,                        // the ellipse axes can wind the quad either way
    });
    this.mesh = new THREE.Mesh(geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -10;                     // before the other see-through things (grid, handles)
    this.mesh.raycast = () => {};
    this.mesh.onBeforeRender = (renderer, scene, camera) => this.prepare(renderer, camera);

    this.worker = new Worker(URL.createObjectURL(new Blob([SORT_WORKER], { type: 'text/javascript' })));
    this.worker.postMessage({ centers: centres.slice() });
    this.busy = false;
    this.ticket = 0;
    this.sortedRow = new THREE.Vector3(0, 0, 0);     // view direction the current order was sorted for
    this.wantedRow = new THREE.Vector3();
    this.sorts = 0;
    this.target = null;                              // THREE.Vector3 the camera orbits (set by the editor), for the cut-away
    this.worker.onmessage = (event) => {
      this.order.array.set(event.data.order);
      this.order.needsUpdate = true;
      this.busy = false;
      this.sorts++;
      this.onSorted();
    };
  }

  set cull(on) { this.material.uniforms.uCull.value = on ? 1 : 0; }

  prepare(renderer, camera) {
    const uniforms = this.material.uniforms;
    renderer.getDrawingBufferSize(uniforms.uViewport.value);
    const projection = camera.projectionMatrix.elements;
    uniforms.uFocal.value.set(0.5 * uniforms.uViewport.value.x * projection[0], 0.5 * uniforms.uViewport.value.y * projection[5]);
    uniforms.uNear.value = this.target ? NEAR_SHARE * camera.position.distanceTo(this.target) : 0;
    // The order depends only on the view direction (the third row of the view matrix).
    const view = camera.matrixWorldInverse.elements;
    this.wantedRow.set(view[2], view[6], view[10]);
    if (!this.busy && this.wantedRow.distanceToSquared(this.sortedRow) > 1e-6) {
      this.busy = true;
      this.sortedRow.copy(this.wantedRow);
      this.worker.postMessage({ row: [view[2], view[6], view[10]], ticket: ++this.ticket });
    }
  }

  dispose() {
    this.worker.terminate();
    for (const texture of this.textures) texture.dispose();
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}
