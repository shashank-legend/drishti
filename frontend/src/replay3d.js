// The 3D driving view of the 360° replay: road map, our car, tracked road users and the path ahead.
// Data frame: x = forward, y = left (metres). Three.js: (x, y) -> (-y, 0, -x), so forward is -Z.
// Positions are blended between recorded frames by track id, so motion is smooth.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { makeModel, makeCar } from './models.js';

const THEMES = {
  day: { sky: 0xeceff3, road: 0xc4cad3, pavement: 0xdfe2e7, kerb: 0xa9b0bc, crossing: 0xeef1f4, lane: 0xffffff, yellow: 0xdda52c, car: 0x9aa3b0, ego: 0xffffff, truth: 0x0c9f86, shadow: 0.28 },
  night: { sky: 0x0b0f17, road: 0x222c42, pavement: 0x151b28, kerb: 0x4a5778, crossing: 0x333d59, lane: 0x8d9cbd, yellow: 0xb29a46, car: 0xaeb6c4, ego: 0xf4f6f9, truth: 0x2fe0c2, shadow: 0.5 },
};
const ALERT = { caution: 0xf59e0b, danger: 0xe5383b };
const PATH_BLUE = 0x2f7cf6;
const VIEWS = { back: [[0, 9, 13.5], [0, 0, -8]], front: [[0, 6.5, -16], [0, 0.5, 2]], top: [[0, 58, -5.9], [0, 0, -6]], orbit: [[-17, 15, 13], [0, 0, -4]] };
const UP = new THREE.Vector3(0, 1, 0);
const v3 = (x, y, h = 0) => new THREE.Vector3(-y, h, -x);
const mix = (a, b, k) => a + (b - a) * k;
const mixAngle = (a, b, k) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * k;

function canvasTexture(w, h, paint) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  paint(c.getContext('2d'));
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function createScene3D(container, map) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  container.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color();
  scene.fog = new THREE.Fog(0, 55, 130);
  const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 300);
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(-12, 30, 10);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8d949f, 1.5), sun);
  const render = () => renderer.render(scene, camera);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enabled = false;
  controls.addEventListener('change', () => controls.enabled && render());

  // ---- the map, built once in city coordinates; each frame only moves it under the car ----
  const world = new THREE.Group();
  scene.add(world);
  const flat = () => new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
  const mats = { road: flat(), crossing: flat(), lane: flat(), yellow: flat(), pavement: flat(), kerb: flat() };
  const area = (pts, mat, h) => {
    const shape = new THREE.Shape(pts.map(([px, py]) => new THREE.Vector2(-py, px)));
    const m = new THREE.Mesh(new THREE.ShapeGeometry(shape).rotateX(-Math.PI / 2), mat);
    m.position.y = h;
    world.add(m);
  };
  for (const a of map.drivable) area(a, mats.road, 0);
  for (const a of map.crossings) area(a, mats.crossing, 0.01);
  const quads = { lane: [], yellow: [] };              // lane paint as real strips, 14 cm wide
  for (const { pts, mark } of map.lanes) {
    if (mark === 'NONE' || mark === 'UNKNOWN') continue;
    const out = quads[mark.includes('YELLOW') ? 'yellow' : 'lane'];
    const dash = mark.includes('DASH');
    let along = 0;
    for (let i = 1; i < pts.length; i++) {
      const [ax, ay] = pts[i - 1], [bx, by] = pts[i];
      const len = Math.hypot(bx - ax, by - ay) || 1e-6, nx = (-(by - ay) / len) * 0.07, ny = ((bx - ax) / len) * 0.07;
      for (let s = 0; s < len;) {
        const phase = (along + s) % 6;                  // dashed: 3 m paint, 3 m gap
        const step = Math.min(dash ? (phase < 3 ? 3 - phase : 6 - phase) : len, len - s);
        if (!dash || phase < 3) {
          const p = (d, side) => v3(ax + ((bx - ax) * d) / len + nx * side, ay + ((by - ay) * d) / len + ny * side, 0.02);
          const [a, b, c, d] = [p(s, 1), p(s, -1), p(s + step, 1), p(s + step, -1)];
          out.push(a, b, c, b, d, c);
        }
        s += step + 1e-4;
      }
      along += len;
    }
  }
  for (const k of ['lane', 'yellow']) world.add(new THREE.Mesh(new THREE.BufferGeometry().setFromPoints(quads[k]), mats[k]));

  // pavements and raised kerbs along the edge of the road
  const pave = [], kerb = [];
  const quad = (out, a, b, c, d) => out.push(a, b, c, b, d, c);
  for (const [x1, y1, x2, y2, nx, ny, width] of map.kerbs || []) {
    const at = (x, y, d, h) => v3(x + nx * d, y + ny * d, h);
    quad(pave, at(x1, y1, 0.2, 0.012), at(x1, y1, width, 0.012), at(x2, y2, 0.2, 0.012), at(x2, y2, width, 0.012));
    quad(kerb, at(x1, y1, 0, 0), at(x1, y1, 0, 0.16), at(x2, y2, 0, 0), at(x2, y2, 0, 0.16));   // face
    quad(kerb, at(x1, y1, 0, 0.16), at(x1, y1, 0.22, 0.16), at(x2, y2, 0, 0.16), at(x2, y2, 0.22, 0.16));
  }
  world.add(new THREE.Mesh(new THREE.BufferGeometry().setFromPoints(pave), mats.pavement));
  world.add(new THREE.Mesh(new THREE.BufferGeometry().setFromPoints(kerb), mats.kerb));

  // ---- cars, shadows, markers ----
  const shadowTex = canvasTexture(64, 64, (g) => {
    const r = g.createRadialGradient(32, 32, 4, 32, 32, 31);
    r.addColorStop(0, 'rgba(0,0,0,1)'); r.addColorStop(0.6, 'rgba(0,0,0,.6)'); r.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  });
  const shadowMat = new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false });
  const plane = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const addShadow = (model) => {
    const s = new THREE.Mesh(plane, shadowMat);
    s.scale.set((model.userData.width || 1) * 1.6, 1, (model.userData.length || 1) * 1.3);
    s.position.y = 0.03;
    model.add(s);
  };

  const ego = makeCar({ ego: true });
  addShadow(ego);
  ego.position.copy(v3(1.4, 0));                       // data origin is our rear axle
  scene.add(ego);

  const pathMat = new THREE.MeshBasicMaterial({ color: PATH_BLUE, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false });
  const path = new THREE.Mesh(new THREE.BufferGeometry(), pathMat);
  scene.add(path);

  const actors = new Map();                            // track id -> {model, ring, label}
  const ringGeo = new THREE.RingGeometry(0.82, 1, 40).rotateX(-Math.PI / 2);
  function actor(o) {
    let a = actors.get(o.id);
    if (a && a.cls !== (o.type || o.cls)) { scene.remove(a.model, a.ring, a.label); actors.delete(o.id); a = null; }
    if (a) return a;
    const model = makeModel(o.g === 'vehicle' ? o.type : o.cls);
    if (o.g === 'vehicle') model.scale.set(o.w / model.userData.width, 1, o.l / model.userData.length);
    addShadow(model);
    const ring = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, depthWrite: false }));
    const label = new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true, depthTest: false }));
    label.scale.set(3.6, 0.9, 1);
    scene.add(model, ring, label);
    a = { cls: o.type || o.cls, model, ring, label, text: '' };
    actors.set(o.id, a);
    return a;
  }
  function write(a, text, level) {
    if (a.text === text + level) return;
    a.text = text + level;
    a.label.material.map?.dispose();
    a.label.material.map = canvasTexture(256, 64, (g) => {
      g.fillStyle = level === 'danger' ? '#e5383b' : '#f59e0b';
      g.beginPath(); g.roundRect(48, 8, 160, 48, 24); g.fill();
      g.fillStyle = '#fff'; g.font = '600 30px "Chakra Petch", system-ui, sans-serif';
      g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, 128, 33);
    });
    a.label.material.needsUpdate = true;
  }

  const truth = new THREE.Group();
  const truthMat = new THREE.LineBasicMaterial();
  const unitBox = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
  scene.add(truth);

  let theme = THEMES.day;
  function setTheme(name) {
    theme = THEMES[name];
    scene.background.setHex(theme.sky);
    scene.fog.color.setHex(theme.sky);
    for (const k of Object.keys(mats)) mats[k].color.setHex(theme[k]);
    truthMat.color.setHex(theme.truth);
    shadowMat.opacity = theme.shadow;
    ego.userData.body.color.setHex(theme.ego);
  }

  // our own path for the next few seconds, from speed and turn rate (behind us when reversing)
  function drawPath(speed, yawRate) {
    path.visible = Math.abs(speed) > 0.6;
    if (!path.visible) return;
    const seconds = Math.min(Math.max(14 / Math.abs(speed), 2), 5);
    let x = speed > 0 ? 3.8 : -1, y = 0, yaw = 0;
    const pts = [];
    for (let i = 0; i <= 24; i++) {
      const nx = -Math.sin(yaw) * 0.85, ny = Math.cos(yaw) * 0.85;
      pts.push(v3(x + nx, y + ny, 0.04), v3(x - nx, y - ny, 0.04));
      x += (speed * Math.cos(yaw) * seconds) / 24;
      y += (speed * Math.sin(yaw) * seconds) / 24;
      yaw += (yawRate * seconds) / 24;
    }
    const tri = [];
    for (let i = 0; i < 24; i++) { const k = i * 2; tri.push(pts[k], pts[k + 1], pts[k + 2], pts[k + 1], pts[k + 3], pts[k + 2]); }
    path.geometry.dispose();
    path.geometry = new THREE.BufferGeometry().setFromPoints(tri);
  }

  // draw the moment `k` (0..1) of the way from frame f to frame g
  function update(f, g, k, showTruth) {
    const yaw = mixAngle(f.yaw, g.yaw, k), px = mix(f.pos[0], g.pos[0], k), py = mix(f.pos[1], g.pos[1], k);
    world.rotation.y = -yaw;
    world.position.copy(v3(px, py).negate().applyAxisAngle(UP, -yaw));
    drawPath(mix(f.speed, g.speed, k), f.yaw_rate);
    const next = new Map(g.objs.map((o) => [o.id, o]));
    const shown = new Set();
    for (const o of f.objs) {
      const to = next.get(o.id) || o;
      const r = Math.hypot(mix(o.x, to.x, k), mix(o.y, to.y, k));       // distance to its nearest point
      const at = v3(mix(o.cx, to.cx, k), mix(o.cy, to.cy, k));
      const a = actor(o);
      shown.add(o.id);
      a.model.position.copy(at);
      a.model.rotation.y = mixAngle(o.yaw, to.yaw, k);
      const alert = ALERT[o.level];
      a.model.userData.body?.color.setHex(alert ?? theme.car);
      a.model.visible = true;
      a.ring.visible = a.label.visible = Boolean(alert);
      if (alert) {
        a.ring.material.color.setHex(alert);
        a.ring.scale.setScalar((a.model.userData.length || 1) * 0.6 + 0.4);
        a.ring.position.set(at.x, 0.05, at.z);
        a.label.position.set(at.x, 2.9, at.z);
        write(a, `${Math.round(r)} m`, o.level);
      }
    }
    for (const [id, a] of actors) if (!shown.has(id)) a.model.visible = a.ring.visible = a.label.visible = false;
    truth.clear();
    if (showTruth) {
      for (const t of f.gt) {
        const box = new THREE.LineSegments(unitBox, truthMat);
        box.scale.set(t.w, 1.6, t.l);
        box.position.copy(v3(t.x, t.y, 0.8));
        box.rotation.y = t.yaw;
        truth.add(box);
      }
    }
    render();
  }

  function setView(name) {
    const [pos, look] = VIEWS[name];
    controls.enabled = name === 'orbit';
    camera.position.set(...pos);
    controls.target.set(...look);
    camera.lookAt(controls.target);
    render();
  }

  new ResizeObserver(() => {
    const w = container.clientWidth, h = container.clientHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    render();
  }).observe(container);

  setTheme('day');
  return { update, setView, setTheme };
}
