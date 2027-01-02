// 360° replay: the 3D driving view plus the seven cameras. It animates only while playing
// (at most 30 frames a second) and otherwise draws only when something changes, to keep the laptop cool.
import { createScene3D } from './replay3d.js';

const $ = (id) => document.getElementById(id);
const CAMS = [['ring_front_left', 'Front left'], ['ring_front_center', 'Front'], ['ring_front_right', 'Front right'],
  ['ring_side_left', 'Left'], null, ['ring_side_right', 'Right'],
  ['ring_rear_left', 'Rear left'], null, ['ring_rear_right', 'Rear right']];
const TITLE = { safe: 'Road clear', caution: 'Caution', danger: 'Collision risk' };
const RANK = { safe: 0, caution: 1, danger: 2 };
const NAME = { car: 'Car', suv: 'SUV', pickup: 'Pickup / van', truck: 'Lorry', bus: 'Bus', person: 'Person', motorcycle: 'Motorcycle', bicycle: 'Cyclist' };
const RATES = [1, 2, 0.5];

let data, scene3d, base = '', drive = '', index = -1, head = 0, playing = false, last = 0, rate = 1, zoomed = null;

// the drive list, test drives first, each labelled with the set it belongs to
async function findReplay() {
  const drives = await (await fetch('api/drives')).json();
  if (!drives.length) throw new Error('no drive');
  const split = await fetch('av2/split.json').then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  const setOf = (d) => (split.test?.includes(d) ? 'Test' : split.tune?.includes(d) ? 'Tuning' : 'Unsorted');
  drives.sort((a, b) => setOf(a).localeCompare(setOf(b)));
  const want = new URLSearchParams(location.search).get('drive');
  drive = drives.includes(want) ? want : drives[0];
  $('drive').innerHTML = drives.map((d) => `<option value="${encodeURIComponent(d)}"${d === drive ? ' selected' : ''}>${setOf(d)} · ${d.replace(/[<>&"]/g, '')}</option>`).join('');
  $('drive').onchange = (e) => { location.search = `?drive=${e.target.value}`; };
  base = `av2/${drive}/drishti`;
  const main = await (await fetch(`${base}/replay.json`)).json();
  // drives that also have results from another detector get a second menu to switch between them
  const models = main.metrics.models ?? [];
  const model = models.find((m) => m === new URLSearchParams(location.search).get('model'));
  $('model').hidden = !models.length;
  $('model').value = model ?? '';
  $('model').onchange = (e) => { location.search = `?drive=${encodeURIComponent(drive)}${e.target.value ? `&model=${e.target.value}` : ''}`; };
  return model ? (await fetch(`${base}/replay_${model}.json`)).json() : main;
}

const worstOf = (objs) => objs.reduce((a, o) => (RANK[o.level] > (a ? RANK[a.level] : 0) || (a && o.level === a.level && o.risk > a.risk) ? o : a), null);
const whereIs = (o) => {
  const side = o.cy > 1.6 ? 'left' : o.cy < -1.6 ? 'right' : '';
  const along = o.cx > 3.8 ? 'ahead' : o.cx < -1 ? 'behind' : 'beside';
  return along === 'beside' ? (side ? `on your ${side}` : 'beside you') : `${along}${side ? ` ${side}` : ''}`;
};

// cameras, speed, warning and the nearby list follow whole recorded frames
function panel(i) {
  if (i === index) return;
  index = i;
  const f = data.frames[i];
  $('scrub').value = i;
  $('time').textContent = `${f.t.toFixed(1)} s`;
  const flagged = {};                                    // camera -> strongest alert it sees
  for (const o of f.objs) if (o.level !== 'safe' && RANK[o.level] > (RANK[flagged[o.cam]] ?? 0)) flagged[o.cam] = o.level;
  for (const cam of CAMS) {
    if (!cam) continue;
    const img = $(cam[0]);
    img.src = `${base}/${data.metrics.thumbs ?? 'thumbs'}/${f.images[cam[0]]}`;
    img.parentElement.className = flagged[cam[0]] ?? '';
  }
  showZoom();
  const v = f.speed, moving = Math.abs(v) > 0.6, gear = !moving ? 'P' : v < 0 ? 'R' : 'D';
  $('speedVal').textContent = Math.round(Math.abs(v) * 3.6);
  $('egoState').textContent = !moving ? 'Stopped' : v < 0 ? 'Reversing' : 'Driving';
  document.querySelectorAll('#gears span').forEach((e) => e.classList.toggle('on', e.dataset.g === gear));
  const worst = worstOf(f.objs);
  const level = worst?.level ?? 'safe';
  $('threat').className = `banner ${level}`;
  $('threatText').textContent = TITLE[level];
  $('threatDetail').textContent = worst ? `${NAME[worst.type] ?? worst.cls} · ${worst.reason}` : 'Nothing on a collision course';
  $('count').textContent = `${f.objs.length} around you`;
  const near = [...f.objs].sort((a, b) => RANK[b.level] - RANK[a.level] || Math.hypot(a.x, a.y) - Math.hypot(b.x, b.y)).slice(0, 4);
  $('nearby').innerHTML = near.map((o) => `<li class="${o.level}"><b>${NAME[o.type] ?? 'Object'}</b><span>${whereIs(o)}</span><em>${o.speed > 0.8 ? `${Math.round(o.speed * 3.6)} km/h` : 'still'}</em><strong>${Math.round(Math.hypot(o.x, o.y))} m</strong></li>`).join('') || '<li class="empty">Nothing around you</li>';
}

// a clicked camera fills the driving view, using the full-size picture
function showZoom() {
  $('zoom').hidden = !zoomed;
  if (!zoomed) return;
  const shot = data.frames[index].images[zoomed[0]], big = $('zoom').querySelector('img');
  // the hosted site carries only the small pictures: show that one when the full-size one is not there
  big.onerror = () => { big.onerror = null; big.src = `${base}/${data.metrics.thumbs ?? 'thumbs'}/${shot}`; };
  big.src = `av2/${drive}/sensors/cameras/${shot}`;
  $('zoom').querySelector('figcaption').textContent = `${zoomed[1]} camera`;
}

// colour the timeline where the drive has warnings, so they can be jumped to
function paintMarks() {
  const n = data.frames.length, color = { safe: 'transparent', caution: 'var(--caution)', danger: 'var(--danger)' };
  const stops = data.frames.map((f, i) => `${color[worstOf(f.objs)?.level ?? 'safe']} ${(i / n) * 100}% ${((i + 1) / n) * 100}%`);
  $('marks').style.background = `linear-gradient(90deg, ${stops.join(',')})`;
}

function draw() {
  const i = Math.floor(head), n = data.frames.length;
  panel(i);
  scene3d?.update(data.frames[i], data.frames[Math.min(i + 1, n - 1)], head - i, $('truth').checked);
}

function tick(now) {
  if (!playing) return;
  requestAnimationFrame(tick);
  if (now - last < 32) return;
  head = (head + (Math.min(now - last, 200) / 100) * rate) % (data.frames.length - 1);   // recorded at 10 frames a second
  last = now;
  draw();
}

function setPlaying(on) {
  playing = on;
  $('play').classList.toggle('on', on);
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
  if (on) { last = performance.now(); requestAnimationFrame(tick); }
}

function setView(v) {
  document.querySelectorAll('#views button').forEach((b) => b.classList.toggle('on', b.dataset.view === v));
  scene3d?.setView(v);
}

function setTheme(name) {
  document.body.classList.toggle('day', name === 'day');
  $('theme').textContent = name === 'day' ? 'Night' : 'Day';
  $('wordmark').src = `brand/wordmark${name === 'day' ? '-ink' : ''}.svg`;
  scene3d?.setTheme(name);
}

$('ring').innerHTML = CAMS.map((c, i) => (c
  ? `<figure><img id="${c[0]}" alt="${c[1]} camera" title="Click to enlarge" /><figcaption>${c[1]}</figcaption></figure>`
  : `<div class="ring-gap">${i === 4 ? '<img src="brand/mark.svg" alt="" width="40" />' : ''}</div>`)).join('');
for (const cam of CAMS) if (cam) $(cam[0]).onclick = () => { zoomed = cam; showZoom(); };
$('zoom').onclick = () => { zoomed = null; showZoom(); };

try {
  data = await findReplay();
  $('scrub').max = data.frames.length - 1;
  const a = data.metrics.all_7_cameras, m = data.metrics.motion;
  $('metrics').innerHTML = [
    ['Objects found', `${a.found_pct}%`], ['Detections that are real', `${a.correct_detections_pct}%`],
    ['Distance error', `${a.median_distance_error_m} m`], ['Speed error', `${m.speed_error_ms} m/s`],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  paintMarks();
  try {
    scene3d = createScene3D($('viewport'), data.map);
    scene3d.setView('back');
  } catch (e) {
    console.error(e);
    $('views').hidden = true;                          // no WebGL: cameras and warnings still work
  }
  setTheme('day');
  $('play').onclick = () => setPlaying(!playing);
  $('scrub').oninput = (e) => { setPlaying(false); head = Number(e.target.value); draw(); };
  $('truth').onchange = draw;
  $('theme').onclick = () => { setTheme(document.body.classList.contains('day') ? 'night' : 'day'); draw(); };
  document.querySelectorAll('#views button').forEach((b) => (b.onclick = () => setView(b.dataset.view)));
  $('rate').onclick = () => { rate = RATES[(RATES.indexOf(rate) + 1) % RATES.length]; $('rate').textContent = `${rate}×`; };
  addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { zoomed = null; showZoom(); }
    if (e.key === ' ' && !e.target.closest('button, select, summary, input[type=checkbox]')) { e.preventDefault(); setPlaying(!playing); }
    const v = ['back', 'front', 'top', 'orbit'][Number(e.key) - 1];
    if (v && !e.metaKey && !e.ctrlKey) setView(v);
  });
  document.addEventListener('visibilitychange', () => document.hidden && setPlaying(false));
  draw();
} catch (e) {
  console.error(e);
  $('threatText').textContent = 'No drive prepared';
  $('threatDetail').textContent = 'Run backend/av2_360.py on an Argoverse 2 drive first.';
}
