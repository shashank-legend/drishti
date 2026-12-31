// 2D overlay: status banner, camera feed, explainable alerts, inspector, risk history, system view.
const $ = (id) => document.getElementById(id);
const LEVEL_CSS = { safe: '#3ddc84', caution: '#ffb020', danger: '#ff5c5e' };
const TITLE = { safe: 'Road clear', caution: 'Caution', danger: 'Collision risk' };
const RANK = { safe: 0, caution: 1, danger: 2 };
const HOLD_MS = 900;          // a warning stays up this long, so it can be read and doesn't flicker
const SPAN = 20;              // seconds of risk history
const STAGES = { decode: 'Decode', lanes: 'Lanes', detect: 'Detection', ego: 'Ego motion', india: 'India layer',
  'track+risk': 'Tracking and risk', encode: 'Encode' };

const esc = (v) => String(v).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const setText = (id, text) => { const el = $(id); if (el.textContent !== text) el.textContent = text; };
const bars = (rows) => rows.map(([label, frac, value]) =>
  `<span>${esc(label)}</span><div><i style="width:${Math.min(frac, 1) * 100}%"></i></div><b>${esc(value)}</b>`).join('');

export class Hud {
  constructor() {
    this.history = [];          // [t, maxRisk, level]
    this.selectedId = null;
    this.onSelect = () => {};
    this.objects = new Map();
    this.violations = new Map();
    this.alertNodes = new Map();
    this.held = { level: 'safe', until: 0, detail: '' };
    this.hoverX = null;
    $('alerts').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-id]');
      if (b) this.onSelect(Number(b.dataset.id));
    });
    $('insClose').addEventListener('click', () => this.onSelect(this.selectedId));
    $('timeline').addEventListener('pointermove', (e) => { this.hoverX = e.offsetX; this._drawTimeline(); });
    $('timeline').addEventListener('pointerleave', () => { this.hoverX = null; this._drawTimeline(); });
  }

  applyScene(s) {
    this.objects = new Map(s.objects.map((o) => [o.id, o]));
    if (this.lastT != null && s.t < this.lastT) this._reset();   // video looped or source changed
    this.lastT = s.t;

    const level = this._drawBanner(s.summary);
    $('edge').className = `edge ${level}`;
    this._drawCamera(s);
    this._drawAlerts(s.summary.alerts);
    this._drawEgo(s);
    this._drawPipeline(s);
    this._drawIndia(s);

    const maxRisk = s.objects.reduce((m, o) => Math.max(m, o.risk), 0);
    const worst = s.objects.reduce((w, o) => (RANK[o.level] > RANK[w] ? o.level : w), 'safe');
    this.history.push([s.t, maxRisk, worst]);
    while (this.history.length && s.t - this.history[0][0] > SPAN) this.history.shift();
    setText('riskNow', `Now ${(maxRisk * 100).toFixed(0)}%`);
    this._drawTimeline();
    this._drawInspector();
  }

  _reset() {
    this.history = [];
    this.violations.clear();
    this.held = { level: 'safe', until: 0, detail: '' };
  }

  _drawBanner(summary) {
    const now = performance.now();
    const top = summary.alerts[0];
    const lvl = summary.level;
    if (RANK[lvl] >= RANK[this.held.level] || now > this.held.until) {
      const who = top && top.id != null ? `${top.cls} · ` : top ? `${top.cls}: ` : '';
      // the banner is read at a glance: keep the first three facts, the alert card has the rest
      const why = top ? `${who}${top.reason.split(' · ').slice(0, 3).join(' · ')}` : '';
      this.held = { level: lvl, until: now + HOLD_MS, detail: lvl === 'safe' || !top ? 'No hazards detected' : why.replace(/^\w/, (c) => c.toUpperCase()) };
    }
    const { level, detail } = this.held;
    const el = $('threat');
    if (!el.classList.contains(level)) el.className = `banner ${level}`;
    setText('threatText', TITLE[level]);
    setText('threatDetail', detail);
    return level;
  }

  _drawCamera(s) {
    $('frame').hidden = !s.frame;
    $('noframe').hidden = !!s.frame;
    if (s.frame) $('frame').src = `data:image/jpeg;base64,${s.frame}`;
    else setText('noframe', 'Simulation: no camera feed');
  }

  /** Keyed update: rows are reused, so keyboard focus and clicks survive 20 updates a second. */
  _drawAlerts(alerts) {
    const ul = $('alerts');
    const seen = new Set();
    alerts.forEach((a, i) => {
      const key = a.id ?? `x-${a.cls}`;
      seen.add(key);
      let li = this.alertNodes.get(key);
      if (!li) {
        li = document.createElement('li');
        li.innerHTML = a.id == null ? '<div class="static"></div>' : `<button type="button" data-id="${Number(a.id)}"></button>`;
        this.alertNodes.set(key, li);
      }
      li.className = `${a.level}${a.id != null && a.id === this.selectedId ? ' sel' : ''}`;
      const name = a.id == null ? a.cls : `${a.cls} #${a.id}`;
      const html = `<span class="a-top"><b>${esc(name)}</b><span class="a-level">${a.level === 'danger' ? 'Danger' : 'Caution'}${a.id == null ? '' : ` ${(a.risk * 100).toFixed(0)}%`}</span></span><span class="a-why">${esc(a.reason)}</span>`;
      if (li.firstChild.innerHTML !== html) li.firstChild.innerHTML = html;
      if (ul.children[i] !== li) ul.insertBefore(li, ul.children[i] || null);
    });
    for (const [key, li] of this.alertNodes) if (!seen.has(key)) { li.remove(); this.alertNodes.delete(key); }
    $('noAlerts').hidden = alerts.length > 0;
  }

  _drawEgo(s) {
    const ego = s.ego;
    const yaw = ego ? ego.yaw_rate : 0;
    if (ego) {
      setText('speedVal', String(Math.round(ego.kmh)));
      const turning = Math.abs(yaw) > 0.06 ? (yaw > 0 ? 'Turning right' : 'Turning left') : 'Driving';
      setText('egoState', !ego.moving ? 'Stopped' : ego.reverse ? 'Reversing' : turning);
    }
    const gear = !ego || !ego.moving ? 'P' : ego.reverse ? 'R' : 'D';
    document.querySelectorAll('#gears span').forEach((g) => g.classList.toggle('on', g.dataset.g === gear));
    $('turnL').classList.toggle('on', yaw < -0.06);
    $('turnR').classList.toggle('on', yaw > 0.06);
    const real = !!(s.lanes && s.lanes.left && s.lanes.right);
    const virt = !real && !!(s.india && s.india.virtual_lane);
    const dep = s.lanes?.departure;
    $('autosteer').className = `lane ${dep ? 'warn' : real ? 'on' : virt ? 'virt' : 'off'}`;
    setText('autosteerText', dep ? 'Drifting' : real ? 'Lane found' : virt ? 'Virtual lane' : 'No lane');
  }

  _drawPipeline(s) {
    const t = s.timing || {};
    const total = Object.values(t).reduce((a, b) => a + b, 0);
    if (!total) {
      $('pipeBar').innerHTML = '';
      setText('pipeLegend', 'Simulation: the vision pipeline is not running.');
      setText('pipeTotal', '');
      setText('calib', 'No camera in use.');
      return;
    }
    setText('pipeTotal', `${total.toFixed(0)} ms · up to ${(1000 / total).toFixed(0)} fps`);
    const rows = Object.entries(t).sort((a, b) => b[1] - a[1]);
    const max = rows[0][1] || 1;
    $('pipeBar').innerHTML = bars(rows.map(([k, v]) => [STAGES[k] || k, v / max, `${v.toFixed(0)} ms`]));

    const per = s.perception;
    const notes = [];
    if (per) {
      notes.push(`CLIP verifier ${per.clip ? 'on' : 'off (colour cue)'}`);
      for (const [k, v] of Object.entries(per.fixes || {})) notes.push(`${v} ${k}`);
      if (per.depth) notes.push(`depth: ${per.depth.on ? `neural, ${per.depth.ms} ms` : 'geometry'}${per.depth.stereo ? ' + stereo' : ''}`);
    }
    if (s.skipped) notes.push(`skipped ${s.skipped} frame${s.skipped > 1 ? 's' : ''} to stay real-time`);
    setText('pipeLegend', notes.join(' · '));

    const c = s.camera;
    const at = `${((c.horizon_y / c.h) * 100).toFixed(1)}%`;
    const lane = s.lanes?.width ? ` Lane width ${s.lanes.width.toFixed(2)} m, offset ${s.lanes.offset >= 0 ? '+' : ''}${s.lanes.offset.toFixed(2)} m.` : '';
    setText('calib', c.calibrated
      ? `Horizon at ${at}, self-calibrated from the lane vanishing point.${lane}`
      : `Horizon at ${at} from the preset: no lane markings to calibrate from.`);
  }

  _drawIndia(s) {
    const ind = s.india;
    $('chaosCard').hidden = !ind;
    if (ind) {
      const c = ind.chaos;
      setText('chaosScore', c.score.toFixed(0));
      setText('chaosLabel', c.label);
      $('chaosBars').innerHTML = bars(Object.entries(c.components).map(([k, v]) => [k, v, (v * 100).toFixed(0)]));
      $('chaosMix').innerHTML = Object.entries(c.mix).map(([k, v]) => `<span>${esc(v)} ${esc(k)}</span>`).join('');
      const vl = ind.virtual_lane;
      setText('vlaneInfo', vl
        ? `No lane markings, so a virtual lane is planned through traffic.${vl.min_gap != null ? ` Tightest gap ${vl.min_gap.toFixed(1)} m.` : ''}`
        : 'Following the painted lane markings.');
      // session log, one entry per offending track
      for (const v of ind.violations) if (!this.violations.has(v.id)) this.violations.set(v.id, { ...v, t: s.t });
    }
    $('violCard').hidden = this.violations.size === 0;
    setText('violCount', `${this.violations.size} this session`);
    const html = [...this.violations.values()].slice(-5).reverse()
      .map((v) => `<li><b>Triple riding</b><span>${esc(v.text)} · at ${v.t.toFixed(1)} s</span></li>`).join('');
    if ($('violList').innerHTML !== html) $('violList').innerHTML = html;
  }

  select(id) {
    this.selectedId = id;
    for (const [key, li] of this.alertNodes) li.classList.toggle('sel', key === id);
    if (id != null) $('tabDrive').click();
    this._drawInspector();
  }

  _drawInspector() {
    const o = this.selectedId != null && this.objects.get(this.selectedId);
    $('inspect').hidden = !o;
    if (!o) return;
    setText('insTitle', `${o.cls} #${o.id}`);
    setText('insReason', o.reason);
    $('insBar').style.width = `${o.risk * 100}%`;
    $('insBar').style.background = LEVEL_CSS[o.level];
    const heading = o.yaw == null ? '-' : Math.abs(o.yaw) > 2.4 ? 'Oncoming' : Math.abs(o.yaw) < 0.5 ? 'Same way' : o.yaw > 0 ? 'Crossing right' : 'Crossing left';
    $('insGrid').innerHTML = [
      ['Risk', `${(o.risk * 100).toFixed(0)}%`],
      ['Time to collision', o.ttc != null ? `${o.ttc.toFixed(1)} s` : '-'],
      ['Distance', `${Math.hypot(o.x, o.z).toFixed(1)} m`],
      ['Closing speed', `${(-o.vz).toFixed(1)} m/s`],
      ['Sideways offset', `${o.x >= 0 ? '+' : ''}${o.x.toFixed(1)} m`],
      ['In our path', o.in_path ? 'Yes' : 'No'],
      ['Ground speed', o.vz_abs != null ? `${(Math.hypot(o.vx_abs, o.vz_abs) * 3.6).toFixed(0)} km/h, ${o.state}` : '-'],
      ['Heading', heading],
      ['Detector confidence', `${(o.conf * 100).toFixed(0)}%`],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('');
  }

  _drawTimeline() {
    const c = $('timeline');
    const w = c.clientWidth, h = c.clientHeight;
    const tip = $('tip');
    if (!w) return;                       // panel hidden
    const dpr = devicePixelRatio;
    c.width = w * dpr; c.height = h * dpr;
    const g = c.getContext('2d');
    g.scale(dpr, dpr);
    const Y = (r) => h - 2 - r * (h - 14);
    g.font = '11px Outfit, system-ui, sans-serif';
    for (const [r, label] of [[0, ''], [0.3, 'Caution'], [0.6, 'Danger']]) {
      g.strokeStyle = '#2b3854'; g.lineWidth = 1;
      g.beginPath(); g.moveTo(0, Math.round(Y(r)) + 0.5); g.lineTo(w, Math.round(Y(r)) + 0.5); g.stroke();
      g.fillStyle = '#9aa8c0'; g.fillText(label, 0, Y(r) - 3);
    }
    tip.hidden = true;
    if (this.history.length < 2) return;
    const t1 = this.history.at(-1)[0];
    const X = (t) => w - ((t1 - t) / SPAN) * w;
    g.lineWidth = 2; g.lineJoin = g.lineCap = 'round';
    for (let i = 1; i < this.history.length; i++) {
      const [ta, ra] = this.history[i - 1];
      const [tb, rb, lb] = this.history[i];
      g.strokeStyle = LEVEL_CSS[lb];
      g.beginPath(); g.moveTo(X(ta), Y(ra)); g.lineTo(X(tb), Y(rb)); g.stroke();
    }
    if (this.hoverX == null) return;
    const near = this.history.reduce((a, b) => (Math.abs(X(b[0]) - this.hoverX) < Math.abs(X(a[0]) - this.hoverX) ? b : a));
    const x = X(near[0]);
    g.strokeStyle = '#9aa8c0'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
    tip.hidden = false;
    tip.style.left = `${Math.max(56, Math.min(w - 56, x))}px`;
    tip.textContent = `${(near[1] * 100).toFixed(0)}% · ${(t1 - near[0]).toFixed(1)} s ago`;
  }
}
