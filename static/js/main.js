// Stability-vs-hand-motion scatter (data: Table 2 of the paper) and BibTeX copy.
(function () {
  const DATA = [
    { name: 'CADENCE refiner', kind: 'ours', jitter: 1.286, peakA: 0.98, peakR: 0.90, pa: 10.28 },
    { name: 'Single-rate refiner', kind: 'other', jitter: 1.497, peakA: 0.50, peakR: 0.62, pa: 10.35 },
    { name: 'Gaussian', kind: 'other', jitter: 1.426, peakA: 0.49, peakR: 0.62, pa: 10.32 },
    { name: 'SmoothNet-WB', kind: 'other', jitter: 1.590, peakA: 0.35, peakR: 0.81, pa: 10.13 },
    { name: 'One-Euro', kind: 'other', jitter: 1.894, peakA: 0.66, peakR: 0.83, pa: 9.17 },
    { name: 'Moving average', kind: 'other', jitter: 2.221, peakA: 0.58, peakR: 0.78, pa: 10.46 },
    { name: 'Savitzky–Golay', kind: 'other', jitter: 3.250, peakA: 0.76, peakR: 0.83, pa: 10.66 },
    { name: 'Per-frame input', kind: 'ref', jitter: 8.021, peakA: 1.18, peakR: 0.93, pa: 10.72 },
  ];
  // Hand-placed label offsets so nearby points do not collide.
  const LABEL = {
    'CADENCE refiner': [12, -10, 'start'],
    'Single-rate refiner': [12, 0, 'start'],
    'Gaussian': [-6, 20, 'end'],
    'SmoothNet-WB': [12, 5, 'start'],
    'One-Euro': [12, -8, 'start'],
    'Moving average': [12, 5, 'start'],
    'Savitzky–Golay': [12, 5, 'start'],
    'Per-frame input': [-12, 5, 'end'],
  };

  const root = document.getElementById('tradeoff');
  if (!root) return;
  const svg = root.querySelector('svg');
  const tip = root.querySelector('.tooltip');
  const NS = 'http://www.w3.org/2000/svg';
  const W = 720, H = 400, M = { l: 62, r: 24, t: 18, b: 56 };
  const xMin = 1, xMax = 10, yMin = 0.2, yMax = 1.3;
  const x = v => M.l + (Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin)) * (W - M.l - M.r);
  const y = v => H - M.b - (v - yMin) / (yMax - yMin) * (H - M.t - M.b);

  function el(tag, attrs, parent, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    (parent || svg).appendChild(n);
    return n;
  }

  // grid + ticks
  const grid = el('g', { class: 'grid' });
  const axis = el('g', { class: 'axis' });
  [1, 1.5, 2, 3, 5, 8].forEach(t => {
    el('line', { x1: x(t), x2: x(t), y1: M.t, y2: H - M.b }, grid);
    el('text', { x: x(t), y: H - M.b + 20, 'text-anchor': 'middle' }, axis, t);
  });
  [0.2, 0.4, 0.6, 0.8, 1.0, 1.2].forEach(t => {
    el('line', { x1: M.l, x2: W - M.r, y1: y(t), y2: y(t) }, grid);
    el('text', { x: M.l - 10, y: y(t) + 4, 'text-anchor': 'end' }, axis, t.toFixed(1));
  });
  el('line', { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }, axis);
  el('text', { class: 'axis-title', x: (M.l + W - M.r) / 2, y: H - 12, 'text-anchor': 'middle' }, svg,
    'Hand jitter (mm per frame step, log scale), lower is smoother');
  el('text', { class: 'axis-title', transform: `translate(16 ${(M.t + H - M.b) / 2}) rotate(-90)`, 'text-anchor': 'middle' }, svg,
    'Peak-A (hand-speed peak kept)');

  // reference: matching peak size
  el('line', { class: 'ref-line', x1: M.l, x2: W - M.r, y1: y(1), y2: y(1) });
  el('text', { class: 'ref-label', x: W - M.r - 4, y: y(1) - 6, 'text-anchor': 'end' }, svg, 'matches reference peak');
  el('text', { class: 'better', x: M.l + 6, y: M.t + 12 }, svg, '↖ smoother and keeps the strokes');

  // points (ours drawn last so it sits on top)
  const order = DATA.filter(d => d.kind !== 'ours').concat(DATA.filter(d => d.kind === 'ours'));
  order.forEach(d => {
    const g = el('g', { tabindex: 0, role: 'button', 'aria-label': `${d.name}: jitter ${d.jitter.toFixed(2)}, Peak-A ${d.peakA.toFixed(2)}` });
    const cx = x(d.jitter), cy = y(d.peakA);
    el('circle', { class: `pt ${d.kind}`, cx, cy, r: d.kind === 'ours' ? 7 : 5.5 }, g);
    const [dx, dy, anchor] = LABEL[d.name];
    el('text', { class: `lbl ${d.kind === 'ours' ? 'ours' : ''}`, x: cx + dx, y: cy + dy, 'text-anchor': anchor }, g, d.name);
    el('circle', { class: 'hit', cx, cy, r: 16 }, g);
    const show = () => {
      svg.querySelectorAll('g.active').forEach(n => n.classList.remove('active'));
      g.classList.add('active');
      tip.innerHTML = `<b>${d.name}</b>` +
        `<div class="row"><span>Jitter</span><span>${d.jitter.toFixed(2)}</span></div>` +
        `<div class="row"><span>Peak-A</span><span>${d.peakA.toFixed(2)}</span></div>` +
        `<div class="row"><span>Peak-R</span><span>${d.peakR.toFixed(2)}</span></div>` +
        `<div class="row"><span>PA-MPJPE</span><span>${d.pa.toFixed(2)} mm</span></div>`;
      tip.hidden = false;
      const box = svg.getBoundingClientRect(), rb = root.getBoundingClientRect();
      const sx = box.width / W, sy = box.height / H;
      let left = box.left - rb.left + cx * sx + 14;
      let top = box.top - rb.top + cy * sy - 20;
      const tw = tip.offsetWidth;
      if (left + tw > rb.width - 8) left = box.left - rb.left + cx * sx - tw - 14;
      tip.style.left = Math.max(8, left) + 'px';
      tip.style.top = Math.max(8, top) + 'px';
    };
    const hide = () => { g.classList.remove('active'); tip.hidden = true; };
    g.addEventListener('mouseenter', show);
    g.addEventListener('focus', show);
    g.addEventListener('mouseleave', hide);
    g.addEventListener('blur', hide);
    g.addEventListener('touchstart', show, { passive: true });
  });

  // BibTeX copy
  document.querySelectorAll('button.copy').forEach(b => {
    b.addEventListener('click', async () => {
      const text = document.getElementById(b.dataset.target).textContent;
      try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; }
      catch (e) { b.textContent = 'Select & copy'; }
      setTimeout(() => { b.textContent = 'Copy'; }, 1600);
    });
  });
})();
