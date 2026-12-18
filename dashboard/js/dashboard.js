/**
 * BlueScan AI – Dashboard JavaScript
 * Handles: Map, Charts, Live Data, Animations, Tab Navigation
 */

'use strict';

// ============================================================
// GLOBAL STATE
// ============================================================

const STATE = {
  hotspots: [],
  route: null,
  forecasts: {},
  selectedHotspot: null,
  activePriority: 'all',
  driftHorizon: '24h',
  layers: { hotspots: true, route: true, heatmap: false, drift: false },
};

// Synthetic demo data (replaces pipeline output when not available)
const DEMO = generateDemoData();

// ============================================================
// INIT
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
  initNavTime();
  initTabs();
  initMap();
  initRoutingMap();
  loadDashboardData();
  initCanvases();
  initCharts();
  initEventListeners();
  startLiveUpdates();
  showToast('info', '🌊 BlueScan AI initialized successfully');
});

// ============================================================
// CLOCK
// ============================================================

function initNavTime() {
  const el = document.getElementById('navTime');
  function tick() {
    el.textContent = new Date().toLocaleTimeString('en-US', { hour12: false });
  }
  tick();
  setInterval(tick, 1000);
}

// ============================================================
// TABS
// ============================================================

function initTabs() {
  document.querySelectorAll('.nav-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      const tab = document.getElementById('tab-' + btn.dataset.tab);
      if (tab) {
        tab.classList.add('active');
        if (btn.dataset.tab === 'routing' && typeof routeMap !== 'undefined') {
          setTimeout(() => routeMap.invalidateSize(), 50);
        }
      }
    });
  });
}

// ============================================================
// MAIN MAP
// ============================================================

let map, hotspotLayer, routeLayer, heatmapLayer;

function initMap() {
  map = L.map('map', { center: [14, 83], zoom: 5, zoomControl: false });

  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© OpenStreetMap',
    maxZoom: 18
  }).addTo(map);

  L.control.zoom({ position: 'bottomright' }).addTo(map);

  hotspotLayer = L.layerGroup().addTo(map);
  routeLayer   = L.layerGroup().addTo(map);
  heatmapLayer = L.layerGroup();
}

function renderHotspots(hotspots) {
  hotspotLayer.clearLayers();
  const colors = { critical: '#ff3b5c', high: '#ff8c42', medium: '#ffd166', low: '#06d6a0' };

  hotspots.forEach((hs, i) => {
    const color = colors[hs.priority] || '#aaaaaa';
    const radius = Math.max(15, hs.radius_km * 8);

    const circle = L.circleMarker([hs.lat, hs.lon], {
      radius,
      fillColor: color,
      fillOpacity: 0.25,
      color,
      weight: 1.5,
      opacity: 0.8,
    });

    // Pulsing outer ring
    const pulse = L.circleMarker([hs.lat, hs.lon], {
      radius: radius + 5,
      fillOpacity: 0,
      color,
      weight: 1,
      opacity: 0.4,
    });

    const popupContent = `
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#e8edf5;background:#0d1425;padding:10px;border-radius:6px;min-width:200px">
        <div style="color:#00d4ff;font-weight:700;margin-bottom:6px">HOTSPOT #${hs.id}</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px">
          <span style="color:#8899aa">Priority</span><span style="color:${color};text-transform:uppercase">${hs.priority}</span>
          <span style="color:#8899aa">Density</span><span>${(hs.density * 100).toFixed(1)}%</span>
          <span style="color:#8899aa">Detections</span><span>${hs.point_count}</span>
          <span style="color:#8899aa">Radius</span><span>${hs.radius_km.toFixed(1)} km</span>
          <span style="color:#8899aa">FDI Score</span><span>${hs.total_fdi.toFixed(3)}</span>
          <span style="color:#8899aa">Lat/Lon</span><span>${hs.lat.toFixed(3)}, ${hs.lon.toFixed(3)}</span>
        </div>
      </div>
    `;

    circle.bindPopup(popupContent, { maxWidth: 260 });
    pulse.addTo(hotspotLayer);
    circle.addTo(hotspotLayer);

    circle.on('click', () => selectHotspot(hs.id));
  });
}

function renderRoute(route) {
  routeLayer.clearLayers();
  if (!route || !route.waypoints || route.waypoints.length < 2) return;

  const coords = route.waypoints.map(wp => [wp.lat, wp.lon]);

  // Dashed dotted route line
  L.polyline(coords, {
    color: '#00d4ff',
    weight: 2.5,
    opacity: 0.9,
    dashArray: '8, 4',
  }).addTo(routeLayer);

  // Waypoint markers
  route.waypoints.forEach((wp, i) => {
    const isStart = i === 0;
    const marker = L.circleMarker([wp.lat, wp.lon], {
      radius: isStart ? 10 : 6,
      fillColor: isStart ? '#06d6a0' : '#00d4ff',
      fillOpacity: isStart ? 0.9 : 0.6,
      color: '#fff',
      weight: 1.5,
    });
    marker.bindTooltip(isStart ? '🚢 START' : `WP ${i} • ${wp.time_h.toFixed(1)}h`, {
      permanent: false,
      direction: 'top',
    });
    marker.addTo(routeLayer);
  });
}

// ============================================================
// ROUTING MAP (separate instance)
// ============================================================

let routeMap, routeMapLayerGroup;

function initRoutingMap() {
  routeMap = L.map('routeMap', { center: [14, 83], zoom: 5 });
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18
  }).addTo(routeMap);
  routeMapLayerGroup = L.layerGroup().addTo(routeMap);

  // Use ResizeObserver for robust map resizing when container becomes visible
  new ResizeObserver(() => {
    routeMap.invalidateSize();
  }).observe(document.getElementById('routeMap'));
}

function renderRoutingTab(hotspots, route) {
  routeMapLayerGroup.clearLayers();
  renderHotspotsOnMap(hotspots, routeMapLayerGroup);
  if (route) renderRouteOnMap(route, routeMapLayerGroup);
}

function renderHotspotsOnMap(hotspots, layerGroup) {
  const colors = { critical: '#ff3b5c', high: '#ff8c42', medium: '#ffd166', low: '#06d6a0' };
  hotspots.forEach(hs => {
    L.circleMarker([hs.lat, hs.lon], {
      radius: 8 + hs.density * 10,
      fillColor: colors[hs.priority] || '#aaa',
      fillOpacity: 0.5,
      color: colors[hs.priority] || '#aaa',
      weight: 1,
    }).addTo(layerGroup);
  });
}

function renderRouteOnMap(route, layerGroup) {
  if (!route.waypoints || route.waypoints.length < 2) return;
  const coords = route.waypoints.map(wp => [wp.lat, wp.lon]);
  L.polyline(coords, { color: '#00d4ff', weight: 3, dashArray: '8,4' }).addTo(layerGroup);
  L.circleMarker(coords[0], { radius: 10, fillColor: '#06d6a0', fillOpacity: 0.9, color: '#fff', weight: 2 }).addTo(layerGroup);
}

// ============================================================
// HOTSPOT LIST
// ============================================================

function renderHotspotList(hotspots) {
  const list = document.getElementById('hotspotList');
  document.getElementById('hotspotCount').textContent = hotspots.length;

  const filtered = STATE.activePriority === 'all'
    ? hotspots
    : hotspots.filter(h => h.priority === STATE.activePriority);

  const colors = { critical: '#ff3b5c', high: '#ff8c42', medium: '#ffd166', low: '#06d6a0' };

  list.innerHTML = '';
  if (filtered.length === 0) {
    list.innerHTML = '<div style="text-align:center;padding:20px;color:#445566;font-family:monospace;font-size:10px">No hotspots for filter</div>';
    return;
  }

  filtered.forEach(hs => {
    const item = document.createElement('div');
    item.className = `hotspot-item${STATE.selectedHotspot === hs.id ? ' selected' : ''}`;
    item.dataset.id = hs.id;
    item.innerHTML = `
      <div class="hs-priority-dot" style="background:${colors[hs.priority] || '#aaa'};color:${colors[hs.priority] || '#aaa'}"></div>
      <div class="hs-info">
        <div class="hs-id">HS-${String(hs.id).padStart(3,'0')} · ${hs.priority.toUpperCase()}</div>
        <div class="hs-density">Density: ${(hs.density * 100).toFixed(1)}%</div>
        <div class="hs-pts">${hs.point_count} detections · r=${hs.radius_km.toFixed(1)}km</div>
      </div>
    `;
    item.addEventListener('click', () => {
      selectHotspot(hs.id);
      map.setView([hs.lat, hs.lon], 8, { animate: true });
    });
    list.appendChild(item);
  });
}

function selectHotspot(id) {
  STATE.selectedHotspot = id;
  renderHotspotList(STATE.hotspots);
}

// ============================================================
// STATS CARDS
// ============================================================

function updateStats(data) {
  animateCount('statCritical', data.summary.critical_hotspots);
  animateCount('statDetections', data.summary.hotspot_count * 12);
  document.getElementById('statCoverage').textContent =
    ((data.summary.route_coverage || 0) * 100).toFixed(0) + '%';
  document.getElementById('statDebris').textContent =
    (data.summary.total_debris_est_kg / 1000).toFixed(1) + ' T';
}

function animateCount(id, target) {
  const el = document.getElementById(id);
  let current = 0;
  const step = target / 40;
  const timer = setInterval(() => {
    current = Math.min(current + step, target);
    el.textContent = Math.round(current);
    if (current >= target) clearInterval(timer);
  }, 30);
}

// ============================================================
// ROUTE METRICS PANEL
// ============================================================

function updateRouteMetrics(metrics) {
  if (!metrics) return;
  document.getElementById('mDist').textContent = `${(metrics.total_distance_km||0).toFixed(1)} km`;
  document.getElementById('mTime').textContent = `${(metrics.total_time_h||0).toFixed(1)} h`;
  document.getElementById('mFuel').textContent = `${Math.round(metrics.fuel_used_l||0)} L`;
  document.getElementById('mAlgo').textContent = (metrics.algorithm || 'genetic').toUpperCase();

  const cov = (metrics.coverage_score || 0) * 100;
  const bar = document.getElementById('mCoverageBar');
  bar.style.width = cov + '%';

  // Routing tab metrics
  document.getElementById('rWaypoints').textContent = metrics.waypoints || '—';
  document.getElementById('rDist').textContent = `${(metrics.total_distance_km||0).toFixed(1)} km`;
  document.getElementById('rTime').textContent = `${(metrics.total_time_h||0).toFixed(1)} h`;
  document.getElementById('rFuel').textContent = `${Math.round(metrics.fuel_used_l||0)} L`;
  document.getElementById('rDebris').textContent = `${Math.round(metrics.debris_collected_kg||0)} kg`;
  document.getElementById('rCoverage').textContent = `${cov.toFixed(1)}%`;
}

// ============================================================
// CANVAS: DRIFT FORECAST VISUALIZER
// ============================================================

function drawDriftCanvas(canvasId, horizon) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  ctx.clearRect(0, 0, W, H);

  // Background grid
  ctx.strokeStyle = 'rgba(0,212,255,0.07)';
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 20) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); }
  for (let y = 0; y < H; y += 20) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }

  // Generate synthetic debris concentrations
  const seed = horizon === '24h' ? 1 : horizon === '72h' ? 3 : 7;
  const centers = [
    { x: 0.3 + seed * 0.05, y: 0.4, r: 0.12 + seed * 0.02, intensity: 0.9 - seed * 0.06 },
    { x: 0.6 + seed * 0.02, y: 0.3, r: 0.09 + seed * 0.015, intensity: 0.7 - seed * 0.04 },
    { x: 0.5, y: 0.65 + seed * 0.03, r: 0.08, intensity: 0.6 },
  ];

  centers.forEach(c => {
    const cx = c.x * W;
    const cy = c.y * H;
    const r = c.r * Math.min(W, H);
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    const alpha = Math.min(0.85, c.intensity);
    grad.addColorStop(0, `rgba(255, 59, 92, ${alpha})`);
    grad.addColorStop(0.4, `rgba(255, 140, 66, ${alpha * 0.7})`);
    grad.addColorStop(0.7, `rgba(255, 209, 102, ${alpha * 0.4})`);
    grad.addColorStop(1, 'rgba(255,209,102,0)');
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
  });

  // Drift arrows
  ctx.strokeStyle = 'rgba(0,212,255,0.6)';
  ctx.lineWidth = 1.5;
  for (let x = 20; x < W; x += 30) {
    for (let y = 20; y < H; y += 30) {
      const angle = (Math.sin(x * 0.04 + seed) + Math.cos(y * 0.04)) * 0.6;
      const len = 10;
      const ex = x + Math.cos(angle) * len;
      const ey = y + Math.sin(angle) * len;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ex, ey);
      // Arrowhead
      const hx = ex - Math.cos(angle - 0.4) * 4;
      const hy = ey - Math.sin(angle - 0.4) * 4;
      ctx.moveTo(ex, ey); ctx.lineTo(hx, hy);
      ctx.stroke();
    }
  }

  // Label
  ctx.fillStyle = 'rgba(0,212,255,0.8)';
  ctx.font = '12px JetBrains Mono, monospace';
  ctx.fillText(horizon.toUpperCase() + ' FORECAST', 8, 18);
}

// ============================================================
// CANVAS: SATELLITE SEGMENTATION DEMO
// ============================================================

function drawSegCanvas() {
  const canvas = document.getElementById('segCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  // Background: deep ocean blue
  ctx.fillStyle = '#1a2d5a';
  ctx.fillRect(0, 0, W, H);

  // Water texture
  for (let i = 0; i < 50; i++) {
    ctx.fillStyle = `rgba(26,115,232,${Math.random() * 0.3})`;
    ctx.fillRect(Math.random()*W, Math.random()*H, Math.random()*60+20, Math.random()*40+10);
  }

  // Debris clusters (red)
  const debrisClusters = [
    {x: 80, y: 80, w: 60, h: 40},
    {x: 250, y: 140, w: 80, h: 30},
    {x: 150, y: 200, w: 40, h: 35},
    {x: 320, y: 80, w: 50, h: 25},
  ];
  debrisClusters.forEach(c => {
    ctx.fillStyle = 'rgba(255,59,92,0.75)';
    ctx.fillRect(c.x, c.y, c.w, c.h);

    // Scan line animation effect
    ctx.fillStyle = 'rgba(255,59,92,0.4)';
    for (let i = 0; i < 5; i++) {
      ctx.fillRect(c.x + Math.random()*c.w, c.y + Math.random()*c.h, 4, 2);
    }
  });

  // Algae patches (green)
  ctx.fillStyle = 'rgba(6,214,160,0.5)';
  ctx.beginPath(); ctx.ellipse(340, 220, 50, 30, 0.4, 0, Math.PI*2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(50, 240, 30, 18, 0, 0, Math.PI*2); ctx.fill();

  // Sea foam (yellow)
  for (let i = 0; i < 15; i++) {
    ctx.fillStyle = 'rgba(255,209,102,0.5)';
    ctx.beginPath();
    ctx.arc(30 + i * 25, 100 + Math.sin(i)*20, 5 + Math.random()*5, 0, Math.PI*2);
    ctx.fill();
  }

  // Land strip
  ctx.fillStyle = 'rgba(139,105,20,0.7)';
  ctx.fillRect(0, 250, 60, 50);
  ctx.fillRect(350, 260, 50, 40);

  // Grid overlay
  ctx.strokeStyle = 'rgba(0,212,255,0.12)';
  ctx.lineWidth = 0.5;
  for (let x = 0; x < W; x += 20) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); }
  for (let y = 0; y < H; y += 20) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }

  // Scan sweep line
  ctx.strokeStyle = 'rgba(0,212,255,0.3)';
  ctx.lineWidth = 1.5;
  const scanY = (Date.now() / 40) % H;
  ctx.beginPath(); ctx.moveTo(0, scanY); ctx.lineTo(W, scanY); ctx.stroke();
}


function drawDroneCanvas() {
  const canvas = document.getElementById('droneCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  // Background: dark teal water
  ctx.fillStyle = '#0a2040';
  ctx.fillRect(0, 0, W, H);

  // Water surface waves
  ctx.strokeStyle = 'rgba(0,212,255,0.15)';
  ctx.lineWidth = 1;
  for (let y = 0; y < H; y += 12) {
    ctx.beginPath();
    for (let x = 0; x < W; x += 2) {
      ctx.lineTo(x, y + Math.sin((x + y) * 0.1) * 3);
    }
    ctx.stroke();
  }

  // Detection boxes
  const detections = [
    { x: 60, y: 50,  w: 60, h: 45, cls: 'Plastic Bottle', conf: 0.94, color: '#ff3b5c' },
    { x: 200, y: 80, w: 80, h: 40, cls: 'Fishing Net',    conf: 0.87, color: '#1a73e8' },
    { x: 80, y: 160, w: 50, h: 55, cls: 'Plastic Bag',    conf: 0.91, color: '#ffd166' },
    { x: 280, y: 150,w: 70, h: 40, cls: 'Mixed Waste',    conf: 0.78, color: '#ff8c42' },
    { x: 160, y: 210,w: 45, h: 35, cls: 'Rope',           conf: 0.82, color: '#8b5cf6' },
  ];

  detections.forEach(d => {
    // Bounding box
    ctx.strokeStyle = d.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(d.x, d.y, d.w, d.h);

    // Corner marks
    const cornerLen = 8;
    ctx.lineWidth = 3;
    [[d.x,d.y,1,1],[d.x+d.w,d.y,-1,1],[d.x,d.y+d.h,1,-1],[d.x+d.w,d.y+d.h,-1,-1]].forEach(([cx,cy,sx,sy]) => {
      ctx.beginPath(); ctx.moveTo(cx+sx*cornerLen,cy); ctx.lineTo(cx,cy); ctx.lineTo(cx,cy+sy*cornerLen); ctx.stroke();
    });

    // Label
    ctx.fillStyle = d.color;
    ctx.fillRect(d.x, d.y - 16, d.cls.length * 6 + 45, 16);
    ctx.fillStyle = '#000';
    ctx.font = 'bold 9px JetBrains Mono, monospace';
    ctx.fillText(`${d.cls} ${(d.conf*100).toFixed(0)}%`, d.x + 3, d.y - 4);
  });

  // Confidence overlay
  ctx.fillStyle = 'rgba(0,0,0,0.5)';
  ctx.fillRect(W - 110, H - 30, 110, 30);
  ctx.fillStyle = '#00d4ff';
  ctx.font = '9px JetBrains Mono, monospace';
  ctx.fillText(`${detections.length} detections`, W - 107, H - 14);
}

// ============================================================
// CANVAS: FDI MAP
// ============================================================

function drawFDICanvas() {
  const canvas = document.getElementById('fdiCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  ctx.fillStyle = '#060912';
  ctx.fillRect(0, 0, W, H);

  // Render FDI heatmap
  for (let x = 0; x < W; x += 3) {
    for (let y = 0; y < H; y += 3) {
      const fdi = Math.max(0, Math.sin(x * 0.05) * Math.cos(y * 0.04) * 0.5 + 0.1 +
                  Math.exp(-((x-100)**2/2000+(y-80)**2/1500)) * 0.4);
      const t = Math.min(1, fdi / 0.15);
      const r = Math.round(26 + t * 229);
      const g = Math.round(115 + t * (59 - 115));
      const b = Math.round(232 + t * (92 - 232));
      ctx.fillStyle = `rgba(${r},${g},${b},0.9)`;
      ctx.fillRect(x, y, 3, 3);
    }
  }

  // FDI labels
  ctx.fillStyle = 'rgba(0,212,255,0.8)';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.fillText('FDI Map – Bay of Bengal', 6, 16);
}

// ============================================================
// CANVAS: DRIFT (PREDICTION TAB)
// ============================================================

function drawDriftForecastCanvas() {
  const canvas = document.getElementById('driftForecastCanvas');
  if (!canvas) return;
  drawDriftCanvas('driftForecastCanvas', STATE.driftHorizon);
}

// ============================================================
// CHARTS (ANALYTICS TAB)
// ============================================================

function initCharts() {
  drawTrendChart();
  drawPerfChart();
  drawClassChart();
  drawRMSEChart();
}

function drawTrendChart() {
  const canvas = document.getElementById('trendChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const data = Array.from({length: 30}, (_, i) => 20 + Math.random() * 40 + i * 1.5);
  drawLineChart(ctx, W, H, data, '#00d4ff', 'Detections/Day');
}

function drawPerfChart() {
  const canvas = document.getElementById('perfChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const metrics = ['mIoU', 'F1', 'mAP50', 'Prec.', 'Recall'];
  const values  = [0.78, 0.83, 0.81, 0.86, 0.79];
  drawBarChart(ctx, W, H, metrics, values, '#06d6a0');
}

function drawClassChart() {
  const canvas = document.getElementById('classChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const classes = ['Plastic', 'Net', 'Bag', 'Rope', 'Wood', 'Foam'];
  const values  = [38, 22, 18, 10, 7, 5];
  const colors  = ['#ff3b5c', '#1a73e8', '#ffd166', '#8b5cf6', '#06d6a0', '#aaaaaa'];
  drawDonutChart(ctx, W, H, classes, values, colors);
}

function drawRMSEChart() {
  const canvas = document.getElementById('rmseChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const epochs = Array.from({length: 20}, (_, i) => i + 1);
  const rmse   = epochs.map(e => Math.max(2, 12 - e * 0.5 + Math.random() * 0.8));
  drawLineChart(ctx, W, H, rmse, '#ffd166', 'RMSE (km)');
}

function drawLineChart(ctx, W, H, data, color, label) {
  const pad = { t: 25, r: 15, b: 35, l: 40 };
  const cW = W - pad.l - pad.r;
  const cH = H - pad.t - pad.b;
  const max = Math.max(...data) * 1.1;
  const min = Math.min(...data) * 0.9;

  ctx.fillStyle = 'rgba(0,0,0,0.3)';
  ctx.fillRect(0, 0, W, H);

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + cH - (i / 4) * cH;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = '#445566';
    ctx.font = '9px monospace';
    ctx.fillText(((min + (max-min)/4*i)).toFixed(1), 2, y + 3);
  }

  // Line with gradient fill
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + cH);
  grad.addColorStop(0, color + '55');
  grad.addColorStop(1, color + '00');

  ctx.beginPath();
  data.forEach((d, i) => {
    const x = pad.l + (i / (data.length - 1)) * cW;
    const y = pad.t + cH - ((d - min) / (max - min)) * cH;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  // Fill
  const lastX = pad.l + cW;
  ctx.lineTo(lastX, pad.t + cH);
  ctx.lineTo(pad.l, pad.t + cH);
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  data.forEach((d, i) => {
    const x = pad.l + (i / (data.length - 1)) * cW;
    const y = pad.t + cH - ((d - min) / (max - min)) * cH;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Label
  ctx.fillStyle = color;
  ctx.font = 'bold 10px monospace';
  ctx.fillText(label, pad.l, pad.t - 5);
}

function drawBarChart(ctx, W, H, labels, values, color) {
  const pad = { t: 25, r: 15, b: 40, l: 50 };
  const cW = W - pad.l - pad.r;
  const cH = H - pad.t - pad.b;
  const max = 1.0;
  const n = labels.length;
  const barW = (cW / n) * 0.6;
  const gap   = (cW / n) * 0.4;

  ctx.fillStyle = 'rgba(0,0,0,0.3)';
  ctx.fillRect(0, 0, W, H);

  // Target line at 0.8
  const target = 0.8;
  const targetY = pad.t + cH - (target / max) * cH;
  ctx.strokeStyle = 'rgba(255,209,102,0.4)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(pad.l, targetY); ctx.lineTo(W - pad.r, targetY); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#ffd16688';
  ctx.font = '8px monospace';
  ctx.fillText('Target 0.80', pad.l + 2, targetY - 3);

  values.forEach((v, i) => {
    const x = pad.l + i * (cW / n) + gap / 2;
    const bH = (v / max) * cH;
    const y = pad.t + cH - bH;

    const grad = ctx.createLinearGradient(0, y, 0, y + bH);
    grad.addColorStop(0, color);
    grad.addColorStop(1, color + '55');

    ctx.fillStyle = grad;
    ctx.fillRect(x, y, barW, bH);

    ctx.fillStyle = '#e8edf5';
    ctx.font = 'bold 9px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(v.toFixed(2), x + barW / 2, y - 4);

    ctx.fillStyle = '#8899aa';
    ctx.font = '9px monospace';
    ctx.fillText(labels[i], x + barW / 2, H - 8);
  });
  ctx.textAlign = 'left';
}

function drawDonutChart(ctx, W, H, labels, values, colors) {
  const total = values.reduce((a,b) => a+b, 0);
  const cx = W / 2, cy = H / 2 - 10;
  const r = Math.min(cx, cy) - 20;
  let startAngle = -Math.PI / 2;

  ctx.fillStyle = 'rgba(0,0,0,0.3)';
  ctx.fillRect(0, 0, W, H);

  values.forEach((v, i) => {
    const sweep = (v / total) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, startAngle, startAngle + sweep);
    ctx.closePath();
    ctx.fillStyle = colors[i];
    ctx.fill();
    ctx.strokeStyle = '#060912';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Label
    const midAngle = startAngle + sweep / 2;
    const tx = cx + Math.cos(midAngle) * (r * 0.65);
    const ty = cy + Math.sin(midAngle) * (r * 0.65);
    if (v / total > 0.06) {
      ctx.fillStyle = '#000';
      ctx.font = 'bold 9px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(v + '%', tx, ty);
    }
    startAngle += sweep;
  });

  // Inner white hole
  ctx.beginPath();
  ctx.arc(cx, cy, r * 0.45, 0, Math.PI * 2);
  ctx.fillStyle = '#0a0e1a';
  ctx.fill();
  ctx.fillStyle = '#00d4ff';
  ctx.font = 'bold 10px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('CLASS', cx, cy - 5);
  ctx.fillText('DIST.', cx, cy + 9);
  ctx.textAlign = 'left';

  // Legend
  let legendX = 5;
  labels.forEach((l, i) => {
    ctx.fillStyle = colors[i];
    ctx.fillRect(legendX, H - 15, 8, 8);
    ctx.fillStyle = '#8899aa';
    ctx.font = '8px monospace';
    ctx.fillText(l, legendX + 10, H - 7);
    legendX += l.length * 5 + 18;
  });
}

// ============================================================
// DATA LOADING
// ============================================================

async function loadDashboardData() {
  let data = DEMO;

  try {
    const resp = await fetch('data/pipeline_output.json');
    if (resp.ok) {
      const rawData = await resp.json();
      
      // Map pipeline_output.json structure to dashboard expectations
      const mappedHotspots = [];
      if (Array.isArray(rawData.hotspots) && rawData.hotspots.length > 0) {
         rawData.hotspots.forEach(h => {
           mappedHotspots.push({
             id: h.id,
             lat: h.lat,
             lon: h.lon,
             priority: h.priority || 'low',
             density: h.density || 0,
             point_count: h.point_count || 0,
             radius_km: h.radius_km || 2.0,
             total_fdi: h.total_fdi || 0
           });
         });
         mappedHotspots.sort((a, b) => b.density - a.density);
      }
      
      const mappedRoute = { waypoints: [] };
      if (rawData.route && Array.isArray(rawData.route.waypoints) && rawData.route.waypoints.length > 0) {
          mappedRoute.waypoints = rawData.route.waypoints.map((wp) => ({
              lat: wp.lat, lon: wp.lon, time_h: wp.time_h || 0, fuel_l: wp.fuel_l || 5000, debris_kg: wp.debris_kg || 0
          }));
          const m = rawData.route.metrics || {};
          mappedRoute.metrics = {
              total_distance_km: m.total_distance_km || rawData.summary?.route_distance_km || 0,
              total_time_h: m.total_time_h || 0,
              fuel_used_l: m.fuel_used_l || 0,
              coverage_score: m.coverage_score || rawData.summary?.route_coverage || 0,
              waypoints: mappedRoute.waypoints.length,
              debris_collected_kg: m.debris_collected_kg || rawData.summary?.total_debris_est_kg || 0,
              algorithm: m.algorithm || 'genetic'
          };
      }
      
      const mappedSummary = {
          hotspot_count: rawData.summary?.hotspot_count ?? mappedHotspots.length,
          critical_hotspots: rawData.summary?.critical_hotspots ?? 0,
          total_debris_est_kg: rawData.summary?.total_debris_est_kg ?? 0,
          route_distance_km: rawData.summary?.route_distance_km ?? 0,
          route_coverage: rawData.summary?.route_coverage ?? 0
      };

      if (mappedHotspots.length > 0 || mappedRoute.waypoints.length > 0) {
        data = {
            hotspots: mappedHotspots,
            route: mappedRoute,
            forecasts: rawData.forecasts || {},
            summary: mappedSummary
        };
        showToast('success', `✅ Pipeline data loaded — ${mappedHotspots.length} hotspots, ${mappedRoute.waypoints.length} waypoints`);
      } else {
        showToast('info', '📊 Pipeline output empty — using demo data');
        data = DEMO;
      }
    }
  } catch (e) {
    showToast('info', '📊 Using demo data (no pipeline output found)');
    data = DEMO;
  }

  STATE.hotspots = data.hotspots || [];
  STATE.route = data.route || null;
  STATE.forecasts = data.forecasts || {};

  updateStats(data);
  renderHotspots(STATE.hotspots);
  renderHotspotList(STATE.hotspots);
  if (STATE.route) {
    renderRoute(STATE.route);
    renderRoutingTab(STATE.hotspots, STATE.route);
    updateRouteMetrics(data.route?.metrics || data.summary || {});
  }

  addLog('ok', 'Dashboard data loaded successfully');
}

// ============================================================
// SYNTHETIC DEMO DATA
// ============================================================

function generateDemoData() {
  const priorities = ['critical', 'critical', 'high', 'high', 'high', 'medium', 'medium', 'low', 'low', 'low'];
  const hotspots = Array.from({length: 12}, (_, i) => {
    const p = priorities[i] || 'low';
    const density = p === 'critical' ? 0.7 + Math.random() * 0.3 :
                    p === 'high'     ? 0.4 + Math.random() * 0.3 :
                    p === 'medium'   ? 0.2 + Math.random() * 0.2 :
                                       0.05 + Math.random() * 0.15;
    return {
      id: i,
      lat: 8.5 + Math.random() * 12,
      lon: 79.5 + Math.random() * 11,
      priority: p,
      density,
      point_count: Math.round(density * 120 + 10),
      radius_km: 1.5 + Math.random() * 6,
      total_fdi: density * 0.12,
    };
  });

  const sorted_hs = hotspots.sort((a, b) => b.density - a.density);

  const waypoints = [
    { lat: sorted_hs[0].lat, lon: sorted_hs[0].lon, time_h: 0, fuel_l: 5000, debris_kg: 0 },
    ...sorted_hs.slice(1, 7).map((hs, i) => ({
      lat: hs.lat, lon: hs.lon,
      time_h: (i + 1) * 1.8,
      fuel_l: 5000 - (i + 1) * 400,
      debris_kg: hs.point_count * 2.5,
    }))
  ];

  const totalDebris = waypoints.slice(1).reduce((s, w) => s + w.debris_kg, 0);

  return {
    hotspots: sorted_hs,
    route: { waypoints },
    forecasts: { '24h': { hours: 24 }, '72h': { hours: 72 }, '7d': { hours: 168 } },
    summary: {
      hotspot_count: hotspots.length,
      critical_hotspots: hotspots.filter(h => h.priority === 'critical').length,
      total_debris_est_kg: hotspots.reduce((s, h) => s + h.point_count * 2.5, 0),
      route_distance_km: 142.3,
      route_coverage: 0.72,
    },
  };
}

// ============================================================
// EVENT LISTENERS
// ============================================================

function initEventListeners() {
  // Hotspot priority filters
  document.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.activePriority = btn.dataset.priority;
      renderHotspotList(STATE.hotspots);
    });
  });

  // Map control buttons
  document.getElementById('btnHotspots')?.addEventListener('click', (e) => {
    STATE.layers.hotspots = !STATE.layers.hotspots;
    e.currentTarget.classList.toggle('active');
    STATE.layers.hotspots ? hotspotLayer.addTo(map) : hotspotLayer.remove();
  });
  document.getElementById('btnRoute')?.addEventListener('click', (e) => {
    STATE.layers.route = !STATE.layers.route;
    e.currentTarget.classList.toggle('active');
    STATE.layers.route ? routeLayer.addTo(map) : routeLayer.remove();
  });

  // Drift horizon tabs
  document.querySelectorAll('.fc-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      btn.closest('.forecast-tabs')?.querySelectorAll('.fc-tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      STATE.driftHorizon = btn.dataset.h;
      document.getElementById('forecastHorizonLabel').textContent =
        STATE.driftHorizon === '24h' ? '24-Hour Forecast' :
        STATE.driftHorizon === '72h' ? '72-Hour Forecast' : '7-Day Forecast';
      drawDriftCanvas('driftCanvas', STATE.driftHorizon);
      drawDriftForecastCanvas();
    });
  });

  // Pipeline run button
  document.getElementById('btnRunPipeline')?.addEventListener('click', runPipelineSimulation);

  // Route re-optimize
  document.getElementById('btnReoptimize')?.addEventListener('click', simulateReoptimize);
}

function runPipelineSimulation() {
  const steps = [
    { delay: 0,    level: 'info', msg: 'Pipeline triggered by user' },
    { delay: 600,  level: 'info', msg: 'Loading Sentinel-2 scenes from AOI...' },
    { delay: 1200, level: 'ok',   msg: '3 scenes loaded and preprocessed' },
    { delay: 1800, level: 'info', msg: 'Running DeepLabV3+ segmentation...' },
    { delay: 2600, level: 'ok',   msg: 'Segmentation complete → 4,821 debris pixels' },
    { delay: 3200, level: 'info', msg: 'Running YOLOv8 drone detection...' },
    { delay: 4000, level: 'ok',   msg: '127 debris objects detected in drone imagery' },
    { delay: 4600, level: 'info', msg: 'DBSCAN hotspot clustering...' },
    { delay: 5200, level: 'ok',   msg: '12 hotspots identified (2 critical, 4 high)' },
    { delay: 5800, level: 'info', msg: 'ConvLSTM drift forecast (24h/72h/7d)...' },
    { delay: 6600, level: 'ok',   msg: 'Drift forecast complete. RMSE: 4.2 km' },
    { delay: 7200, level: 'info', msg: 'Genetic Algorithm route optimization...' },
    { delay: 8400, level: 'ok',   msg: 'Route optimized: 142km, 74% coverage' },
    { delay: 9000, level: 'ok',   msg: '✅ Pipeline complete in 9.0s' },
  ];

  steps.forEach(s => setTimeout(() => addLog(s.level, s.msg), s.delay));
  showToast('info', '▶ Pipeline started');
}

function simulateReoptimize() {
  const algo = document.getElementById('algoSelect').value;
  showToast('info', `Running ${algo} optimizer...`);
  setTimeout(() => {
    const cov = algo === 'genetic' ? 74 : 68;
    document.getElementById('rCoverage').textContent = cov + '.0%';
    document.getElementById('rDist').textContent = algo === 'genetic' ? '142.3 km' : '118.7 km';
    document.getElementById('rTime').textContent = algo === 'genetic' ? '11.9 h' : '9.9 h';
    showToast('success', `✅ Route optimized (${algo}): ${cov}% coverage`);
  }, 1500);
}

// ============================================================
// LOG TERMINAL
// ============================================================

function addLog(level, msg) {
  const terminal = document.getElementById('logTerminal');
  if (!terminal) return;
  const time = new Date().toLocaleTimeString('en-US', { hour12: false });
  const line = document.createElement('div');
  line.className = 'log-line';
  line.innerHTML = `<span class="log-ts">${time}</span><span class="log-level ${level}">${level.toUpperCase().padEnd(4,' ')}</span><span class="log-msg">${msg}</span>`;
  terminal.appendChild(line);
  terminal.scrollTop = terminal.scrollHeight;
}

// ============================================================
// TOAST NOTIFICATIONS
// ============================================================

function showToast(type, msg) {
  const container = document.getElementById('toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  const icons = { success: '✅', warning: '⚠️', error: '❌', info: 'ℹ️' };
  toast.innerHTML = `<span>${icons[type]||'ℹ️'}</span><span>${msg}</span>`;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 4200);
}

// ============================================================
// CANVAS ANIMATIONS (Live Updates)
// ============================================================

function initCanvases() {
  drawSegCanvas();
  drawDroneCanvas();
  drawFDICanvas();
  drawDriftCanvas('driftCanvas', '24h');
  drawDriftForecastCanvas();
}

function startLiveUpdates() {
  setInterval(() => {
    drawSegCanvas();
    drawDriftCanvas('driftCanvas', STATE.driftHorizon);
    drawDriftForecastCanvas();
  }, 3000);

  setInterval(() => {
    drawDroneCanvas();
  }, 2000);
}
