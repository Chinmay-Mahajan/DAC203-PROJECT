/**
 * Interactive Simulation & Telemetry Engine for Adaptive MOA* Web Demo
 * Location: WORLD_MODEL_INTEGRATION/WEB_DEMO/static/app.js
 * Features:
 * 1. 60 FPS Hardware Offscreen-Cached Canvas Renderer.
 * 2. Dedicated Dual Architecture Telemetry Inspector (World Model & PPO RL Controller).
 * 3. Multi-Policy Side-by-Side Comparative Racing.
 * 4. User-Selectable In-Distribution & Unseen Zero-Shot Weight Drifts.
 * 100% Vanilla JavaScript - Zero external libraries or CDN dependencies.
 */

(function () {
  'use strict';

  // Core State
  let db = null;
  let currentMapKey = 'all_terrains';
  let currentDriftKey = 'periodic_16';
  let currentModelKey = 'adaptive';
  let isRaceMode = false;

  // Custom Dimensions State
  let isCustomGrid = false;
  let customGridData = null;
  let currentCustomW = 60;
  let currentCustomH = 60;

  // Playback State
  let currentStep = 0;
  let maxSteps = 0;
  let isPlaying = false;
  let animFrameId = null;
  let lastFrameTime = 0;
  let playbackSpeed = 30; // ms per step (default 2x)
  let lastKnownGear = 0;
  let hoveredCell = null;
  let lastTelemetryStep = -1;

  // Offscreen Pre-rendered Caches (60 FPS GPU Blit)
  const terrainCanvas = document.createElement('canvas');
  const terrainCtx = terrainCanvas.getContext('2d');
  let currentWallSet = new Set();

  const simplexBaseCanvas = document.createElement('canvas');
  const simplexBaseCtx = simplexBaseCanvas.getContext('2d');
  let isSimplexBaseReady = false;

  const leaderRowElements = {};

  // Web Audio State
  let audioCtx = null;
  let isAudioEnabled = false;

  // DOM Elements - Simulator
  const canvas = document.getElementById('gridCanvas');
  const ctx = canvas.getContext('2d');
  const cellTooltip = document.getElementById('cellTooltip');
  const mapSelect = document.getElementById('mapSelect');
  const driftSelect = document.getElementById('driftSelect');
  const modelSelect = document.getElementById('modelSelect');
  const dimSelect = document.getElementById('dimSelect');
  const customDimGroup = document.getElementById('customDimGroup');
  const customW = document.getElementById('customW');
  const customH = document.getElementById('customH');
  const btnApplyCustomDim = document.getElementById('btnApplyCustomDim');

  const btnPlay = document.getElementById('btnPlay');
  const btnPrev = document.getElementById('btnPrev');
  const btnNext = document.getElementById('btnNext');
  const btnReset = document.getElementById('btnReset');
  const btnAudio = document.getElementById('btnAudio');
  const stepScrubber = document.getElementById('stepScrubber');
  const stepLabel = document.getElementById('stepLabel');
  const speedSelect = document.getElementById('speedSelect');

  // DOM Elements - Operating Modes
  const btnModeReplay = document.getElementById('btnModeReplay');
  const btnModeLive = document.getElementById('btnModeLive');
  const liveBadge = document.getElementById('liveBadge');
  const driftLabel = document.getElementById('driftLabel');

  // DOM Elements - Live Weight Controller
  const liveWeightPanel = document.getElementById('liveWeightPanel');
  const sliderWeightTime = document.getElementById('sliderWeightTime');
  const sliderWeightEnergy = document.getElementById('sliderWeightEnergy');
  const sliderWeightRisk = document.getElementById('sliderWeightRisk');
  const valWeightTime = document.getElementById('valWeightTime');
  const valWeightEnergy = document.getElementById('valWeightEnergy');
  const valWeightRisk = document.getElementById('valWeightRisk');

  // DOM Elements - Map Builder & Shapes
  const btnToolDrawWall = document.getElementById('btnToolDrawWall');
  const btnToolEraseWall = document.getElementById('btnToolEraseWall');
  const btnToolSetStart = document.getElementById('btnToolSetStart');
  const btnToolSetGoal = document.getElementById('btnToolSetGoal');
  const btnStampMiniUTrap = document.getElementById('btnStampMiniUTrap');
  const btnStampVWedge = document.getElementById('btnStampVWedge');
  const btnStampBaffle = document.getElementById('btnStampBaffle');
  const btnStampGateway = document.getElementById('btnStampGateway');
  const btnClearWalls = document.getElementById('btnClearWalls');
  const btnResetBiomes = document.getElementById('btnResetBiomes');

  // DOM Elements - Live Playback Bar
  const replayControlsGroup = document.getElementById('replayControlsGroup');
  const liveControlsGroup = document.getElementById('liveControlsGroup');
  const btnLiveStep = document.getElementById('btnLiveStep');
  const btnLiveRun = document.getElementById('btnLiveRun');
  const btnLivePause = document.getElementById('btnLivePause');
  const btnLiveSimAll = document.getElementById('btnLiveSimAll');
  const btnLiveReset = document.getElementById('btnLiveReset');

  // Live Online Inference State
  let operatingMode = 'replay'; // 'replay' | 'live'
  let activeTool = 'draw_wall';
  let isMouseDownOnCanvas = false;
  let liveWeights = [0.333, 0.333, 0.334];
  let livePos = null;
  let liveTrace = [];
  let liveStepNum = 0;
  let liveExpansions = 0;
  let isLiveRunning = false;
  let isLiveStepping = false;
  let liveIntervalTimer = null;
  let stagnantSteps = 0;
  let bestDist = Infinity;
  let wLastDeep = [0.333, 0.333, 0.334];
  let stepsSinceDeep = 0;
  let lastExpansions = 0;
  let liveTelemetry = null;

  // DOM Elements - Telemetry HUD
  const hudDims = document.getElementById('hudDims');
  const hudGearVal = document.getElementById('hudGearVal');
  const hudGearStatus = document.getElementById('hudGearStatus');
  const gearSlot0 = document.getElementById('gearSlot0');
  const gearSlot4 = document.getElementById('gearSlot4');
  const gearSlot8 = document.getElementById('gearSlot8');
  const hudExpansions = document.getElementById('hudExpansions');
  const hudSavings = document.getElementById('hudSavings');
  const hudPos = document.getElementById('hudPos');
  const hudDist = document.getElementById('hudDist');
  const hudStagnationFill = document.getElementById('hudStagnationFill');
  const hudStagnationVal = document.getElementById('hudStagnationVal');
  const hudDriftBadge = document.getElementById('hudDriftBadge');
  const hudDriftDesc = document.getElementById('hudDriftDesc');
  const hudPrefTime = document.getElementById('hudPrefTime');
  const hudPrefEnergy = document.getElementById('hudPrefEnergy');
  const hudPrefRisk = document.getElementById('hudPrefRisk');
  const hudValTime = document.getElementById('hudValTime');
  const hudValEnergy = document.getElementById('hudValEnergy');
  const hudValRisk = document.getElementById('hudValRisk');
  const hudStatusBanner = document.getElementById('hudStatusBanner');
  const leaderboardCard = document.getElementById('leaderboardCard');
  const leaderboardList = document.getElementById('leaderboardList');
  const simplexCanvas = document.getElementById('simplexCanvas');
  const simplexCtx = simplexCanvas ? simplexCanvas.getContext('2d') : null;

  // DOM Elements - Dual Architecture Inspector Window
  const wmFeat0 = document.getElementById('wmFeat0');
  const wmFeat1 = document.getElementById('wmFeat1');
  const wmFeat2 = document.getElementById('wmFeat2');
  const wmFeat3 = document.getElementById('wmFeat3');
  const wmFeatElev = document.getElementById('wmFeatElev');
  const wmFeatHazard = document.getElementById('wmFeatHazard');
  const wmFeatSlope = document.getElementById('wmFeatSlope');

  const wmPredTime = document.getElementById('wmPredTime');
  const wmPredEnergy = document.getElementById('wmPredEnergy');
  const wmPredRisk = document.getElementById('wmPredRisk');
  const wmTrueTime = document.getElementById('wmTrueTime');
  const wmTrueEnergy = document.getElementById('wmTrueEnergy');
  const wmTrueRisk = document.getElementById('wmTrueRisk');

  const wmUncertaintyVal = document.getElementById('wmUncertaintyVal');
  const wmUncFill = document.getElementById('wmUncFill');
  const wmOodBadge = document.getElementById('wmOodBadge');
  const wmMem0 = document.getElementById('wmMem0');
  const wmMem1 = document.getElementById('wmMem1');
  const wmMem2 = document.getElementById('wmMem2');

  const rlState0 = document.getElementById('rlState0');
  const rlState1 = document.getElementById('rlState1');
  const rlState2 = document.getElementById('rlState2');
  const rlState3 = document.getElementById('rlState3');
  const rlState4 = document.getElementById('rlState4');
  const rlState5 = document.getElementById('rlState5');
  const rlState6 = document.getElementById('rlState6');
  const rlState7 = document.getElementById('rlState7');
  const rlState8 = document.getElementById('rlState8');
  const rlState9 = document.getElementById('rlState9');
  const rlState10 = document.getElementById('rlState10');

  const rlProbH0 = document.getElementById('rlProbH0');
  const rlValH0 = document.getElementById('rlValH0');
  const rlProbH4 = document.getElementById('rlProbH4');
  const rlValH4 = document.getElementById('rlValH4');
  const rlProbH8 = document.getElementById('rlProbH8');
  const rlValH8 = document.getElementById('rlValH8');
  const rlCriticValue = document.getElementById('rlCriticValue');
  const rlDecisionReason = document.getElementById('rlDecisionReason');

  // DOM Elements - Lightbox
  const lightboxModal = document.getElementById('lightboxModal');
  const lightboxImg = document.getElementById('lightboxImg');
  const lightboxCaption = document.getElementById('lightboxCaption');
  const lightboxClose = document.getElementById('lightboxClose');

  const TERRAIN_COLORS = {
    0: '#0f172a', // Highway
    1: '#26180c', // Rough
    2: '#08232c', // Marshland
    3: '#290d20'  // Hazard Zone
  };

  const MODEL_COLORS = {
    'adaptive': '#22c55e',
    'fixed_8': '#38bdf8',
    'fixed_4': '#f59e0b',
    'fixed_2': '#ec4899',
    'cache_0': '#a855f7'
  };

  // Initialize App
  async function init() {
    setupTabs();
    setupModeSwitch();
    setupEditorToolbar();
    setupLiveWeightControls();
    setupLivePlaybackControls();
    setupEventListeners();
    setupLightbox();

    try {
      const resp = await fetch('trajectories.json');
      db = await resp.json();
      loadMap(currentMapKey);
    } catch (e) {
      console.error('Failed to load trajectories.json:', e);
      if (hudStatusBanner) {
        hudStatusBanner.textContent = 'Error loading trajectory database. Check server.';
      }
    }
  }

  function setupTabs() {
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => {
      tab.addEventListener('click', () => {
        tabs.forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
        tab.classList.add('active');
        const targetId = tab.getAttribute('data-tab');
        const content = document.getElementById(targetId);
        if (content) {
          content.classList.add('active');
          if (targetId === 'tab-gallery') {
            content.querySelectorAll('img[data-src]').forEach(img => {
              if (!img.src || !img.src.includes('assets/')) {
                img.src = img.getAttribute('data-src');
              }
            });
          }
        }
      });
    });
  }

  function setupEventListeners() {
    mapSelect.addEventListener('change', (e) => {
      pause();
      if (isCustomGrid) {
        fetchCustomGrid(currentCustomW, currentCustomH);
      } else {
        loadMap(e.target.value);
      }
    });

    driftSelect.addEventListener('change', (e) => {
      pause();
      if (isCustomGrid) {
        currentDriftKey = e.target.value;
        updateDriftHUD();
        fetchCustomGrid(currentCustomW, currentCustomH);
      } else {
        setDrift(e.target.value);
      }
    });

    modelSelect.addEventListener('change', (e) => {
      pause();
      if (isCustomGrid) {
        currentModelKey = e.target.value;
        fetchCustomGrid(currentCustomW, currentCustomH);
      } else {
        setModel(e.target.value);
      }
    });

    if (dimSelect) {
      dimSelect.addEventListener('change', (e) => {
        pause();
        const val = e.target.value;
        if (val === 'custom') {
          if (customDimGroup) customDimGroup.style.display = 'inline-flex';
        } else {
          if (customDimGroup) customDimGroup.style.display = 'none';
          if (val === '60x60') {
            isCustomGrid = false;
            customGridData = null;
            loadMap(currentMapKey);
          } else {
            const [w, h] = val.split('x').map(Number);
            fetchCustomGrid(w, h);
          }
        }
      });
    }

    if (btnApplyCustomDim) {
      btnApplyCustomDim.addEventListener('click', () => {
        pause();
        const w = parseInt(customW.value, 10) || 50;
        const h = parseInt(customH.value, 10) || 50;
        fetchCustomGrid(w, h);
      });
    }

    btnPlay.addEventListener('click', togglePlay);
    btnPrev.addEventListener('click', stepBackward);
    btnNext.addEventListener('click', stepForward);
    btnReset.addEventListener('click', resetSimulation);

    if (btnAudio) {
      btnAudio.addEventListener('click', toggleAudio);
    }

    stepScrubber.addEventListener('input', (e) => {
      pause();
      seek(parseInt(e.target.value, 10));
    });

    speedSelect.addEventListener('change', (e) => {
      playbackSpeed = parseInt(e.target.value, 10);
      if (isPlaying) {
        pause();
        play();
      }
    });

    canvas.addEventListener('mousemove', handleCanvasHover);
    canvas.addEventListener('mouseleave', handleCanvasLeave);

    canvas.addEventListener('mousedown', (e) => {
      isMouseDownOnCanvas = true;
      const pt = getGridCellFromEvent(e);
      if (pt) applyToolAtCell(pt[0], pt[1]);
    });

    window.addEventListener('mouseup', () => {
      if (isMouseDownOnCanvas) {
        isMouseDownOnCanvas = false;
        triggerMapSync();
      }
    });

    canvas.addEventListener('click', (e) => {
      const pt = getGridCellFromEvent(e);
      if (pt) {
        applyToolAtCell(pt[0], pt[1]);
        triggerMapSync();
      }
    });

    window.addEventListener('keydown', handleKeydown);
  }

  // Fetch Custom Dimension Grid
  async function fetchCustomGrid(width, height) {
    width = Math.max(10, Math.min(100, parseInt(width, 10) || 50));
    height = Math.max(10, Math.min(100, parseInt(height, 10) || 50));
    currentCustomW = width;
    currentCustomH = height;

    if (hudStatusBanner) {
      hudStatusBanner.textContent = `Generating ${width}×${height} grid with World Model & Critic...`;
    }

    try {
      const resp = await fetch('/api/custom_grid', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          width: width,
          height: height,
          map_type: mapSelect.value,
          drift: currentDriftKey,
          model: currentModelKey,
          seed: 777
        })
      });

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      if (data.status === 'success') {
        isCustomGrid = true;
        customGridData = data;
        updateTerrainCache(data.meta, data.meta.width, data.meta.height);
        maxSteps = data.sim.trace.length - 1;
        stepScrubber.max = maxSteps;
        if (document.getElementById('mapDesc')) {
          document.getElementById('mapDesc').textContent = `Arbitrary ${width}×${height} Grid (${width * height} Nodes) with Deep World Model & Dijkstra Potential Field`;
        }
        updateDriftHUD();
        resetSimulation();
      }
    } catch (err) {
      console.error('Failed to generate custom grid:', err);
      if (hudStatusBanner) {
        hudStatusBanner.textContent = `Error generating ${width}×${height} grid.`;
      }
    }
  }

  // Web Audio Synthesizer
  function initAudio() {
    if (!audioCtx) {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (AudioContext) audioCtx = new AudioContext();
    }
    if (audioCtx && audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
  }

  function toggleAudio() {
    initAudio();
    isAudioEnabled = !isAudioEnabled;
    if (btnAudio) {
      btnAudio.textContent = isAudioEnabled ? '🔊 Audio: ON' : '🔇 Audio: Off';
      btnAudio.classList.toggle('active', isAudioEnabled);
    }
    if (isAudioEnabled) {
      playGearShiftSound(8);
    }
  }

  function playStepSound() {
    if (!isAudioEnabled || !audioCtx) return;
    try {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(700, audioCtx.currentTime);
      gain.gain.setValueAtTime(0.015, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.025);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.025);
    } catch (e) {}
  }

  function playGearShiftSound(h) {
    if (!isAudioEnabled || !audioCtx) return;
    try {
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = h >= 8 ? 'sawtooth' : 'triangle';
      const startFreq = h >= 8 ? 320 : 440;
      const endFreq = h >= 8 ? 880 : 660;
      osc.frequency.setValueAtTime(startFreq, now);
      osc.frequency.exponentialRampToValueAtTime(endFreq, now + 0.12);
      gain.gain.setValueAtTime(0.035, now);
      gain.gain.exponentialRampToValueAtTime(0.0005, now + 0.15);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(now + 0.15);
    } catch (e) {}
  }

  function handleKeydown(e) {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;

    if (e.code === 'Space') {
      e.preventDefault();
      togglePlay();
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      stepForward();
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      stepBackward();
    } else if (e.code === 'KeyR') {
      e.preventDefault();
      resetSimulation();
    } else if (['Digit1', 'Digit2', 'Digit3', 'Digit4', 'Digit5'].includes(e.code)) {
      const speeds = { 'Digit1': '120', 'Digit2': '60', 'Digit3': '30', 'Digit4': '15', 'Digit5': '5' };
      speedSelect.value = speeds[e.code];
      playbackSpeed = parseInt(speeds[e.code], 10);
      if (isPlaying) { pause(); play(); }
    }
  }

  // Canvas Hover Inspector (Throttled & O(1) Wall Lookup)
  function handleCanvasHover(e) {
    const meta = getActiveMeta();
    if (!meta) return;

    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;

    const cellW = canvas.width / meta.width;
    const cellH = canvas.height / meta.height;

    const c = Math.floor(mx / cellW);
    const r = Math.floor(my / cellH);

    if (r >= 0 && r < meta.height && c >= 0 && c < meta.width) {
      if (isMouseDownOnCanvas && (activeTool === 'draw_wall' || activeTool === 'erase_wall')) {
        applyToolAtCell(r, c);
      }

      if (hoveredCell && hoveredCell[0] === r && hoveredCell[1] === c) {
        return;
      }
      hoveredCell = [r, c];
      const isWall = currentWallSet.has(`${r},${c}`);
      const tType = (meta.terrain && meta.terrain[r]) ? meta.terrain[r][c] : 0;
      const tNames = {
        0: 'Highway (1.0x Cost)',
        1: 'Rough Terrain (1.8x Cost)',
        2: 'Marshland (2.5x Cost)',
        3: 'Hazard Zone (5.0x Cost)'
      };
      let tName = isWall ? '⚠️ Impassable Barrier Wall (Zero Passage)' : (tNames[tType] || 'Standard Cell');
      if (activeTool && activeTool.startsWith('stamp_')) {
        tName = `Click to Stamp ${activeTool.replace('stamp_', '').toUpperCase()} (Escapeable @ H=8)`;
      }
      const dist = Math.abs(r - meta.goal[0]) + Math.abs(c - meta.goal[1]);

      if (cellTooltip) {
        cellTooltip.style.opacity = '1';
        cellTooltip.textContent = `(${r}, ${c}) | ${tName} | Goal Dist: ${dist} cells`;
      }
      if (!isPlaying && !isLiveRunning) {
        render();
      }
    }
  }

  function handleCanvasLeave() {
    if (hoveredCell !== null) {
      hoveredCell = null;
      if (cellTooltip) {
        cellTooltip.style.opacity = '0.7';
        cellTooltip.textContent = 'Hover over grid to inspect';
      }
      if (!isPlaying) {
        render();
      }
    }
  }

  // Lightbox Modal
  function setupLightbox() {
    const cards = document.querySelectorAll('.gallery-card');
    cards.forEach(card => {
      card.addEventListener('click', () => {
        const img = card.querySelector('img');
        const title = card.querySelector('h3') ? card.querySelector('h3').textContent : '';
        const desc = card.querySelector('p') ? card.querySelector('p').textContent : '';

        if (img && lightboxModal && lightboxImg) {
          lightboxImg.src = img.src || img.getAttribute('data-src');
          if (lightboxCaption) {
            lightboxCaption.innerHTML = `<strong>${title}</strong><br><span style="font-size:0.85rem;color:var(--text-muted);">${desc}</span>`;
          }
          lightboxModal.classList.add('active');
        }
      });
    });

    if (lightboxClose) {
      lightboxClose.addEventListener('click', () => {
        lightboxModal.classList.remove('active');
      });
    }

    if (lightboxModal) {
      lightboxModal.addEventListener('click', (e) => {
        if (e.target === lightboxModal) {
          lightboxModal.classList.remove('active');
        }
      });
    }

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && lightboxModal && lightboxModal.classList.contains('active')) {
        lightboxModal.classList.remove('active');
      }
    });
  }

  // 60 FPS Offscreen Terrain & Wall Pre-renderer
  function updateTerrainCache(meta, W, H) {
    if (!meta) return;
    terrainCanvas.width = canvas.width;
    terrainCanvas.height = canvas.height;

    const cellW = canvas.width / W;
    const cellH = canvas.height / H;

    // 1. Base Terrain Cells with Micro-Textures
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const tType = meta.terrain[r][c];
        terrainCtx.fillStyle = TERRAIN_COLORS[tType] || '#0f172a';
        terrainCtx.fillRect(c * cellW, r * cellH, cellW, cellH);

        if (tType === 1) { // Rough micro-grit
          terrainCtx.fillStyle = 'rgba(245, 158, 11, 0.08)';
          terrainCtx.fillRect(c * cellW + cellW * 0.35, r * cellH + cellH * 0.35, cellW * 0.3, cellH * 0.3);
        } else if (tType === 2) { // Marsh aquatic ripple
          terrainCtx.strokeStyle = 'rgba(20, 184, 166, 0.15)';
          terrainCtx.lineWidth = 1;
          terrainCtx.beginPath();
          terrainCtx.moveTo(c * cellW + 1, r * cellH + cellH * 0.5);
          terrainCtx.lineTo(c * cellW + cellW - 1, r * cellH + cellH * 0.5);
          terrainCtx.stroke();
        } else if (tType === 3) { // Hazard border
          terrainCtx.fillStyle = 'rgba(217, 70, 239, 0.1)';
          terrainCtx.fillRect(c * cellW + 1, r * cellH + 1, cellW - 2, cellH - 2);
        }
      }
    }

    // 2. Subtle cyber grid lines
    terrainCtx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
    terrainCtx.lineWidth = 0.5;
    const stepLines = Math.max(2, Math.floor(H / 12));
    for (let r = 0; r <= H; r += stepLines) {
      terrainCtx.beginPath();
      terrainCtx.moveTo(0, r * cellH);
      terrainCtx.lineTo(terrainCanvas.width, r * cellH);
      terrainCtx.stroke();
    }
    for (let c = 0; c <= W; c += stepLines) {
      terrainCtx.beginPath();
      terrainCtx.moveTo(c * cellW, 0);
      terrainCtx.lineTo(c * cellW, terrainCanvas.height);
      terrainCtx.stroke();
    }

    // 3. Impassable Barrier Walls (Bold obsidian core + hazard warning diagonals + glowing boundary)
    currentWallSet = new Set();
    if (meta.walls && meta.walls.length > 0) {
      meta.walls.forEach(([wr, wc]) => {
        currentWallSet.add(`${wr},${wc}`);
        const x = wc * cellW;
        const y = wr * cellH;

        terrainCtx.fillStyle = '#020408';
        terrainCtx.fillRect(x, y, cellW, cellH);

        terrainCtx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
        terrainCtx.lineWidth = Math.max(1, cellW * 0.08);
        terrainCtx.beginPath();
        terrainCtx.moveTo(x, y + cellH);
        terrainCtx.lineTo(x + cellW, y);
        terrainCtx.stroke();

        terrainCtx.strokeStyle = '#f43f5e';
        terrainCtx.lineWidth = Math.max(1.2, cellW * 0.08);
        terrainCtx.strokeRect(x, y, cellW, cellH);
      });
    }

    // 4. Static Start & Goal Base Markers
    const start = meta.start;
    const goal = meta.goal;

    const gx = (goal[1] + 0.5) * cellW;
    const gy = (goal[0] + 0.5) * cellH;
    terrainCtx.fillStyle = 'rgba(234, 179, 8, 0.25)';
    terrainCtx.beginPath();
    terrainCtx.arc(gx, gy, cellW * 1.35, 0, Math.PI * 2);
    terrainCtx.fill();

    terrainCtx.fillStyle = '#eab308';
    terrainCtx.beginPath();
    terrainCtx.arc(gx, gy, cellW * 1.0, 0, Math.PI * 2);
    terrainCtx.fill();

    terrainCtx.fillStyle = '#090d16';
    terrainCtx.font = 'bold 9px monospace';
    terrainCtx.textAlign = 'center';
    terrainCtx.textBaseline = 'middle';
    terrainCtx.fillText('GOAL', gx, gy);

    const sx = (start[1] + 0.5) * cellW;
    const sy = (start[0] + 0.5) * cellH;
    terrainCtx.fillStyle = 'rgba(6, 182, 212, 0.25)';
    terrainCtx.beginPath();
    terrainCtx.arc(sx, sy, cellW * 1.25, 0, Math.PI * 2);
    terrainCtx.fill();

    terrainCtx.fillStyle = '#06b6d4';
    terrainCtx.beginPath();
    terrainCtx.arc(sx, sy, cellW * 0.88, 0, Math.PI * 2);
    terrainCtx.fill();

    terrainCtx.fillStyle = '#090d16';
    terrainCtx.fillText('START', sx, sy);
  }

  // Model & Drift Data Query Helpers
  function getModels() {
    if (isCustomGrid && customGridData) {
      if (customGridData.models && Object.keys(customGridData.models).length > 0) {
        return customGridData.models;
      }
      return {
        [currentModelKey]: {
          name: currentModelKey === 'adaptive' ? 'Our Adaptive Model (PPO)' : currentModelKey,
          color: MODEL_COLORS[currentModelKey] || '#22c55e',
          reached: customGridData.sim.reached,
          total_steps: customGridData.sim.total_steps,
          total_expansions: customGridData.sim.total_expansions,
          mean_regret: customGridData.sim.mean_regret,
          trace: customGridData.sim.trace
        }
      };
    }

    if (!db || !db.maps[currentMapKey]) return {};
    const mapData = db.maps[currentMapKey];
    if (mapData.drifts && mapData.drifts[currentDriftKey]) {
      return mapData.drifts[currentDriftKey].models;
    }
    if (mapData.drifts) {
      const firstKey = Object.keys(mapData.drifts)[0];
      if (firstKey) return mapData.drifts[firstKey].models;
    }
    return mapData.models || {};
  }

  function updateDriftHUD() {
    if (isCustomGrid && customGridData) {
      if (hudDriftBadge) {
        hudDriftBadge.textContent = 'CUSTOM SIMULATION';
        hudDriftBadge.className = 'drift-badge trained';
      }
      if (hudDriftDesc) {
        hudDriftDesc.textContent = `Live execution on ${currentCustomW}×${currentCustomH} grid under ${currentDriftKey} regime.`;
      }
      return;
    }

    if (!db || !db.maps[currentMapKey] || !db.maps[currentMapKey].drifts) return;
    const driftData = db.maps[currentMapKey].drifts[currentDriftKey];
    if (!driftData) return;

    if (hudDriftBadge) {
      hudDriftBadge.textContent = driftData.badge;
      hudDriftBadge.className = `drift-badge ${driftData.is_trained ? 'trained' : 'unseen'}`;
    }
    if (hudDriftDesc) {
      hudDriftDesc.textContent = driftData.desc;
    }
  }

  function setDrift(driftKey) {
    currentDriftKey = driftKey;
    updateDriftHUD();
    setModel(currentModelKey);
  }

  function loadMap(mapKey) {
    if (!db || !db.maps[mapKey]) return;
    currentMapKey = mapKey;
    const mapData = db.maps[mapKey];
    document.getElementById('mapDesc').textContent = mapData.description;

    if (!mapData.meta.originalWalls) {
      mapData.meta.originalWalls = JSON.parse(JSON.stringify(mapData.meta.walls || []));
    }

    updateTerrainCache(mapData.meta, mapData.meta.width, mapData.meta.height);
    updateDriftHUD();
    if (operatingMode === 'live') {
      resetLiveAgent();
    } else {
      setModel(modelSelect.value);
    }
  }

  function setModel(modelKey) {
    currentModelKey = modelKey;
    isRaceMode = (modelKey === 'race_all');
    const models = getModels();

    if (isRaceMode) {
      leaderboardCard.style.display = 'block';
      leaderboardList.innerHTML = '';
      for (const k in leaderRowElements) delete leaderRowElements[k];
      let mSteps = 0;
      for (const k in models) {
        if (models[k].trace && models[k].trace.length > mSteps) {
          mSteps = models[k].trace.length;
        }
      }
      maxSteps = Math.max(0, mSteps - 1);
    } else {
      leaderboardCard.style.display = 'none';
      const m = models[currentModelKey];
      if (m && m.trace) {
        maxSteps = Math.max(0, m.trace.length - 1);
      } else {
        maxSteps = 0;
      }
    }

    stepScrubber.max = maxSteps;
    resetSimulation();
  }

  function resetSimulation() {
    pause();
    currentStep = 0;
    stepScrubber.value = 0;
    lastTelemetryStep = -1;
    render();
  }

  function togglePlay() {
    if (isPlaying) {
      pause();
    } else {
      play();
    }
  }

  function play() {
    if (currentStep >= maxSteps) {
      currentStep = 0;
    }
    isPlaying = true;
    btnPlay.textContent = '⏸ Pause';
    lastFrameTime = 0;
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = requestAnimationFrame(animLoop);
  }

  function animLoop(timestamp) {
    if (!isPlaying) return;
    if (!lastFrameTime) lastFrameTime = timestamp;
    const elapsed = timestamp - lastFrameTime;

    if (elapsed >= playbackSpeed) {
      const stepsToAdvance = Math.max(1, Math.floor(elapsed / playbackSpeed));
      lastFrameTime = timestamp - (elapsed % playbackSpeed);
      if (currentStep < maxSteps) {
        currentStep = Math.min(maxSteps, currentStep + stepsToAdvance);
        stepScrubber.value = currentStep;
        render();
      } else {
        pause();
        return;
      }
    }
    animFrameId = requestAnimationFrame(animLoop);
  }

  function pause() {
    isPlaying = false;
    btnPlay.textContent = '▶ Play';
    if (animFrameId) {
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }
  }

  function stepForward() {
    pause();
    if (currentStep < maxSteps) {
      currentStep++;
      stepScrubber.value = currentStep;
      render();
    }
  }

  function stepBackward() {
    pause();
    if (currentStep > 0) {
      currentStep--;
      stepScrubber.value = currentStep;
      render();
    }
  }

  function seek(step) {
    currentStep = Math.max(0, Math.min(step, maxSteps));
    stepScrubber.value = currentStep;
    render();
  }

  // Active Map Metadata Query Helper
  function getActiveMeta() {
    if (isCustomGrid && customGridData) {
      return customGridData.meta;
    }
    if (db && db.maps && db.maps[currentMapKey]) {
      return db.maps[currentMapKey].meta;
    }
    return { width: 60, height: 60, start: [0, 0], goal: [59, 59], walls: [], terrain: [] };
  }

  // Grid Cell Lookup From Canvas Event
  function getGridCellFromEvent(e) {
    const meta = getActiveMeta();
    if (!meta) return null;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;
    const cellW = canvas.width / meta.width;
    const cellH = canvas.height / meta.height;
    const c = Math.floor(mx / cellW);
    const r = Math.floor(my / cellH);
    if (r >= 0 && r < meta.height && c >= 0 && c < meta.width) {
      return [r, c];
    }
    return null;
  }

  // Fixed Shape Stampers (Reliably Escapeable with H=8 Lookahead)
  function getShapeCells(shapeKey, r0, c0, W, H) {
    const cells = [];
    if (shapeKey === 'stamp_mini_u_trap') {
      // 4-cell deep, 10-cell wide U-trap pocket: H=8 easily escapes out the North mouth
      const botR = r0 + 2;
      for (let c = c0 - 5; c <= c0 + 5; c++) {
        cells.push([botR, c]);
      }
      for (let r = r0 - 2; r <= r0 + 2; r++) {
        cells.push([r, c0 - 5]);
        cells.push([r, c0 + 5]);
      }
    } else if (shapeKey === 'stamp_v_wedge') {
      // 5-cell Chevron V-Wedge with apex pointing South at (r0+2, c0)
      for (let i = 0; i <= 5; i++) {
        cells.push([r0 + 2 - i, c0 - i]);
        cells.push([r0 + 2 - i, c0 + i]);
      }
    } else if (shapeKey === 'stamp_baffle') {
      // 8-cell Baffle Ridge barrier
      for (let c = c0 - 4; c <= c0 + 4; c++) {
        cells.push([r0, c]);
      }
    } else if (shapeKey === 'stamp_gateway') {
      // Barrier line with 2-cell doorway aperture
      for (let c = c0 - 6; c <= c0 + 6; c++) {
        if (c !== c0 && c !== c0 + 1) {
          cells.push([r0, c]);
        }
      }
    }
    return cells.filter(([r, c]) => r >= 0 && r < H && c >= 0 && c < W);
  }

  // Re-plan trajectories dynamically when obstacles or start/goal change
  let syncDebounceTimer = null;
  function triggerMapSync() {
    if (syncDebounceTimer) clearTimeout(syncDebounceTimer);
    syncDebounceTimer = setTimeout(async () => {
      const meta = getActiveMeta();
      if (!meta) return;

      if (operatingMode === 'live') {
        resetLiveAgent();
      } else {
        if (hudStatusBanner) {
          hudStatusBanner.textContent = '⚡ Re-planning optimal path around barrier walls...';
        }
        try {
          const resp = await fetch('/api/custom_grid', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              width: meta.width,
              height: meta.height,
              map_type: mapSelect ? mapSelect.value : 'all_terrains',
              drift: currentDriftKey,
              model: currentModelKey,
              seed: 777,
              walls: meta.walls || [],
              start: meta.start,
              goal: meta.goal,
              terrain: meta.terrain || null
            })
          });
          const res = await resp.json();
          if (res.status === 'success') {
            isCustomGrid = true;
            customGridData = res;
            updateTerrainCache(res.meta, res.meta.width, res.meta.height);
            maxSteps = res.sim.trace.length - 1;
            stepScrubber.max = maxSteps;
            currentStep = 0;
            stepScrubber.value = 0;
            if (hudStatusBanner) {
              hudStatusBanner.textContent = `Path re-planned (${res.sim.total_steps} steps, ${res.sim.total_expansions} expansions). Walls strictly avoided!`;
            }
            render();
          }
        } catch (err) {
          console.error('Failed to sync map modification:', err);
        }
      }
    }, 150);
  }

  // Apply Current Editor Tool (Draw, Erase, Set Start/Goal, Stamp Shape)
  function applyToolAtCell(r, c) {
    const meta = getActiveMeta();
    if (!meta || r < 0 || r >= meta.height || c < 0 || c >= meta.width) return;
    const W = meta.width;
    const H = meta.height;

    if (activeTool === 'draw_wall') {
      if ((r === meta.start[0] && c === meta.start[1]) || (r === meta.goal[0] && c === meta.goal[1])) return;
      if (operatingMode === 'live' && livePos && r === livePos[0] && c === livePos[1]) return;
      const key = `${r},${c}`;
      if (!currentWallSet.has(key)) {
        if (!meta.walls) meta.walls = [];
        meta.walls.push([r, c]);
        updateTerrainCache(meta, W, H);
        render();
      }
    } else if (activeTool === 'erase_wall') {
      const key = `${r},${c}`;
      if (currentWallSet.has(key)) {
        meta.walls = (meta.walls || []).filter(([wr, wc]) => !(wr === r && wc === c));
        updateTerrainCache(meta, W, H);
        render();
      }
    } else if (activeTool === 'set_start') {
      meta.start = [r, c];
      meta.walls = (meta.walls || []).filter(([wr, wc]) => !(wr === r && wc === c));
      if (operatingMode === 'live') {
        resetLiveAgent();
      }
      updateTerrainCache(meta, W, H);
      render();
      triggerMapSync();
    } else if (activeTool === 'set_goal') {
      meta.goal = [r, c];
      meta.walls = (meta.walls || []).filter(([wr, wc]) => !(wr === r && wc === c));
      updateTerrainCache(meta, W, H);
      render();
      triggerMapSync();
    } else if (activeTool && activeTool.startsWith('stamp_')) {
      const shapeCells = getShapeCells(activeTool, r, c, W, H);
      if (!meta.walls) meta.walls = [];
      const existing = new Set(meta.walls.map(([wr, wc]) => `${wr},${wc}`));
      shapeCells.forEach(([sr, sc]) => {
        if ((sr === meta.start[0] && sc === meta.start[1]) || (sr === meta.goal[0] && sc === meta.goal[1])) return;
        if (operatingMode === 'live' && livePos && sr === livePos[0] && sc === livePos[1]) return;
        const k = `${sr},${sc}`;
        if (!existing.has(k)) {
          meta.walls.push([sr, sc]);
          existing.add(k);
        }
      });
      updateTerrainCache(meta, W, H);
      render();
      triggerMapSync();
    }
  }

  // Operating Mode Switch (Replay vs Live Online Mode)
  function setupModeSwitch() {
    if (btnModeReplay) {
      btnModeReplay.addEventListener('click', () => setOperatingMode('replay'));
    }
    if (btnModeLive) {
      btnModeLive.addEventListener('click', () => setOperatingMode('live'));
    }
  }

  function setOperatingMode(mode) {
    operatingMode = mode;
    pause();
    pauseLive();

    if (mode === 'live') {
      if (btnModeLive) btnModeLive.classList.add('active');
      if (btnModeReplay) btnModeReplay.classList.remove('active');
      if (liveBadge) liveBadge.style.display = 'inline-flex';
      if (liveWeightPanel) liveWeightPanel.style.display = 'block';
      if (replayControlsGroup) replayControlsGroup.style.display = 'none';
      if (liveControlsGroup) liveControlsGroup.style.display = 'inline-flex';
      if (driftSelect) driftSelect.disabled = true;
      if (driftLabel) driftLabel.style.opacity = '0.5';

      resetLiveAgent();
    } else {
      if (btnModeReplay) btnModeReplay.classList.add('active');
      if (btnModeLive) btnModeLive.classList.remove('active');
      if (liveBadge) liveBadge.style.display = 'none';
      if (liveWeightPanel) liveWeightPanel.style.display = 'none';
      if (replayControlsGroup) replayControlsGroup.style.display = 'inline-flex';
      if (liveControlsGroup) liveControlsGroup.style.display = 'none';
      if (driftSelect) driftSelect.disabled = false;
      if (driftLabel) driftLabel.style.opacity = '1';

      loadMap(currentMapKey);
    }
  }

  // Map Builder & Shapes Toolbar Setup
  function setupEditorToolbar() {
    const toolButtons = [
      { btn: btnToolDrawWall, tool: 'draw_wall' },
      { btn: btnToolEraseWall, tool: 'erase_wall' },
      { btn: btnToolSetStart, tool: 'set_start' },
      { btn: btnToolSetGoal, tool: 'set_goal' },
      { btn: btnStampMiniUTrap, tool: 'stamp_mini_u_trap' },
      { btn: btnStampVWedge, tool: 'stamp_v_wedge' },
      { btn: btnStampBaffle, tool: 'stamp_baffle' },
      { btn: btnStampGateway, tool: 'stamp_gateway' }
    ];

    toolButtons.forEach(({ btn, tool }) => {
      if (!btn) return;
      btn.addEventListener('click', () => {
        toolButtons.forEach(t => t.btn && t.btn.classList.remove('active'));
        btn.classList.add('active');
        activeTool = tool;
        if (cellTooltip) {
          cellTooltip.style.opacity = '1';
          cellTooltip.textContent = `Tool Selected: ${tool.toUpperCase()}. Click or drag on grid to apply.`;
        }
      });
    });

    if (btnClearWalls) {
      btnClearWalls.addEventListener('click', () => {
        const meta = getActiveMeta();
        meta.walls = [];
        updateTerrainCache(meta, meta.width, meta.height);
        render();
        triggerMapSync();
      });
    }

    if (btnResetBiomes) {
      btnResetBiomes.addEventListener('click', () => {
        const meta = getActiveMeta();
        if (meta.originalWalls) {
          meta.walls = JSON.parse(JSON.stringify(meta.originalWalls));
        } else {
          meta.walls = [];
        }
        meta.start = [0, 0];
        meta.goal = [meta.height - 1, meta.width - 1];
        if (operatingMode === 'live') {
          resetLiveAgent();
        }
        updateTerrainCache(meta, meta.width, meta.height);
        render();
        triggerMapSync();
      });
    }
  }

  // Dynamic Live Preference Weight Controls
  function setupLiveWeightControls() {
    if (sliderWeightTime) {
      sliderWeightTime.addEventListener('input', () => updateWeightsFromSliders('time'));
    }
    if (sliderWeightEnergy) {
      sliderWeightEnergy.addEventListener('input', () => updateWeightsFromSliders('energy'));
    }
    if (sliderWeightRisk) {
      sliderWeightRisk.addEventListener('input', () => updateWeightsFromSliders('risk'));
    }

    document.querySelectorAll('.btn-preset').forEach(btn => {
      btn.addEventListener('click', () => {
        const parts = btn.getAttribute('data-w').split(',').map(Number);
        if (parts.length === 3) {
          sliderWeightTime.value = Math.round(parts[0] * 100);
          sliderWeightEnergy.value = Math.round(parts[1] * 100);
          sliderWeightRisk.value = Math.round(parts[2] * 100);
          updateWeightsFromSliders('preset');
        }
      });
    });
  }

  function updateWeightsFromSliders(changedDim) {
    let wt = parseInt(sliderWeightTime.value, 10);
    let we = parseInt(sliderWeightEnergy.value, 10);
    let wr = parseInt(sliderWeightRisk.value, 10);

    if (changedDim === 'time') {
      const rem = 100 - wt;
      const oldSum = we + wr;
      if (oldSum > 0) {
        we = Math.round((we / oldSum) * rem);
        wr = rem - we;
      } else {
        we = Math.floor(rem / 2);
        wr = rem - we;
      }
    } else if (changedDim === 'energy') {
      const rem = 100 - we;
      const oldSum = wt + wr;
      if (oldSum > 0) {
        wt = Math.round((wt / oldSum) * rem);
        wr = rem - wt;
      } else {
        wt = Math.floor(rem / 2);
        wr = rem - wt;
      }
    } else if (changedDim === 'risk') {
      const rem = 100 - wr;
      const oldSum = wt + we;
      if (oldSum > 0) {
        wt = Math.round((wt / oldSum) * rem);
        we = rem - wt;
      } else {
        wt = Math.floor(rem / 2);
        we = rem - wt;
      }
    }

    sliderWeightTime.value = wt;
    sliderWeightEnergy.value = we;
    sliderWeightRisk.value = wr;

    const fTime = wt / 100;
    const fEnergy = we / 100;
    const fRisk = wr / 100;
    liveWeights = [fTime, fEnergy, fRisk];

    if (valWeightTime) valWeightTime.textContent = fTime.toFixed(2);
    if (valWeightEnergy) valWeightEnergy.textContent = fEnergy.toFixed(2);
    if (valWeightRisk) valWeightRisk.textContent = fRisk.toFixed(2);

    if (hudPrefTime) hudPrefTime.style.width = `${fTime * 100}%`;
    if (hudPrefEnergy) hudPrefEnergy.style.width = `${fEnergy * 100}%`;
    if (hudPrefRisk) hudPrefRisk.style.width = `${fRisk * 100}%`;
    if (hudValTime) hudValTime.textContent = fTime.toFixed(2);
    if (hudValEnergy) hudValEnergy.textContent = fEnergy.toFixed(2);
    if (hudValRisk) hudValRisk.textContent = fRisk.toFixed(2);

    drawSimplexPoint(liveWeights);
  }

  // Live Playback Controls Setup
  function setupLivePlaybackControls() {
    if (btnLiveStep) {
      btnLiveStep.addEventListener('click', () => {
        pauseLive();
        stepLiveOnline();
      });
    }
    if (btnLiveRun) {
      btnLiveRun.addEventListener('click', () => {
        runLiveLoop();
      });
    }
    if (btnLivePause) {
      btnLivePause.addEventListener('click', () => {
        pauseLive();
      });
    }
    if (btnLiveReset) {
      btnLiveReset.addEventListener('click', () => {
        resetLiveAgent();
      });
    }
    if (btnLiveSimAll) {
      btnLiveSimAll.addEventListener('click', () => {
        simulateAllLiveOnline();
      });
    }
  }

  function resetLiveAgent() {
    pauseLive();
    const meta = getActiveMeta();
    livePos = [...meta.start];
    liveTrace = [[...meta.start]];
    liveStepNum = 0;
    liveExpansions = 0;
    stagnantSteps = 0;
    bestDist = Math.abs(meta.start[0] - meta.goal[0]) + Math.abs(meta.start[1] - meta.goal[1]);
    wLastDeep = [...liveWeights];
    stepsSinceDeep = 0;
    lastExpansions = 0;

    if (hudStatusBanner) {
      hudStatusBanner.textContent = 'Live Agent Ready at Start. Click [Step Live] or [Run Live].';
    }
    render();
  }

  function pauseLive() {
    isLiveRunning = false;
    if (liveIntervalTimer) {
      clearInterval(liveIntervalTimer);
      liveIntervalTimer = null;
    }
    if (btnLiveRun) btnLiveRun.style.display = 'inline-flex';
    if (btnLivePause) btnLivePause.style.display = 'none';
  }

  function runLiveLoop() {
    if (isLiveRunning) return;
    isLiveRunning = true;
    if (btnLiveRun) btnLiveRun.style.display = 'none';
    if (btnLivePause) btnLivePause.style.display = 'inline-flex';

    const intervalMs = Math.max(90, playbackSpeed * 2.5);
    liveIntervalTimer = setInterval(async () => {
      if (!isLiveRunning) return;
      await stepLiveOnline();
    }, intervalMs);
  }

  async function stepLiveOnline() {
    if (isLiveStepping) return;
    isLiveStepping = true;

    const meta = getActiveMeta();
    if (!livePos) {
      livePos = [...meta.start];
      liveTrace = [[...meta.start]];
    }

    if (livePos[0] === meta.goal[0] && livePos[1] === meta.goal[1]) {
      pauseLive();
      if (hudStatusBanner) {
        hudStatusBanner.textContent = `🎯 Goal Reached in ${liveStepNum} steps (${liveExpansions} expansions)!`;
      }
      isLiveStepping = false;
      return;
    }

    const payload = {
      width: meta.width,
      height: meta.height,
      start: meta.start,
      goal: meta.goal,
      pos: livePos,
      step: liveStepNum,
      cum_expansions: liveExpansions,
      weights: liveWeights,
      model_key: currentModelKey === 'race_all' ? 'adaptive' : currentModelKey,
      walls: meta.walls || [],
      terrain: meta.terrain || null,
      stagnant_steps: stagnantSteps,
      best_dist: bestDist,
      w_last_deep: wLastDeep,
      steps_since_deep: stepsSinceDeep,
      last_expansions: lastExpansions
    };

    try {
      const resp = await fetch('/api/live_step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const res = await resp.json();
      if (res.status === 'success') {
        livePos = res.next_pos;
        liveTrace.push(res.next_pos);
        liveStepNum = res.step;
        liveExpansions = res.cum_expansions;
        stagnantSteps = res.stagnant_steps;
        bestDist = res.best_dist;
        wLastDeep = res.w_last_deep;
        stepsSinceDeep = res.steps_since_deep;
        lastExpansions = res.last_expansions;

        liveTelemetry = res;
        updateHUD(res);

        if (btnAudio && isAudioEnabled) {
          playGearSfx(res.lookahead_H);
        }

        render();

        if (res.reached) {
          pauseLive();
          if (hudStatusBanner) {
            hudStatusBanner.textContent = `🎯 Mission Succeeded! Reached Goal in ${liveStepNum} steps (${liveExpansions} expansions).`;
          }
        }
      }
    } catch (err) {
      console.error('Online live step failed:', err);
    } finally {
      isLiveStepping = false;
    }
  }

  async function simulateAllLiveOnline() {
    pauseLive();
    const meta = getActiveMeta();
    if (hudStatusBanner) {
      hudStatusBanner.textContent = 'Simulating full mission live on PyTorch models...';
    }

    const payload = {
      width: meta.width,
      height: meta.height,
      start: meta.start,
      goal: meta.goal,
      weights: liveWeights,
      model_key: currentModelKey === 'race_all' ? 'adaptive' : currentModelKey,
      walls: meta.walls || [],
      terrain: meta.terrain || null
    };

    try {
      const resp = await fetch('/api/live_run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const res = await resp.json();
      if (res.status === 'success' && res.trace && res.trace.length > 0) {
        liveTrace = res.trace.map(s => s.pos);
        livePos = liveTrace[liveTrace.length - 1];
        liveStepNum = res.total_steps;
        liveExpansions = res.total_expansions;
        const lastStepData = res.trace[res.trace.length - 1];
        updateHUD(lastStepData);
        if (hudStatusBanner) {
          hudStatusBanner.textContent = `Live Simulation Complete: ${res.total_steps} steps | ${res.total_expansions} expansions | Reached: ${res.reached ? 'YES' : 'NO'}`;
        }
        render();
      }
    } catch (err) {
      console.error('Live full run failed:', err);
    }
  }

  function renderLiveMode(meta, cellW, cellH) {
    if (liveTrace && liveTrace.length > 1) {
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = Math.max(2.5, cellW * 0.28);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < liveTrace.length; i++) {
        const pt = liveTrace[i];
        const px = (pt[1] + 0.5) * cellW;
        const py = (pt[0] + 0.5) * cellH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    if (livePos) {
      const ax = (livePos[1] + 0.5) * cellW;
      const ay = (livePos[0] + 0.5) * cellH;
      const pulse = 1.0 + 0.18 * Math.sin(Date.now() / 200);

      ctx.fillStyle = 'rgba(34, 197, 94, 0.35)';
      ctx.beginPath();
      ctx.arc(ax, ay, cellW * 0.95 * pulse, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#22c55e';
      ctx.beginPath();
      ctx.arc(ax, ay, cellW * 0.48, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    if (hoveredCell && activeTool) {
      const [hr, hc] = hoveredCell;
      const H = meta.height;
      const W = meta.width;

      if (activeTool.startsWith('stamp_')) {
        const shapeCells = getShapeCells(activeTool, hr, hc, W, H);
        ctx.fillStyle = 'rgba(168, 85, 247, 0.38)';
        ctx.strokeStyle = '#c084fc';
        ctx.lineWidth = 1.5;
        for (const [r, c] of shapeCells) {
          ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
          ctx.strokeRect(c * cellW, r * cellH, cellW, cellH);
        }
      } else if (activeTool === 'draw_wall') {
        ctx.fillStyle = 'rgba(244, 63, 94, 0.45)';
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 1.5;
        ctx.fillRect(hc * cellW, hr * cellH, cellW, cellH);
        ctx.strokeRect(hc * cellW, hr * cellH, cellW, cellH);
      } else if (activeTool === 'erase_wall') {
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.strokeRect(hc * cellW, hr * cellH, cellW, cellH);
      }
    }

    stepLabel.textContent = `Live Step ${liveStepNum} | Expansions: ${liveExpansions}`;
  }

  // Canvas Rendering Loop (GPU Single-Blit 60 FPS)
  function render() {
    if (!db && !isCustomGrid) return;
    let meta, H, W, mapData;

    if (isCustomGrid && customGridData) {
      meta = customGridData.meta;
      H = meta.height;
      W = meta.width;
      mapData = { meta: meta, name: `Custom Grid (${W}x${H})`, models: getModels() };
    } else {
      if (!db || !db.maps[currentMapKey]) return;
      mapData = db.maps[currentMapKey];
      meta = mapData.meta;
      H = meta.height;
      W = meta.width;
    }

    const cellW = canvas.width / W;
    const cellH = canvas.height / H;

    // 1. One Single Hardware Blit from Offscreen Terrain & Wall Buffer
    ctx.drawImage(terrainCanvas, 0, 0);

    // 2. Goal Pulsing Outer Ring
    const goal = meta.goal;
    const gx = (goal[1] + 0.5) * cellW;
    const gy = (goal[0] + 0.5) * cellH;
    const pulse = 1.0 + 0.15 * Math.sin(Date.now() / 240);
    ctx.strokeStyle = 'rgba(234, 179, 8, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(gx, gy, cellW * 1.45 * pulse, 0, Math.PI * 2);
    ctx.stroke();

    // 3. Hover Reticle if mouse is actively inspecting grid
    if (hoveredCell) {
      const [hr, hc] = hoveredCell;
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.strokeRect(hc * cellW - 1, hr * cellH - 1, cellW + 2, cellH + 2);
    }

    // 4. Draw Model Paths & Agents
    if (operatingMode === 'live') {
      renderLiveMode(meta, cellW, cellH);
    } else if (isRaceMode) {
      renderRaceMode(mapData, cellW, cellH);
      stepLabel.textContent = `Step ${currentStep} / ${maxSteps}`;
    } else {
      renderSingleModel(mapData, currentModelKey, cellW, cellH);
      stepLabel.textContent = `Step ${currentStep} / ${maxSteps}`;
    }
  }

  function renderSingleModel(mapData, modelKey, cellW, cellH) {
    const models = getModels();
    const model = models[modelKey];
    if (!model) return;
    const trace = model.trace;
    const clampedStep = Math.min(currentStep, trace.length - 1);
    const currState = trace[clampedStep];

    // Single-Batch Continuous High-Performance Path Line (1 draw call)
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = model.color || '#22c55e';
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let i = 0; i <= clampedStep; i++) {
      const [r, c] = trace[i].pos;
      const x = (c + 0.5) * cellW;
      const y = (r + 0.5) * cellH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Lookahead Radar Sweep & Horizon Ring
    const lookH = currState.lookahead_H;
    const [agentR, agentC] = currState.pos;
    const agentX = (agentC + 0.5) * cellW;
    const agentY = (agentR + 0.5) * cellH;

    if (lookH > 0) {
      const radius = lookH * cellW;
      const isEscape = lookH >= 8;

      ctx.strokeStyle = isEscape ? 'rgba(34, 197, 94, 0.65)' : 'rgba(245, 158, 11, 0.6)';
      ctx.fillStyle = isEscape ? 'rgba(34, 197, 94, 0.08)' : 'rgba(245, 158, 11, 0.08)';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(agentX, agentY, radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);

      if (isEscape) {
        ctx.strokeStyle = 'rgba(34, 197, 94, 0.3)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(agentX, agentY, radius * 0.5, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Directional orientation chevron
    let heading = 0;
    if (clampedStep > 0) {
      const [pr, pc] = trace[clampedStep - 1].pos;
      heading = Math.atan2(agentR - pr, agentC - pc);
    }

    // Concentric GPU alpha glow halo
    ctx.fillStyle = (model.color || '#22c55e') + '33';
    ctx.beginPath();
    ctx.arc(agentX, agentY, cellW * 1.3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = model.color || '#22c55e';
    ctx.beginPath();
    ctx.arc(agentX, agentY, cellW * 0.85, 0, Math.PI * 2);
    ctx.fill();

    ctx.save();
    ctx.translate(agentX, agentY);
    ctx.rotate(heading);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(cellW * 0.55, 0);
    ctx.lineTo(-cellW * 0.35, -cellW * 0.35);
    ctx.lineTo(-cellW * 0.15, 0);
    ctx.lineTo(-cellW * 0.35, cellW * 0.35);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Update Telemetry Panel & Dual Architecture Inspector
    updateTelemetry(currState, model, models);
  }

  function renderRaceMode(mapData, cellW, cellH) {
    const models = getModels();

    for (const k in models) {
      const m = models[k];
      const trace = m.trace;
      const clampedStep = Math.min(currentStep, trace.length - 1);
      const state = trace[clampedStep];

      // Draw Path
      ctx.strokeStyle = m.color;
      ctx.lineWidth = (k === 'adaptive') ? 3 : 1.5;
      ctx.beginPath();
      for (let i = 0; i <= clampedStep; i++) {
        const [r, c] = trace[i].pos;
        const x = (c + 0.5) * cellW;
        const y = (r + 0.5) * cellH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Draw Agent Dot
      const [ar, ac] = state.pos;
      const ax = (ac + 0.5) * cellW;
      const ay = (ar + 0.5) * cellH;

      ctx.fillStyle = m.color;
      ctx.beginPath();
      ctx.arc(ax, ay, (k === 'adaptive') ? cellW * 0.85 : cellW * 0.55, 0, Math.PI * 2);
      ctx.fill();

      // Update cached Leaderboard HUD item
      let item = leaderRowElements[k];
      if (!item) {
        item = document.createElement('div');
        item.className = 'leader-item';
        item.innerHTML = `
          <div>
            <span class="leader-dot" style="background: ${m.color}"></span>
            <strong>${m.name.split(' ')[0]}</strong>
          </div>
          <div class="leader-stats"></div>
        `;
        leaderRowElements[k] = item;
        leaderboardList.appendChild(item);
      }
      const statsEl = item.querySelector('.leader-stats');
      if (statsEl) {
        statsEl.textContent = `(${ar}, ${ac}) | ${state.cum_expansions.toLocaleString()} exp`;
      }
    }

    const adaptiveModel = models['adaptive'];
    if (adaptiveModel) {
      const clamped = Math.min(currentStep, adaptiveModel.trace.length - 1);
      updateTelemetry(adaptiveModel.trace[clamped], adaptiveModel, models);
    }
  }

  // Pre-rendered Barycentric Simplex Plot (Delta^2)
  function initSimplexBase() {
    if (!simplexCanvas) return;
    const w = simplexCanvas.width;
    const h = simplexCanvas.height;
    simplexBaseCanvas.width = w;
    simplexBaseCanvas.height = h;

    const pad = 22;
    const vTime = [w / 2, pad];
    const vEnergy = [pad + 12, h - pad];
    const vRisk = [w - pad - 12, h - pad];

    // Equilateral Simplex Triangle
    simplexBaseCtx.fillStyle = 'rgba(15, 23, 42, 0.7)';
    simplexBaseCtx.beginPath();
    simplexBaseCtx.moveTo(vTime[0], vTime[1]);
    simplexBaseCtx.lineTo(vEnergy[0], vEnergy[1]);
    simplexBaseCtx.lineTo(vRisk[0], vRisk[1]);
    simplexBaseCtx.closePath();
    simplexBaseCtx.fill();

    simplexBaseCtx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    simplexBaseCtx.lineWidth = 1.5;
    simplexBaseCtx.stroke();

    const cX = (vTime[0] + vEnergy[0] + vRisk[0]) / 3;
    const cY = (vTime[1] + vEnergy[1] + vRisk[1]) / 3;
    simplexBaseCtx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    simplexBaseCtx.setLineDash([2, 2]);
    simplexBaseCtx.beginPath();
    simplexBaseCtx.moveTo(vTime[0], vTime[1]); simplexBaseCtx.lineTo(cX, cY);
    simplexBaseCtx.moveTo(vEnergy[0], vEnergy[1]); simplexBaseCtx.lineTo(cX, cY);
    simplexBaseCtx.moveTo(vRisk[0], vRisk[1]); simplexBaseCtx.lineTo(cX, cY);
    simplexBaseCtx.stroke();
    simplexBaseCtx.setLineDash([]);

    simplexBaseCtx.fillStyle = 'rgba(255, 255, 255, 0.2)';
    simplexBaseCtx.beginPath();
    simplexBaseCtx.arc(cX, cY, 2.5, 0, Math.PI * 2);
    simplexBaseCtx.fill();

    simplexBaseCtx.font = 'bold 9px -apple-system, sans-serif';
    simplexBaseCtx.textAlign = 'center';
    simplexBaseCtx.textBaseline = 'bottom';
    simplexBaseCtx.fillStyle = '#38bdf8';
    simplexBaseCtx.fillText('TIME (Speed)', vTime[0], vTime[1] - 4);

    simplexBaseCtx.textAlign = 'left';
    simplexBaseCtx.textBaseline = 'top';
    simplexBaseCtx.fillStyle = '#f59e0b';
    simplexBaseCtx.fillText('ENERGY', vEnergy[0] - 8, vEnergy[1] + 4);

    simplexBaseCtx.textAlign = 'right';
    simplexBaseCtx.fillStyle = '#ec4899';
    simplexBaseCtx.fillText('RISK (Safety)', vRisk[0] + 8, vRisk[1] + 4);

    isSimplexBaseReady = true;
  }

  function renderSimplex(weights, trace) {
    if (!simplexCtx || !simplexCanvas) return;
    if (!isSimplexBaseReady) initSimplexBase();

    const w = simplexCanvas.width;
    const h = simplexCanvas.height;
    const pad = 22;
    const vTime = [w / 2, pad];
    const vEnergy = [pad + 12, h - pad];
    const vRisk = [w - pad - 12, h - pad];

    // Blit pre-rendered triangle base (1 draw call)
    simplexCtx.drawImage(simplexBaseCanvas, 0, 0);

    // Draw Weight Drift History
    if (trace && trace.length > 0) {
      simplexCtx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      simplexCtx.lineWidth = 1.5;
      simplexCtx.beginPath();
      const clamped = Math.min(currentStep, trace.length - 1);
      const startIdx = Math.max(0, clamped - 24);
      for (let i = startIdx; i <= clamped; i++) {
        const wt = trace[i].weights;
        const tx = wt[0] * vTime[0] + wt[1] * vEnergy[0] + wt[2] * vRisk[0];
        const ty = wt[0] * vTime[1] + wt[1] * vEnergy[1] + wt[2] * vRisk[1];
        if (i === startIdx) simplexCtx.moveTo(tx, ty);
        else simplexCtx.lineTo(tx, ty);
      }
      simplexCtx.stroke();
    }

    // Current Weight Point P
    const px = weights[0] * vTime[0] + weights[1] * vEnergy[0] + weights[2] * vRisk[0];
    const py = weights[0] * vTime[1] + weights[1] * vEnergy[1] + weights[2] * vRisk[1];

    simplexCtx.fillStyle = 'rgba(56, 189, 248, 0.35)';
    simplexCtx.beginPath();
    simplexCtx.arc(px, py, 9, 0, Math.PI * 2);
    simplexCtx.fill();

    simplexCtx.fillStyle = '#38bdf8';
    simplexCtx.beginPath();
    simplexCtx.arc(px, py, 4.5, 0, Math.PI * 2);
    simplexCtx.fill();

    simplexCtx.font = 'bold 9px monospace';
    simplexCtx.fillStyle = '#f8fafc';
    simplexCtx.textAlign = 'center';
    simplexCtx.fillText(`[${weights[0].toFixed(2)}, ${weights[1].toFixed(2)}, ${weights[2].toFixed(2)}]`, px, py - 9);
  }

  // Telemetry HUD & Dual Architecture Inspector Updating
  function updateTelemetry(state, model, models) {
    if (state.step === lastTelemetryStep) {
      return;
    }
    lastTelemetryStep = state.step;

    // Sound Triggering
    if (state.lookahead_H !== lastKnownGear) {
      playGearShiftSound(state.lookahead_H);
      lastKnownGear = state.lookahead_H;
    }
    playStepSound();

    // 1. Simulator Telemetry Panel
    hudGearVal.textContent = `H=${state.lookahead_H}`;
    if (state.lookahead_H === 0) {
      hudGearStatus.textContent = 'Cruising Gear (0 search overhead)';
      hudGearVal.style.color = '#38bdf8';
    } else if (state.lookahead_H === 4) {
      hudGearStatus.textContent = 'Medium Lookahead (Local obstacle)';
      hudGearVal.style.color = '#f59e0b';
    } else if (state.lookahead_H === 8) {
      hudGearStatus.textContent = 'Deep Lookahead (Escaping dead end)';
      hudGearVal.style.color = '#22c55e';
    }

    if (gearSlot0 && gearSlot4 && gearSlot8) {
      gearSlot0.classList.toggle('active', state.lookahead_H === 0);
      gearSlot4.classList.toggle('active', state.lookahead_H === 4);
      gearSlot8.classList.toggle('active', state.lookahead_H === 8);
    }

    hudExpansions.textContent = state.cum_expansions.toLocaleString();
    const fixed8 = models ? models['fixed_8'] : null;
    if (fixed8 && fixed8.trace && fixed8.trace.length > 0) {
      const f8FinalExp = fixed8.trace[fixed8.trace.length - 1].cum_expansions;
      if (f8FinalExp > 0) {
        const pctSaved = Math.max(0, ((f8FinalExp - state.cum_expansions) / f8FinalExp) * 100);
        hudSavings.textContent = `-${pctSaved.toFixed(1)}% vs H=8`;
      }
    } else if (isCustomGrid) {
      hudSavings.textContent = 'Scale-Invariant PPO';
    }

    if (hudDims) {
      const curW = isCustomGrid ? currentCustomW : 60;
      const curH = isCustomGrid ? currentCustomH : 60;
      hudDims.textContent = `${curW} × ${curH} (${(curW * curH).toLocaleString()} nodes)`;
    }

    hudPos.textContent = `(${state.pos[0]}, ${state.pos[1]})`;
    hudDist.textContent = `${state.dist_to_goal} cells`;

    const stagPct = Math.min(100, state.stagnation * 100);
    hudStagnationFill.style.width = `${stagPct}%`;
    hudStagnationVal.textContent = state.stagnation.toFixed(2);

    const w = state.weights;
    hudPrefTime.style.width = `${w[0] * 100}%`;
    hudPrefEnergy.style.width = `${w[1] * 100}%`;
    hudPrefRisk.style.width = `${w[2] * 100}%`;
    hudValTime.textContent = w[0].toFixed(2);
    hudValEnergy.textContent = w[1].toFixed(2);
    hudValRisk.textContent = w[2].toFixed(2);

    renderSimplex(state.weights, model ? model.trace : null);
    hudStatusBanner.textContent = state.status || 'Navigating...';

    // 2. DUAL ARCHITECTURE INSPECTOR WINDOW UPDATING
    if (state.wm) {
      const wm = state.wm;
      if (wmFeat0) wmFeat0.textContent = wm.features[0].toFixed(1);
      if (wmFeat1) wmFeat1.textContent = wm.features[1].toFixed(1);
      if (wmFeat2) wmFeat2.textContent = wm.features[2].toFixed(1);
      if (wmFeat3) wmFeat3.textContent = wm.features[3].toFixed(1);
      if (wmFeatElev) wmFeatElev.textContent = wm.features[4].toFixed(2);
      if (wmFeatHazard) wmFeatHazard.textContent = wm.features[5].toFixed(2);
      if (wmFeatSlope) wmFeatSlope.textContent = wm.features[6].toFixed(2);

      if (wmPredTime) wmPredTime.textContent = wm.pred_cost[0].toFixed(2);
      if (wmPredEnergy) wmPredEnergy.textContent = wm.pred_cost[1].toFixed(2);
      if (wmPredRisk) wmPredRisk.textContent = wm.pred_cost[2].toFixed(2);

      if (wmTrueTime) wmTrueTime.textContent = wm.true_cost[0].toFixed(2);
      if (wmTrueEnergy) wmTrueEnergy.textContent = wm.true_cost[1].toFixed(2);
      if (wmTrueRisk) wmTrueRisk.textContent = wm.true_cost[2].toFixed(2);

      if (wmUncertaintyVal) wmUncertaintyVal.textContent = wm.uncertainty.toFixed(4);
      if (wmUncFill) {
        const uncPct = Math.min(100, (wm.uncertainty / 0.30) * 100);
        wmUncFill.style.width = `${uncPct}%`;
      }

      if (wmOodBadge) {
        if (wm.is_ood) {
          wmOodBadge.textContent = '⚠️ OOD DRIFT SENSED';
          wmOodBadge.className = 'ood-badge ood-sensed';
        } else {
          wmOodBadge.textContent = 'IN-DISTRIBUTION';
          wmOodBadge.className = 'ood-badge in-dist';
        }
      }

      if (wm.member_preds && wm.member_preds.length >= 3) {
        if (wmMem0) wmMem0.textContent = `[${wm.member_preds[0].map(v => v.toFixed(2)).join(', ')}]`;
        if (wmMem1) wmMem1.textContent = `[${wm.member_preds[1].map(v => v.toFixed(2)).join(', ')}]`;
        if (wmMem2) wmMem2.textContent = `[${wm.member_preds[2].map(v => v.toFixed(2)).join(', ')}]`;
      }
    }

    if (state.rl) {
      const rl = state.rl;
      if (rlState0) rlState0.textContent = rl.meta_state[0].toFixed(2);
      if (rlState1) rlState1.textContent = rl.meta_state[1].toFixed(2);
      if (rlState2) rlState2.textContent = rl.meta_state[2].toFixed(2);
      if (rlState3) rlState3.textContent = rl.meta_state[3].toFixed(2);
      if (rlState4) rlState4.textContent = rl.meta_state[4].toFixed(2);
      if (rlState5) rlState5.textContent = rl.meta_state[5].toFixed(2);
      if (rlState6) rlState6.textContent = rl.meta_state[6].toFixed(2);
      if (rlState7) rlState7.textContent = rl.meta_state[7].toFixed(2);
      if (rlState8) rlState8.textContent = rl.meta_state[8].toFixed(2);
      if (rlState9) rlState9.textContent = rl.meta_state[9].toFixed(2);
      if (rlState10) rlState10.textContent = rl.meta_state[10].toFixed(2);

      const p0 = rl.action_probs[0];
      const p4 = rl.action_probs[1];
      const p8 = rl.action_probs[2];

      if (rlProbH0) rlProbH0.style.width = `${p0 * 100}%`;
      if (rlValH0) rlValH0.textContent = `${(p0 * 100).toFixed(1)}%`;

      if (rlProbH4) rlProbH4.style.width = `${p4 * 100}%`;
      if (rlValH4) rlValH4.textContent = `${(p4 * 100).toFixed(1)}%`;

      if (rlProbH8) rlProbH8.style.width = `${p8 * 100}%`;
      if (rlValH8) rlValH8.textContent = `${(p8 * 100).toFixed(1)}%`;

      if (rlCriticValue) rlCriticValue.textContent = rl.value_estimate.toFixed(4);
      if (rlDecisionReason) rlDecisionReason.textContent = rl.decision_reason;
    }
  }

  // Start Application on Load
  window.addEventListener('DOMContentLoaded', init);
})();
