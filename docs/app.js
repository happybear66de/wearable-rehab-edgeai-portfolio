/* ==========================================================================
   Guanxiong Wang: Technical Verification Dossier Interactive Engine
   100% Pure Vanilla JavaScript + HTML5 Canvas (Zero External Dependencies)
   ========================================================================== */

(function () {
  'use strict';

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------------
     1. Sticky Header Separation & Section Scrollspy
     ------------------------------------------------------------------------ */
  const headerEl = document.getElementById('site-header');
  const navLinks = Array.from(document.querySelectorAll('.nav-link'));
  const observedSections = navLinks
    .map((link) => {
      const id = link.getAttribute('href')?.slice(1);
      return id ? document.getElementById(id) : null;
    })
    .filter(Boolean);

  function updateHeaderScroll() {
    if (!headerEl) return;
    headerEl.classList.toggle('is-scrolled', window.scrollY > 12);
  }

  window.addEventListener('scroll', updateHeaderScroll, { passive: true });
  updateHeaderScroll();

  if ('IntersectionObserver' in window && observedSections.length > 0) {
    const spy = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length === 0) return;
        const activeId = visible[0].target.id;
        navLinks.forEach((link) => {
          const isMatch = link.getAttribute('href') === '#' + activeId;
          if (isMatch) {
            link.setAttribute('aria-current', 'true');
          } else {
            link.removeAttribute('aria-current');
          }
        });
      },
      { rootMargin: '-25% 0px -60% 0px', threshold: [0.1, 0.35, 0.6] }
    );
    observedSections.forEach((sec) => spy.observe(sec));
  }

  /* ------------------------------------------------------------------------
     Helper: High-DPI Canvas Setup
     ------------------------------------------------------------------------ */
  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(260, Math.round(rect.width));
    const height = Math.max(220, Math.round(rect.height));
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
  }

  function bindTablistKeyboard(container, onActivate) {
    const tabs = Array.from(container.querySelectorAll('[role="tab"]'));
    container.addEventListener('keydown', (e) => {
      const currentIdx = tabs.indexOf(document.activeElement);
      if (currentIdx === -1) return;
      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (currentIdx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (currentIdx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx !== -1) {
        e.preventDefault();
        tabs[nextIdx].focus();
        onActivate(tabs[nextIdx]);
      }
    });
  }

  /* ------------------------------------------------------------------------
     2. Widget 1: VDDA Ferrite Damping & Biosignal AFE Bode Explorer
     ------------------------------------------------------------------------ */
  const bodeCanvas = document.getElementById('bode-canvas');
  const bodeModeTabs = Array.from(document.querySelectorAll('[data-bode-mode]'));
  const vddaControlsEl = document.getElementById('vdda-controls');
  const afeControlsEl = document.getElementById('afe-controls');
  const rDampSlider = document.getElementById('r-damp-slider');
  const rDampOutput = document.getElementById('r-damp-output');
  const vddaPresetRadios = Array.from(document.querySelectorAll('input[name="vdda-preset"]'));
  const afeRSlider = document.getElementById('afe-r-slider');
  const afeROutput = document.getElementById('afe-r-output');
  const afeCSlider = document.getElementById('afe-c-slider');
  const afeCOutput = document.getElementById('afe-c-output');

  const bodeReadouts = {
    m1Label: document.getElementById('bode-m1-label'),
    m1Val: document.getElementById('bode-m1-val'),
    m2Label: document.getElementById('bode-m2-label'),
    m2Val: document.getElementById('bode-m2-val'),
    m3Label: document.getElementById('bode-m3-label'),
    m3Val: document.getElementById('bode-m3-val'),
    m4Label: document.getElementById('bode-m4-label'),
    m4Val: document.getElementById('bode-m4-val'),
    legend: document.getElementById('bode-legend'),
    formulaTag: document.getElementById('bode-formula-tag'),
  };

  let bodeMode = 'vdda';

  // Exact Rev 2.0 Ngspice 44.2 VDDA ferrite filter topology
  // FB1: L = 0.95 uH, R_DCR = 0.35 Ohm; C6 || C7 = 1.1 uF, ESR = 0.03 Ohm; R_load = 220 Ohm
  const VDDA_L = 0.95e-6;
  const VDDA_C = 1.1e-6;
  const VDDA_DCR = 0.35;
  const VDDA_ESR = 0.03;
  const VDDA_RLOAD = 220.0;

  function complexDiv(ar, ai, br, bi) {
    const denom = br * br + bi * bi;
    return [(ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom];
  }

  function complexParallel(ar, ai, br, bi) {
    // (A * B) / (A + B)
    const mr = ar * br - ai * bi;
    const mi = ar * bi + ai * br;
    return complexDiv(mr, mi, ar + br, ai + bi);
  }

  function evalVddaTF(freqHz, rSeriesTotal) {
    const w = 2 * Math.PI * freqHz;
    const zSerR = rSeriesTotal;
    const zSerI = w * VDDA_L;
    const zCapR = VDDA_ESR;
    const zCapI = -1.0 / (w * VDDA_C);
    const [zParR, zParI] = complexParallel(zCapR, zCapI, VDDA_RLOAD, 0);
    const [hr, hi] = complexDiv(zParR, zParI, zSerR + zParR, zSerI + zParI);
    const mag = Math.hypot(hr, hi);
    const magDb = 20 * Math.log10(Math.max(mag, 1e-12));
    let phaseDeg = (Math.atan2(hi, hr) * 180) / Math.PI;
    if (phaseDeg > 20) phaseDeg -= 360;
    return { magDb, phaseDeg };
  }

  function evalAfeTF(freqHz, r15Ohm, c17Farad) {
    const w = 2 * Math.PI * freqHz;
    const rEsr = 0.05;
    const rAdc = 1.0e6;
    const zCapR = rEsr;
    const zCapI = -1.0 / (w * c17Farad);
    const [zParR, zParI] = complexParallel(zCapR, zCapI, rAdc, 0);
    const [hr, hi] = complexDiv(zParR, zParI, r15Ohm + zParR, zParI);
    const mag = Math.hypot(hr, hi);
    const magDb = 20 * Math.log10(Math.max(mag, 1e-12));
    const phaseDeg = (Math.atan2(hi, hr) * 180) / Math.PI;
    return { magDb, phaseDeg };
  }

  function formatFreqTick(f) {
    if (f >= 1e6) return (f / 1e6).toFixed(0) + ' MHz';
    if (f >= 1e3) return (f / 1e3).toFixed(0) + ' kHz';
    return f.toFixed(0) + ' Hz';
  }

  function renderBodePlot() {
    if (!bodeCanvas) return;
    const { ctx, width, height } = setupCanvas(bodeCanvas);

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    const padL = 56;
    const padR = 18;
    const padT = 16;
    const padB = 30;
    const gap = 22;
    const plotW = width - padL - padR;
    const totalPlotH = height - padT - padB - gap;
    const magH = Math.round(totalPlotH * 0.6);
    const phH = totalPlotH - magH;
    const magTop = padT;
    const phTop = padT + magH + gap;

    const isVdda = bodeMode === 'vdda';
    const fMin = isVdda ? 1e3 : 10;
    const fMax = isVdda ? 5e7 : 1e5;
    const logMin = Math.log10(fMin);
    const logMax = Math.log10(fMax);

    const xOfF = (f) => padL + ((Math.log10(f) - logMin) / (logMax - logMin)) * plotW;

    const dbMin = isVdda ? -80 : -45;
    const dbMax = isVdda ? 12 : 5;
    const yOfDb = (db) => magTop + ((dbMax - db) / (dbMax - dbMin)) * magH;

    const phMin = isVdda ? -185 : -95;
    const phMax = 5;
    const yOfPh = (deg) => phTop + ((phMax - deg) / (phMax - phMin)) * phH;

    // Subtle shaded regions
    if (isVdda) {
      // Resonant transition band 80kHz - 300kHz
      const x1 = xOfF(8e4);
      const x2 = xOfF(3e5);
      ctx.fillStyle = 'rgba(217, 119, 6, 0.06)';
      ctx.fillRect(x1, magTop, x2 - x1, magH);
    } else {
      // sEMG passband 20 - 450 Hz
      const x1 = xOfF(20);
      const x2 = xOfF(450);
      ctx.fillStyle = 'rgba(0, 109, 112, 0.08)';
      ctx.fillRect(x1, magTop, x2 - x1, magH);
      ctx.fillRect(x1, phTop, x2 - x1, phH);
    }

    // Frequency grid lines
    const decades = isVdda
      ? [1e3, 1e4, 1e5, 1e6, 1e7]
      : [10, 100, 1e3, 1e4, 1e5];

    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
    ctx.textAlign = 'center';

    decades.forEach((dec) => {
      const x = xOfF(dec);
      ctx.strokeStyle = '#e6ecf2';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, magTop);
      ctx.lineTo(x, magTop + magH);
      ctx.moveTo(x, phTop);
      ctx.lineTo(x, phTop + phH);
      ctx.stroke();

      ctx.fillStyle = '#52657a';
      ctx.fillText(formatFreqTick(dec), x, height - 10);
    });

    // Horizontal grid lines (Magnitude)
    const dbTicks = isVdda ? [10, 0, -20, -40, -60, -80] : [0, -3, -15, -30, -45];
    ctx.textAlign = 'right';
    dbTicks.forEach((db) => {
      const y = yOfDb(db);
      ctx.strokeStyle = db === 0 || db === -3 ? '#cbd5e1' : '#eef2f6';
      ctx.lineWidth = 1;
      if (db === 0 || (!isVdda && db === -3)) ctx.setLineDash([4, 4]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#52657a';
      ctx.fillText(db + ' dB', padL - 7, y + 3.5);
    });

    // Horizontal grid lines (Phase)
    const phTicks = isVdda ? [0, -90, -180] : [0, -45, -90];
    phTicks.forEach((deg) => {
      const y = yOfPh(deg);
      ctx.strokeStyle = '#eef2f6';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = '#52657a';
      ctx.fillText(deg + '\u00b0', padL - 7, y + 3.5);
    });

    // Plot frames
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, magTop, plotW, magH);
    ctx.strokeRect(padL, phTop, plotW, phH);

    // Axis titles inside top-left corners
    ctx.textAlign = 'left';
    ctx.fillStyle = '#162b40';
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
    ctx.fillText('Magnitude |H(f)| (dB)', padL + 8, magTop + 14);
    ctx.fillText('Phase \u2220H(f) (deg)', padL + 8, phTop + 14);

    const N = 900;
    const freqs = [];
    for (let i = 0; i <= N; i++) {
      freqs.push(Math.pow(10, logMin + ((logMax - logMin) * i) / N));
    }

    if (isVdda) {
      const rSeries = parseFloat(rDampSlider.value);
      const r16 = Math.max(0, rSeries - VDDA_DCR);
      rDampOutput.textContent = `${rSeries.toFixed(2)} \u03a9 (R16=${r16.toFixed(2)} \u03a9)`;

      // Reference Rev 1.0 Undamped dashed curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, magTop, plotW, magH);
      ctx.clip();
      ctx.strokeStyle = '#c2410c';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      freqs.forEach((f, idx) => {
        const { magDb } = evalVddaTF(f, VDDA_DCR);
        const x = xOfF(f);
        const y = yOfDb(magDb);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Reference Phase dashed curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, phTop, plotW, phH);
      ctx.clip();
      ctx.strokeStyle = 'rgba(194, 65, 12, 0.5)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      freqs.forEach((f, idx) => {
        const { phaseDeg } = evalVddaTF(f, VDDA_DCR);
        const x = xOfF(f);
        const y = yOfPh(phaseDeg);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();

      // Active curve evaluation
      let peakDb = -Infinity;
      let peakFreq = fMin;
      const ptsMag = [];
      const ptsPh = [];
      freqs.forEach((f) => {
        const res = evalVddaTF(f, rSeries);
        ptsMag.push([xOfF(f), yOfDb(res.magDb)]);
        ptsPh.push([xOfF(f), yOfPh(res.phaseDeg)]);
        if (res.magDb > peakDb) {
          peakDb = res.magDb;
          peakFreq = f;
        }
      });

      const isPeaking = peakDb > 1.0;
      const activeColor = isPeaking ? '#b45309' : '#006d70';

      // 24 MHz HSE vertical marker
      const x24 = xOfF(24e6);
      const { magDb: db24 } = evalVddaTF(24e6, rSeries);
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x24, magTop);
      ctx.lineTo(x24, magTop + magH);
      ctx.moveTo(x24, phTop);
      ctx.lineTo(x24, phTop + phH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw active Magnitude curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, magTop, plotW, magH);
      ctx.clip();
      ctx.strokeStyle = activeColor;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ptsMag.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();

      // Highlight resonant peak point if peaking > 0.2 dB
      if (peakDb > 0.2) {
        const px = xOfF(peakFreq);
        const py = yOfDb(peakDb);
        ctx.fillStyle = activeColor;
        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fill();
        const peakTxt = `+${peakDb.toFixed(2)} dB @ ${(peakFreq / 1e3).toFixed(0)} kHz`;
        ctx.font = '600 11px ui-monospace, Menlo, Consolas, monospace';
        const tw = ctx.measureText(peakTxt).width;
        const tx = px + 8;
        const ty = Math.max(magTop + 18, py - 8);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
        ctx.fillRect(tx - 3, ty - 11, tw + 6, 15);
        ctx.fillStyle = activeColor;
        ctx.textAlign = 'left';
        ctx.fillText(peakTxt, tx, ty);
      }

      // Highlight 24 MHz rejection dot with clean top-right callout (zero curve overlap)
      const y24 = yOfDb(db24);
      ctx.fillStyle = '#162b40';
      ctx.beginPath();
      ctx.arc(x24, y24, 3.5, 0, Math.PI * 2);
      ctx.fill();
      const m24Txt = `24 MHz: ${db24.toFixed(1)} dB`;
      ctx.font = '600 11px ui-monospace, Menlo, Consolas, monospace';
      const tw24 = ctx.measureText(m24Txt).width;
      const bx24 = Math.min(padL + plotW - tw24 - 8, Math.max(padL + 8, x24 - tw24 - 8));
      const by24 = magTop + 26;
      ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
      ctx.fillRect(bx24 - 4, by24 - 11, tw24 + 8, 16);
      ctx.strokeStyle = '#dce3ec';
      ctx.lineWidth = 1;
      ctx.strokeRect(bx24 - 4, by24 - 11, tw24 + 8, 16);
      ctx.fillStyle = '#162b40';
      ctx.textAlign = 'left';
      ctx.fillText(m24Txt, bx24, by24 + 1);
      ctx.restore();

      // Draw active Phase curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, phTop, plotW, phH);
      ctx.clip();
      ctx.strokeStyle = activeColor;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ptsPh.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();
      ctx.restore();

      // Update live numerical readouts
      const z0 = Math.sqrt(VDDA_L / VDDA_C);
      const rEff = rSeries + VDDA_ESR;
      const qFactor = z0 / rEff;
      const zeta = 1 / (2 * qFactor);
      const dcDropMv = rSeries * 5.0; // at 5 mA ADC static load

      bodeReadouts.m1Label.textContent = 'Resonant peak gain';
      bodeReadouts.m1Val.textContent = (peakDb >= 0 ? '+' : '') + peakDb.toFixed(2) + ' dB';
      bodeReadouts.m1Val.className = 'readout-value ' + (isPeaking ? 'readout-value--warn' : 'readout-value--ok');

      bodeReadouts.m2Label.textContent = 'Quality factor Q / \u03b6';
      bodeReadouts.m2Val.textContent = `Q = ${qFactor.toFixed(2)} (\u03b6 = ${zeta.toFixed(2)})`;

      bodeReadouts.m3Label.textContent = '24 MHz HSE rejection';
      bodeReadouts.m3Val.textContent = `${db24.toFixed(2)} dB`;

      bodeReadouts.m4Label.textContent = 'DC drop @ 5 mA ADC';
      bodeReadouts.m4Val.textContent = `${dcDropMv.toFixed(1)} mV`;

      bodeReadouts.formulaTag.innerHTML = 'f<sub>0</sub> = 1 / (2&pi;&radic;LC) = 155.7 kHz';
    } else {
      // Biosignal AFE RC Anti-Aliasing Mode
      const r15 = parseFloat(afeRSlider.value);
      const c17nF = parseFloat(afeCSlider.value);
      const c17 = c17nF * 1e-9;
      afeROutput.textContent = r15 >= 1000 ? `${(r15 / 1000).toFixed(2)} k\u03a9` : `${r15.toFixed(0)} \u03a9`;
      afeCOutput.textContent = `${c17nF.toFixed(0)} nF`;

      const f3db = 1.0 / (2 * Math.PI * r15 * c17);
      const triseUs = 2.1972 * r15 * c17 * 1e6;
      const { magDb: db500 } = evalAfeTF(500, r15, c17);
      const { magDb: db10k } = evalAfeTF(10000, r15, c17);

      const ptsMag = [];
      const ptsPh = [];
      freqs.forEach((f) => {
        const res = evalAfeTF(f, r15, c17);
        ptsMag.push([xOfF(f), yOfDb(res.magDb)]);
        ptsPh.push([xOfF(f), yOfPh(res.phaseDeg)]);
      });

      // Vertical -3 dB marker
      if (f3db >= fMin && f3db <= fMax) {
        const xCut = xOfF(f3db);
        ctx.strokeStyle = '#c2410c';
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(xCut, magTop);
        ctx.lineTo(xCut, magTop + magH);
        ctx.moveTo(xCut, phTop);
        ctx.lineTo(xCut, phTop + phH);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Magnitude curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, magTop, plotW, magH);
      ctx.clip();
      ctx.strokeStyle = '#006d70';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ptsMag.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();

      if (f3db >= fMin && f3db <= fMax) {
        const xCut = xOfF(f3db);
        const yCut = yOfDb(-3.01);
        ctx.fillStyle = '#c2410c';
        ctx.beginPath();
        ctx.arc(xCut, yCut, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '600 11px ui-monospace, Menlo, Consolas, monospace';
        ctx.textAlign = xCut > padL + plotW * 0.65 ? 'right' : 'left';
        const offset = xCut > padL + plotW * 0.65 ? -8 : 8;
        ctx.fillText(`f_-3dB = ${f3db.toFixed(0)} Hz`, xCut + offset, yCut - 8);
      }

      ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
      ctx.fillStyle = '#005a5d';
      ctx.textAlign = 'left';
      ctx.fillText('sEMG passband (20-450 Hz)', xOfF(20) + 5, magTop + magH - 8);
      ctx.restore();

      // Phase curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, phTop, plotW, phH);
      ctx.clip();
      ctx.strokeStyle = '#006d70';
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ptsPh.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();
      ctx.restore();

      // Readouts
      bodeReadouts.m1Label.textContent = 'Cutoff frequency f_-3dB';
      bodeReadouts.m1Val.textContent = `${f3db.toFixed(1)} Hz`;
      bodeReadouts.m1Val.className = 'readout-value ' + (f3db >= 600 && f3db <= 4000 ? 'readout-value--ok' : 'readout-value--warn');

      bodeReadouts.m2Label.textContent = 'Passband @ 500 Hz';
      bodeReadouts.m2Val.textContent = `${db500.toFixed(2)} dB`;

      bodeReadouts.m3Label.textContent = 'Attenuation @ 10 kHz';
      bodeReadouts.m3Val.textContent = `${db10k.toFixed(2)} dB`;

      bodeReadouts.m4Label.textContent = '10-90% step rise time';
      bodeReadouts.m4Val.textContent = `${triseUs.toFixed(1)} \u00b5s`;

      bodeReadouts.formulaTag.innerHTML = 'f<sub>-3dB</sub> = 1 / (2&pi; R15 C17)';
    }
  }

  function setBodeMode(mode) {
    bodeMode = mode;
    bodeModeTabs.forEach((tab) => {
      tab.setAttribute('aria-selected', String(tab.dataset.bodeMode === mode));
    });
    vddaControlsEl.hidden = mode !== 'vdda';
    afeControlsEl.hidden = mode !== 'afe';

    if (mode === 'vdda') {
      bodeReadouts.legend.innerHTML =
        '<span class="legend-item"><span class="legend-swatch" style="background:#006d70"></span>Active transfer magnitude &amp; phase</span>' +
        '<span class="legend-item"><span class="legend-swatch legend-swatch--dashed" style="color:#c2410c"></span>Rev 1.0 undamped reference (+7.86 dB @ 150 kHz)</span>' +
        '<span class="legend-item"><span class="legend-swatch" style="background:#94a3b8"></span>24 MHz HSE clock marker</span>';
    } else {
      bodeReadouts.legend.innerHTML =
        '<span class="legend-item"><span class="legend-swatch" style="background:#006d70"></span>RC anti-aliasing magnitude &amp; phase</span>' +
        '<span class="legend-item"><span class="legend-swatch legend-swatch--dashed" style="color:#c2410c"></span>-3 dB cutoff frequency marker</span>' +
        '<span class="legend-item"><span class="legend-swatch" style="background:rgba(0,109,112,0.28)"></span>20-450 Hz sEMG band</span>';
    }
    renderBodePlot();
  }

  bodeModeTabs.forEach((tab) => {
    tab.addEventListener('click', () => setBodeMode(tab.dataset.bodeMode));
  });
  const bodeTablist = document.querySelector('[aria-label="Circuit mode selector"]');
  if (bodeTablist) bindTablistKeyboard(bodeTablist, (tab) => setBodeMode(tab.dataset.bodeMode));

  function syncPresetHighlight() {
    vddaPresetRadios.forEach((radio) => {
      const opt = radio.closest('.preset-option');
      if (opt) opt.classList.toggle('is-active', radio.checked);
    });
  }

  if (rDampSlider) {
    rDampSlider.addEventListener('input', () => {
      const val = parseFloat(rDampSlider.value);
      vddaPresetRadios.forEach((radio) => {
        radio.checked = Math.abs(parseFloat(radio.value) - val) < 0.01;
      });
      syncPresetHighlight();
      renderBodePlot();
    });
  }

  vddaPresetRadios.forEach((radio) => {
    radio.addEventListener('change', () => {
      if (radio.checked) {
        rDampSlider.value = radio.value;
        syncPresetHighlight();
        renderBodePlot();
      }
    });
  });
  syncPresetHighlight();

  if (afeRSlider) afeRSlider.addEventListener('input', renderBodePlot);
  if (afeCSlider) afeCSlider.addEventListener('input', renderBodePlot);

  /* ------------------------------------------------------------------------
     3. Widget 2: Dual-IMU Complementary Filter vs Gyro Drift Simulator
     ------------------------------------------------------------------------ */
  const imuCanvas = document.getElementById('imu-canvas');
  const imuBiasSlider = document.getElementById('imu-bias-slider');
  const imuBiasOutput = document.getElementById('imu-bias-output');
  const imuNoiseSlider = document.getElementById('imu-noise-slider');
  const imuNoiseOutput = document.getElementById('imu-noise-output');
  const imuAlphaSlider = document.getElementById('imu-alpha-slider');
  const imuAlphaOutput = document.getElementById('imu-alpha-output');
  const imuKiToggle = document.getElementById('imu-ki-toggle');
  const imuPlayToggle = document.getElementById('imu-play-toggle');

  const imuOut = {
    estRmse: document.getElementById('imu-est-rmse'),
    pearson: document.getElementById('imu-pearson'),
    accRmse: document.getElementById('imu-acc-rmse'),
    gyroRmse: document.getElementById('imu-gyro-rmse'),
    cutoffTag: document.getElementById('imu-cutoff-tag'),
  };

  // Pre-generate deterministic zero-mean unit Gaussian noise for 20s @ 200Hz (4000 samples)
  const IMU_FS = 200;
  const IMU_DT = 1 / IMU_FS;
  const IMU_DURATION = 20.0;
  const IMU_N = IMU_FS * IMU_DURATION;
  const STEADY_START = 3 * IMU_FS; // t >= 3.0 s

  function createGaussianArray(count, seed) {
    let s = seed >>> 0;
    const rand = () => {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return ((s >>> 0) + 1) / 4294967296;
    };
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i += 2) {
      const u1 = Math.max(1e-7, rand());
      const u2 = rand();
      const mag = Math.sqrt(-2.0 * Math.log(u1));
      arr[i] = mag * Math.cos(2 * Math.PI * u2);
      if (i + 1 < count) arr[i + 1] = mag * Math.sin(2 * Math.PI * u2);
    }
    return arr;
  }

  const noiseThighAx = createGaussianArray(IMU_N, 0xbeef2026);
  const noiseThighAz = createGaussianArray(IMU_N, 0x13572468);
  const noiseShankAx = createGaussianArray(IMU_N, 0x24681357);
  const noiseShankAz = createGaussianArray(IMU_N, 0x9e3779b9);
  const noiseGyroT = createGaussianArray(IMU_N, 0x7f4a7c15);
  const noiseGyroS = createGaussianArray(IMU_N, 0x4b9ace21);

  let imuData = null;
  let imuPlaying = !prefersReducedMotion;
  let imuSweepRatio = 1.0;
  let lastAnimTime = 0;

  if (imuPlayToggle) {
    imuPlayToggle.setAttribute('aria-pressed', String(imuPlaying));
    imuPlayToggle.textContent = imuPlaying ? 'Pause sweep' : 'Play sweep';
  }

  function simulateDualImu() {
    const bias = parseFloat(imuBiasSlider.value);
    const sigmaA = parseFloat(imuNoiseSlider.value);
    const alpha = parseFloat(imuAlphaSlider.value);
    const ki = imuKiToggle.checked ? 1.0 : 0.0;

    imuBiasOutput.textContent = `${bias.toFixed(2)} deg/s`;
    imuNoiseOutput.textContent = `${sigmaA.toFixed(2)} g`;
    const tau = (alpha * IMU_DT) / Math.max(1e-5, 1.0 - alpha);
    const fc = 1.0 / (2 * Math.PI * tau);
    imuAlphaOutput.textContent = `${alpha.toFixed(3)} (\u03c4=${tau.toFixed(2)} s)`;
    imuOut.cutoffTag.innerHTML = `f<sub>c</sub> = ${fc.toFixed(2)} Hz @ 200 Hz`;

    const trueKnee = new Float32Array(IMU_N);
    const rawAccKnee = new Float32Array(IMU_N);
    const rawGyroKnee = new Float32Array(IMU_N);
    const estKnee = new Float32Array(IMU_N);

    const thighBias = bias;
    const shankBias = -bias * (1.5 / 1.8); // Matches C++ Test 6 ratio (+1.8 / -1.5 deg/s)
    const gyroNoiseSigma = 0.35; // deg/s white MEMS noise
    const radToDeg = 180 / Math.PI;
    const degToRad = Math.PI / 180;

    let tEst = 0;
    let sEst = 0;
    let tBiasEst = 0;
    let sBiasEst = 0;
    let tGyroInt = 0;
    let sGyroInt = 0;

    for (let i = 0; i < IMU_N; i++) {
      const t = i * IMU_DT;
      const wSquat = 2 * Math.PI * 0.25; // 4 s per squat rep
      const phase = 0.5 * (1 - Math.cos(wSquat * t)); // 0 -> 1 -> 0
      const dPhase = 0.5 * wSquat * Math.sin(wSquat * t);

      const sway = 5.0 * Math.sin(2 * Math.PI * 0.1 * t);
      const dSway = 5.0 * 2 * Math.PI * 0.1 * Math.cos(2 * Math.PI * 0.1 * t);

      const tTrue = -65.0 * phase + sway;
      const sTrue = 25.0 * phase + sway;
      const tRate = -65.0 * dPhase + dSway;
      const sRate = 25.0 * dPhase + dSway;

      const kneeTrue = sTrue - tTrue;
      trueKnee[i] = kneeTrue;

      // Synthetic 6-axis measurements matching edsp mounting convention
      const tRad = tTrue * degToRad;
      const sRad = sTrue * degToRad;
      const tAx = -Math.sin(tRad) + sigmaA * noiseThighAx[i];
      const tAz = Math.cos(tRad) + sigmaA * noiseThighAz[i];
      const sAx = -Math.sin(sRad) + sigmaA * noiseShankAx[i];
      const sAz = Math.cos(sRad) + sigmaA * noiseShankAz[i];

      const tGy = tRate + thighBias + gyroNoiseSigma * noiseGyroT[i];
      const sGy = sRate + shankBias + gyroNoiseSigma * noiseGyroS[i];

      const tAccAng = Math.atan2(-tAx, tAz) * radToDeg;
      const sAccAng = Math.atan2(-sAx, sAz) * radToDeg;
      rawAccKnee[i] = sAccAng - tAccAng;

      if (i === 0) {
        tEst = tAccAng;
        sEst = sAccAng;
        tGyroInt = tTrue;
        sGyroInt = sTrue;
      } else {
        tGyroInt += tGy * IMU_DT;
        sGyroInt += sGy * IMU_DT;

        const tCorr = tGy - tBiasEst;
        tEst = alpha * (tEst + tCorr * IMU_DT) + (1 - alpha) * tAccAng;
        if (ki > 0) {
          tBiasEst -= ki * (tAccAng - tEst) * IMU_DT;
          tBiasEst = Math.max(-25, Math.min(25, tBiasEst));
        }

        const sCorr = sGy - sBiasEst;
        sEst = alpha * (sEst + sCorr * IMU_DT) + (1 - alpha) * sAccAng;
        if (ki > 0) {
          sBiasEst -= ki * (sAccAng - sEst) * IMU_DT;
          sBiasEst = Math.max(-25, Math.min(25, sBiasEst));
        }
      }

      rawGyroKnee[i] = sGyroInt - tGyroInt;
      estKnee[i] = sEst - tEst;
    }

    // Compute steady-state metrics (t >= 3 s)
    let sumEstSq = 0;
    let sumAccSq = 0;
    let sumGyroSq = 0;
    let meanTrue = 0;
    let meanEst = 0;
    const count = IMU_N - STEADY_START;

    for (let i = STEADY_START; i < IMU_N; i++) {
      const eEst = estKnee[i] - trueKnee[i];
      const eAcc = rawAccKnee[i] - trueKnee[i];
      const eGyro = rawGyroKnee[i] - trueKnee[i];
      sumEstSq += eEst * eEst;
      sumAccSq += eAcc * eAcc;
      sumGyroSq += eGyro * eGyro;
      meanTrue += trueKnee[i];
      meanEst += estKnee[i];
    }
    meanTrue /= count;
    meanEst /= count;

    let cov = 0;
    let varT = 0;
    let varE = 0;
    for (let i = STEADY_START; i < IMU_N; i++) {
      const dtT = trueKnee[i] - meanTrue;
      const dtE = estKnee[i] - meanEst;
      cov += dtT * dtE;
      varT += dtT * dtT;
      varE += dtE * dtE;
    }

    const estRmse = Math.sqrt(sumEstSq / count);
    const accRmse = Math.sqrt(sumAccSq / count);
    const gyroRmse = Math.sqrt(sumGyroSq / count);
    const r = cov / Math.sqrt(Math.max(1e-12, varT * varE));

    imuOut.estRmse.textContent = `${estRmse.toFixed(2)} deg`;
    imuOut.estRmse.className = 'readout-value ' + (estRmse < 2.0 ? 'readout-value--ok' : 'readout-value--warn');
    imuOut.pearson.textContent = r.toFixed(4);
    imuOut.accRmse.textContent = `${accRmse.toFixed(2)} deg`;
    imuOut.gyroRmse.textContent = `${gyroRmse.toFixed(2)} deg`;
    imuOut.gyroRmse.className = 'readout-value ' + (gyroRmse > 5.0 ? 'readout-value--warn' : 'readout-value--ok');

    imuData = { trueKnee, rawAccKnee, rawGyroKnee, estKnee };
  }

  function renderImuPlot() {
    if (!imuCanvas || !imuData) return;
    const { ctx, width, height } = setupCanvas(imuCanvas);

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    const padL = 52;
    const padR = 18;
    const padT = 16;
    const padB = 30;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const yMin = -45;
    const yMax = 115;
    const xOfIdx = (i) => padL + (i / (IMU_N - 1)) * plotW;
    const yOfDeg = (deg) => padT + ((yMax - deg) / (yMax - yMin)) * plotH;

    // Subtle 0-90 deg physiological squat range band
    ctx.fillStyle = 'rgba(0, 109, 112, 0.045)';
    ctx.fillRect(padL, yOfDeg(90), plotW, yOfDeg(0) - yOfDeg(90));

    // Grid lines (Time)
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
    ctx.textAlign = 'center';
    for (let t = 0; t <= 20; t += 4) {
      const x = padL + (t / IMU_DURATION) * plotW;
      ctx.strokeStyle = '#eef2f6';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = '#52657a';
      ctx.fillText(t + ' s', x, height - 10);
    }

    // Grid lines (Angle)
    ctx.textAlign = 'right';
    [-30, 0, 30, 60, 90].forEach((deg) => {
      const y = yOfDeg(deg);
      ctx.strokeStyle = deg === 0 || deg === 90 ? '#cbd5e1' : '#eef2f6';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = '#52657a';
      ctx.fillText(deg + '\u00b0', padL - 7, y + 3.5);
    });

    // Plot border
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Clip curves to plot box
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    const step = Math.max(2, Math.floor(IMU_N / Math.max(300, plotW)));

    const drawSeries = (arr, color, lineW, dash) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < IMU_N; i += step) {
        const x = xOfIdx(i);
        const y = yOfDeg(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    // 1. Raw noisy accelerometer (thin muted gray)
    drawSeries(imuData.rawAccKnee, 'rgba(148, 163, 184, 0.72)', 1.0);
    // 2. Drifting raw gyro integration (amber-orange)
    drawSeries(imuData.rawGyroKnee, '#c2410c', 1.7);
    // 3. EDSP complementary estimator (bold clinical teal)
    drawSeries(imuData.estKnee, '#006d70', 2.4);
    // 4. Ground truth squat trajectory (crisp dashed navy)
    drawSeries(imuData.trueKnee, '#162b40', 1.5, [5, 4]);

    // Real-time sweep cursor indicator when playing
    const cursorIdx = Math.min(IMU_N - 1, Math.max(0, Math.floor(imuSweepRatio * (IMU_N - 1))));
    const cx = xOfIdx(cursorIdx);
    ctx.strokeStyle = 'rgba(0, 109, 112, 0.35)';
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();

    // Live knee flexion point dot on EDSP trace
    const cy = yOfDeg(imuData.estKnee[cursorIdx]);
    ctx.fillStyle = '#006d70';
    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Small compact live cursor readout tag
    const labelText = `t=${(cursorIdx * IMU_DT).toFixed(1)}s  \u03b8=${imuData.estKnee[cursorIdx].toFixed(1)}\u00b0`;
    ctx.font = '600 11px ui-monospace, Menlo, Consolas, monospace';
    const textW = ctx.measureText(labelText).width;
    const boxX = cx + textW + 18 < padL + plotW ? cx + 8 : cx - textW - 18;
    const boxY = Math.max(padT + 6, Math.min(padT + plotH - 26, cy - 11));
    ctx.fillStyle = 'rgba(22, 43, 64, 0.88)';
    ctx.fillRect(boxX, boxY, textW + 10, 20);
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'left';
    ctx.fillText(labelText, boxX + 5, boxY + 13.5);

    ctx.restore();

    // Top-left chart title
    ctx.textAlign = 'left';
    ctx.fillStyle = '#162b40';
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
    ctx.fillText('Sagittal Knee Flexion Angle (deg) over 5 Squat Repetitions', padL + 8, padT + 14);
  }

  function stepImuAnimation(ts) {
    if (!lastAnimTime) lastAnimTime = ts;
    const dtSec = Math.min(0.05, (ts - lastAnimTime) / 1000);
    lastAnimTime = ts;

    if (imuPlaying) {
      imuSweepRatio = (imuSweepRatio + dtSec / 10.0) % 1.0; // 10 s sweep across 20 s record
      renderImuPlot();
      window.requestAnimationFrame(stepImuAnimation);
    }
  }

  function refreshImu() {
    simulateDualImu();
    renderImuPlot();
  }

  [imuBiasSlider, imuNoiseSlider, imuAlphaSlider].forEach((el) => {
    if (el) el.addEventListener('input', refreshImu);
  });
  if (imuKiToggle) imuKiToggle.addEventListener('change', refreshImu);

  if (imuPlayToggle) {
    imuPlayToggle.addEventListener('click', () => {
      imuPlaying = !imuPlaying;
      imuPlayToggle.setAttribute('aria-pressed', String(imuPlaying));
      imuPlayToggle.textContent = imuPlaying ? 'Pause sweep' : 'Play sweep';
      if (imuPlaying) {
        lastAnimTime = 0;
        window.requestAnimationFrame(stepImuAnimation);
      } else {
        imuSweepRatio = 0.62;
        renderImuPlot();
      }
    });
  }

  /* ------------------------------------------------------------------------
     4. Filterable Evidence Gallery & Native <dialog> Lightbox
     ------------------------------------------------------------------------ */
  const galleryTabs = Array.from(document.querySelectorAll('[data-gallery-filter]'));
  const galleryItems = Array.from(document.querySelectorAll('.evidence-item'));
  const lightbox = document.getElementById('evidence-lightbox');
  const lightboxStage = document.getElementById('lightbox-stage');
  const lightboxImg = document.getElementById('lightbox-img');
  const lightboxTitle = document.getElementById('lightbox-title');
  const lightboxDesc = document.getElementById('lightbox-desc');
  const lightboxMeta = document.getElementById('lightbox-meta');
  const lightboxPrev = document.getElementById('lightbox-prev');
  const lightboxNext = document.getElementById('lightbox-next');
  const lightboxClose = document.getElementById('lightbox-close');

  let activeLightboxItem = null;
  let lastTriggerButton = null;

  function applyGalleryFilter(category) {
    galleryTabs.forEach((tab) => {
      tab.setAttribute('aria-selected', String(tab.dataset.galleryFilter === category));
    });
    galleryItems.forEach((item) => {
      const show = category === 'all' || item.dataset.category === category;
      item.hidden = !show;
    });
  }

  galleryTabs.forEach((tab) => {
    tab.addEventListener('click', () => applyGalleryFilter(tab.dataset.galleryFilter));
  });
  const galleryTablist = document.querySelector('[aria-label="Filter evidence gallery by domain"]');
  if (galleryTablist) bindTablistKeyboard(galleryTablist, (tab) => applyGalleryFilter(tab.dataset.galleryFilter));

  function getVisibleItems() {
    return galleryItems.filter((item) => !item.hidden);
  }

  function populateLightbox(item) {
    if (!item) return;
    activeLightboxItem = item;
    const img = item.querySelector('img');
    const title = item.querySelector('.evidence-title')?.textContent || '';
    const metrics = item.querySelector('.evidence-metrics')?.textContent || '';
    const source = item.querySelector('.evidence-source')?.textContent || '';
    const isPcb = item.dataset.pcbSurface === 'true';

    lightboxTitle.textContent = title;
    lightboxImg.src = img.getAttribute('src');
    lightboxImg.alt = img.getAttribute('alt') || title;
    lightboxDesc.textContent = metrics;
    lightboxMeta.textContent = source;
    lightboxStage.classList.toggle('lightbox-stage--pcb', isPcb);
  }

  function stepLightbox(delta) {
    const visible = getVisibleItems();
    if (visible.length === 0) return;
    const idx = visible.indexOf(activeLightboxItem);
    const nextIdx = (idx + delta + visible.length) % visible.length;
    populateLightbox(visible[nextIdx]);
  }

  galleryItems.forEach((item) => {
    const trigger = item.querySelector('.evidence-trigger');
    if (!trigger) return;
    trigger.addEventListener('click', () => {
      lastTriggerButton = trigger;
      populateLightbox(item);
      if (lightbox && typeof lightbox.showModal === 'function') {
        lightbox.showModal();
      }
    });
  });

  if (lightboxPrev) lightboxPrev.addEventListener('click', () => stepLightbox(-1));
  if (lightboxNext) lightboxNext.addEventListener('click', () => stepLightbox(1));
  if (lightboxClose) lightboxClose.addEventListener('click', () => lightbox.close());

  // Backdrop click fallback for browsers without native closedby="any"
  if (lightbox) {
    lightbox.addEventListener('click', (e) => {
      if (e.target === lightbox) {
        lightbox.close();
      }
    });

    lightbox.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepLightbox(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepLightbox(1);
      }
    });

    lightbox.addEventListener('close', () => {
      if (lastTriggerButton && typeof lastTriggerButton.focus === 'function') {
        lastTriggerButton.focus();
      }
    });
  }

  /* ------------------------------------------------------------------------
     5. Verification Matrix Tab Switcher
     ------------------------------------------------------------------------ */
  const verifyTablist = document.querySelector('[aria-label="Verification table view"]');
  const verifyTabs = verifyTablist ? Array.from(verifyTablist.querySelectorAll('[role="tab"]')) : [];
  const verifyPanels = verifyTabs
    .map((tab) => document.getElementById(tab.getAttribute('aria-controls')))
    .filter(Boolean);

  function activateVerifyTab(activeTab) {
    verifyTabs.forEach((tab) => {
      const selected = tab === activeTab;
      tab.setAttribute('aria-selected', String(selected));
    });
    const targetId = activeTab.getAttribute('aria-controls');
    verifyPanels.forEach((panel) => {
      panel.hidden = panel.id !== targetId;
    });
  }

  verifyTabs.forEach((tab) => {
    tab.addEventListener('click', () => activateVerifyTab(tab));
  });
  if (verifyTablist) bindTablistKeyboard(verifyTablist, activateVerifyTab);

  /* ------------------------------------------------------------------------
     6. Initial Render & Responsive ResizeObserver
     ------------------------------------------------------------------------ */
  simulateDualImu();
  renderBodePlot();
  renderImuPlot();

  if (imuPlaying) {
    imuSweepRatio = 0.25;
    window.requestAnimationFrame(stepImuAnimation);
  } else {
    imuSweepRatio = 0.62;
    renderImuPlot();
  }

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => {
      renderBodePlot();
      renderImuPlot();
    });
    if (bodeCanvas) ro.observe(bodeCanvas);
    if (imuCanvas) ro.observe(imuCanvas);
  } else {
    window.addEventListener('resize', () => {
      renderBodePlot();
      renderImuPlot();
    });
  }
})();
