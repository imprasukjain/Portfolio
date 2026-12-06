/*
 * Diffusion particle field.
 *
 * Every particle has a clean position x0 (a point inside the letterforms) and a
 * fixed Gaussian sample eps. Its position at noise level t follows the closed-form
 * DDPM forward process with a cosine schedule (Nichol & Dhariwal, 2021):
 *
 *     x_t = sqrt(abar(t)) * x0 + sqrt(1 - abar(t)) * eps,   abar(t) = cos^2(t * pi / 2)
 *
 * so the two square roots are just cos(t * pi / 2) and sin(t * pi / 2). The shaders
 * never call sqrt(): some GPUs compute it as x * inversesqrt(x), which turns
 * sqrt(0) into NaN and made every fully denoised particle disappear.
 *
 * Sweeping t from 1 to 0 replays the reverse process; scrolling pushes t back up.
 * Colour encodes each particle's own t on the magma colormap.
 */
(function () {
  'use strict';

  var root = document.documentElement;
  var canvas = document.getElementById('field');
  var stepEl = document.getElementById('step');
  var hero = document.querySelector('.hero');
  var contact = document.getElementById('contact');
  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  function fail() {
    root.classList.add('no-webgl');
    root.classList.remove('has-webgl');
  }

  if (!canvas) return;
  var gl = canvas.getContext('webgl', {
    alpha: true,
    antialias: false,
    premultipliedAlpha: true,
    powerPreference: 'high-performance'
  });
  if (!gl) { fail(); return; }
  root.classList.add('has-webgl');

  var VERT = [
    'precision highp float;',
    'attribute vec2 aA;',
    'attribute vec2 aB;',
    'attribute vec2 aEps;',
    'attribute vec2 aEps2;',
    'attribute vec4 aRand;',
    'uniform vec2 uRes;',
    'uniform vec2 uScale;',
    'uniform vec2 uOffA;',
    'uniform vec2 uOffB;',
    'uniform float uShape;',
    'uniform float uT;',
    'uniform float uK;',
    'uniform float uTime;',
    'uniform float uDim;',
    'uniform float uDpr;',
    'uniform float uSize;',
    'uniform vec3 uMouse[16];',
    'varying vec3 vCol;',
    'varying float vAlpha;',
    '',
    'vec3 magma(float t) {',
    '  const vec3 c0 = vec3(-0.002136485053939582, -0.000749655052795221, -0.005386127855323933);',
    '  const vec3 c1 = vec3(0.2516605407371642, 0.6775232436837668, 2.494026599312351);',
    '  const vec3 c2 = vec3(8.353717279216625, -3.577719514958484, 0.3144679030132573);',
    '  const vec3 c3 = vec3(-27.66873308576866, 14.26473078096533, -13.64921318813922);',
    '  const vec3 c4 = vec3(52.17613981234068, -27.94360607168351, 12.94416944238394);',
    '  const vec3 c5 = vec3(-50.76852536473588, 29.04658282127291, 4.23415299384598);',
    '  const vec3 c6 = vec3(18.65570506591883, -11.48977351997711, -5.601961508734096);',
    '  return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), 0.0, 1.0);',
    '}',
    '',
    'void main() {',
    '  vec2 x0 = mix(aA + uOffA, aB + uOffB, uShape);',
    // Staggered per-particle timestep: some particles resolve before others.
    '  float t = clamp(uT * (1.0 + uK) - aRand.x * uK, 0.0, 1.0);',
    // Cursor trail adds local noise (only where the field is clean enough to notice).
    '  float heat = 0.0;',
    '  for (int i = 0; i < 16; i++) {',
    '    vec2 d = x0 - uMouse[i].xy;',
    '    heat += uMouse[i].z * exp(-dot(d, d) / 18000.0);',
    '  }',
    '  heat = min(heat, 1.0) * (1.0 - t);',
    '  float th = t * 1.5707963;',
    '  float sa = cos(th);',
    '  float sn = sin(th);',
    '  vec2 p = sa * x0 + sn * aEps * uScale;',
    '  p += aEps2 * heat * 150.0;',
    '  float wob = 0.5 + 9.0 * sn + 6.0 * heat;',
    '  p += vec2(sin(uTime * 1.3 + aRand.w * 6.2831), cos(uTime * 1.1 + aRand.w * 9.17)) * wob;',
    '  vec2 clip = p / (uRes * 0.5);',
    '  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);',
    '  float clean = (1.0 - t) * (1.0 - 0.8 * heat);',
    '  vCol = magma(mix(0.3 + 0.36 * aRand.y, 0.8 + 0.2 * aRand.y, clean));',
    '  vAlpha = mix(0.55, 0.78, clean) * uDim;',
    '  gl_PointSize = mix(1.5, 1.9, clean) * (0.75 + 0.6 * aRand.z) * uSize * uDpr;',
    '}'
  ].join('\n');

  var FRAG = [
    'precision mediump float;',
    'varying vec3 vCol;',
    'varying float vAlpha;',
    'void main() {',
    '  vec2 c = gl_PointCoord - 0.5;',
    '  float r2 = dot(c, c);',
    '  float a = (1.0 - smoothstep(0.1024, 0.25, r2)) * vAlpha;',
    '  gl_FragColor = vec4(vCol * a, a);',
    '}'
  ].join('\n');

  function compile(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.warn(gl.getShaderInfoLog(s));
      return null;
    }
    return s;
  }
  var vs = compile(gl.VERTEX_SHADER, VERT);
  var fs = compile(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) { fail(); return; }
  var prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { fail(); return; }
  gl.useProgram(prog);

  var loc = {};
  ['aA', 'aB', 'aEps', 'aEps2', 'aRand'].forEach(function (n) { loc[n] = gl.getAttribLocation(prog, n); });
  ['uRes', 'uScale', 'uOffA', 'uOffB', 'uShape', 'uT', 'uK', 'uTime', 'uDim', 'uDpr', 'uSize', 'uMouse']
    .forEach(function (n) { loc[n] = gl.getUniformLocation(prog, n); });

  var buffer = gl.createBuffer();
  var STRIDE = 12; // floats per particle
  var count = 0;
  var W = 0, H = 0, dpr = 1;
  var sampledWidth = -1, sampledHeight = -1;

  // ---- Sampling points inside text --------------------------------------
  var DISPLAY_FONT = '"Anybody", "Helvetica Neue", Arial, sans-serif';

  var stretch = 'extra-expanded';
  function setFont(ctx, size) {
    ctx.font = '820 ' + stretch + ' ' + size + 'px ' + DISPLAY_FONT;
    if ('fontStretch' in ctx) ctx.fontStretch = stretch;
  }

  // Lay out lines of text centred at (0, cy) within a box of maxW x maxH (CSS px)
  // and return n points spread evenly over the filled pixels.
  function sampleText(lines, maxW, maxH, cy, n) {
    var cw = Math.ceil(W), ch = Math.ceil(H);
    var c = document.createElement('canvas');
    c.width = cw; c.height = ch;
    var ctx = c.getContext('2d', { willReadFrequently: true });
    setFont(ctx, 100);
    var widest = 0;
    lines.forEach(function (l) { widest = Math.max(widest, ctx.measureText(l).width); });
    var lineH = 0.92; // in em
    var size = Math.min(100 * maxW / widest, maxH / (lines.length * lineH));
    setFont(ctx, size);
    ctx.fillStyle = '#fff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    var top = ch / 2 + cy - (lines.length - 1) * size * lineH / 2;
    lines.forEach(function (l, i) { ctx.fillText(l, cw / 2, top + i * size * lineH); });

    var img = ctx.getImageData(0, 0, cw, ch).data;
    var filled = 0;
    for (var i = 3; i < img.length; i += 4) if (img[i] > 127) filled++;
    if (!filled) return null;

    // Jittered grid gives an even, blue-noise-like spread.
    var g = Math.sqrt(filled / n);
    var pts = [];
    for (var y = 0; y < ch; y += g) {
      for (var x = 0; x < cw; x += g) {
        var px = Math.floor(x + Math.random() * g);
        var py = Math.floor(y + Math.random() * g);
        if (px >= cw || py >= ch) continue;
        if (img[(py * cw + px) * 4 + 3] > 127) pts.push(px - cw / 2, py - ch / 2);
      }
    }
    // Trim or pad to exactly n points.
    var have = pts.length / 2;
    var out = new Float32Array(n * 2);
    var order = shuffle(range(have));
    for (var k = 0; k < n; k++) {
      var j = order[k % have];
      var jitter = k >= have ? g * 0.5 : 0;
      out[k * 2] = pts[j * 2] + (Math.random() - 0.5) * jitter;
      out[k * 2 + 1] = pts[j * 2 + 1] + (Math.random() - 0.5) * jitter;
    }
    return out;
  }

  function range(n) { var a = new Array(n); for (var i = 0; i < n; i++) a[i] = i; return a; }
  function shuffle(a) {
    for (var i = a.length - 1; i > 0; i--) {
      var j = Math.floor(Math.random() * (i + 1));
      var t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a;
  }
  function gauss() {
    var u = 1 - Math.random(), v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  var heroCy = 0, contactCy = 0;

  function build() {
    var narrow = W < 700;
    // Wide letters on wide screens; on a phone a narrower cut lets the name grow taller.
    stretch = narrow ? 'normal' : 'extra-expanded';
    var n = Math.round(Math.min(26000, Math.max(8000, (W * H) / 58)));
    heroCy = -H * (narrow ? 0.12 : 0.08);
    contactCy = -H * (narrow ? 0.25 : 0.21);
    var a = sampleText(narrow ? ['Prasuk', 'Jain'] : ['Prasuk Jain'],
      W * (narrow ? 0.86 : 0.84), H * (narrow ? 0.4 : 0.36), heroCy, n);
    var b = sampleText(['hello'], W * (narrow ? 0.8 : 0.6), H * (narrow ? 0.22 : 0.3), contactCy, n);
    if (!a || !b) return false;

    var data = new Float32Array(n * STRIDE);
    for (var i = 0; i < n; i++) {
      var o = i * STRIDE;
      data[o] = a[i * 2]; data[o + 1] = a[i * 2 + 1];
      data[o + 2] = b[i * 2]; data[o + 3] = b[i * 2 + 1];
      data[o + 4] = gauss(); data[o + 5] = gauss();
      data[o + 6] = gauss(); data[o + 7] = gauss();
      data[o + 8] = Math.random(); data[o + 9] = Math.random();
      data[o + 10] = Math.random(); data[o + 11] = Math.random();
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    var bytes = 4;
    function attr(name, size, offset) {
      gl.enableVertexAttribArray(loc[name]);
      gl.vertexAttribPointer(loc[name], size, gl.FLOAT, false, STRIDE * bytes, offset * bytes);
    }
    attr('aA', 2, 0); attr('aB', 2, 2); attr('aEps', 2, 4); attr('aEps2', 2, 6); attr('aRand', 4, 8);
    count = n;
    sampledWidth = W; sampledHeight = H;
    return true;
  }

  function measure() {
    W = window.innerWidth;
    H = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
  }

  // ---- Cursor trail ---------------------------------------------------
  var TRAIL = 16;
  var trail = new Float32Array(TRAIL * 3);
  var trailHead = 0;
  var lastX = 1e9, lastY = 1e9;

  function onPointer(e) {
    var x = e.clientX - W / 2, y = e.clientY - H / 2;
    var dx = x - lastX, dy = y - lastY;
    if (dx * dx + dy * dy < 14 * 14) return;
    lastX = x; lastY = y;
    var o = trailHead * 3;
    trail[o] = x; trail[o + 1] = y; trail[o + 2] = 0.6;
    trailHead = (trailHead + 1) % TRAIL;
  }
  window.addEventListener('pointermove', onPointer, { passive: true });
  window.addEventListener('pointerdown', onPointer, { passive: true });

  // ---- Timeline -------------------------------------------------------
  var INTRO_MS = 3200;
  var introStart = -1;
  var shape = 0;
  var shown = 1; // the timestep actually drawn; eases toward the target
  var lastFrame = 0;

  function smoothstep(a, b, x) {
    var t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  }

  function frame(now) {
    requestAnimationFrame(frame);
    var dt = lastFrame ? Math.min(0.05, (now - lastFrame) / 1000) : 0.016;
    lastFrame = now;
    var still = reduceMotion.matches;

    if (introStart < 0) introStart = now;
    var introT = still ? 0 : 1 - smoothstep(0, 1, (now - introStart) / INTRO_MS);

    var heroH = hero ? hero.offsetHeight : H;
    var heroP = Math.max(0, window.scrollY / heroH);
    var tScroll = smoothstep(0.02, 0.8, heroP);

    var q = 0;
    if (contact) {
      var r = contact.getBoundingClientRect();
      q = Math.min(1, Math.max(0, 1 - r.top / H));
    }
    var tContact = 1 - smoothstep(0.3, 0.92, q);

    var target = Math.max(introT, tScroll);
    if (q > 0) target = Math.min(target, tContact);

    // Swap the target shape only while the field is pure noise, so the swap is
    // invisible: exactly how a sampler starts a new image from noise. A jump
    // (say, a click on Contact) first pushes the field back to noise.
    var wantShape = q > 0.12 ? 1 : 0;
    if (wantShape !== shape) {
      if (still || shown > 0.995) shape = wantShape;
      else target = 1;
    }
    if (still) shown = target;
    else {
      var rate = target > shown ? 7 : 3.2;
      shown += (target - shown) * (1 - Math.exp(-dt * rate));
      if (Math.abs(target - shown) < 0.0005) shown = target;
    }
    var T = shown;

    var mid = Math.min(smoothstep(0.1, 0.9, heroP), 1 - smoothstep(0.3, 0.92, q));
    var dim = 1 - 0.62 * mid;
    if (still) canvas.style.opacity = mid > 0.5 ? '0' : '1';

    var decay = Math.exp(-dt * 2.4);
    for (var i = 0; i < TRAIL; i++) trail[i * 3 + 2] *= decay;

    var drift = -Math.min(window.scrollY, heroH) * 0.25;

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    gl.uniform2f(loc.uRes, W, H);
    gl.uniform2f(loc.uScale, W * 0.34, H * 0.36);
    gl.uniform2f(loc.uOffA, 0, drift);
    gl.uniform2f(loc.uOffB, 0, 0);
    gl.uniform1f(loc.uShape, shape);
    gl.uniform1f(loc.uT, T);
    gl.uniform1f(loc.uK, 0.35);
    gl.uniform1f(loc.uTime, still ? 0 : now / 1000);
    gl.uniform1f(loc.uDim, dim);
    gl.uniform1f(loc.uDpr, dpr);
    gl.uniform1f(loc.uSize, W < 700 ? 1.1 : 1.25);
    gl.uniform3fv(loc.uMouse, trail);
    gl.drawArrays(gl.POINTS, 0, count);

    if (stepEl) {
      var s = String(Math.round(T * 1000));
      if (stepEl.textContent !== s) stepEl.textContent = s;
    }
  }

  var resizeTimer = 0;
  function onResize() {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      measure();
      // Mobile browsers resize the viewport as the address bar slides; only
      // resample the letterforms when the layout really changed.
      if (Math.abs(W - sampledWidth) > 2 || Math.abs(H - sampledHeight) > 160) build();
    }, 150);
  }
  window.addEventListener('resize', onResize);

  function fontsReady() {
    if (!document.fonts || !document.fonts.load) return Promise.resolve();
    var load = document.fonts.load('820 extra-expanded 100px "Anybody"');
    var timeout = new Promise(function (res) { setTimeout(res, 2500); });
    return Promise.race([load, timeout]).catch(function () {});
  }

  fontsReady().then(function () {
    measure();
    if (!build()) { fail(); return; }
    requestAnimationFrame(frame);
  });
})();
