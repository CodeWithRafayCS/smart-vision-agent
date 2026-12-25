// Native Three.js port of MIRA's particle core, orbiting glowing light lines,
// smoke, star dust, floating motes, far violet ribbons, and ring neon/spill glow.
// Zero extra dependencies — runs natively on Three.js + React 19.
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { hideWhileLost } from "../../mira/glLoss";
import { dial, MAX_GRAINS, MAX_LINES } from "../../mira/miraDial";
import { getMiraStage } from "../../mira/miraStage";
import { readOrbScreen } from "../../mira/orbScreen";
import { orbWorld } from "../../mira/orbWorld";
import { ADD_RGB_ONLY, createDust, stepDust } from "../../mira/ribbonDust";
import { getVoiceEnergy } from "../../mira/voiceEnergy";
import type { HudState } from "./MiraField";

const SEG = 192;
const CAM_Z = 4.8;
const HALF_H = CAM_Z * Math.tan((25 * Math.PI) / 180);
const TAU = Math.PI * 2;
const rad = (deg: number) => (deg * Math.PI) / 180;
const frac = (x: number) => x - Math.floor(x);
const hash = (i: number, k: number) => frac(Math.sin(i * 12.9898 + k * 78.233 + 4.1) * 43758.5453);

const lineVS = `
  attribute vec3 aDir;
  uniform vec2 uRes;
  uniform float uHalfPx;
  uniform float uOrbZ;
  varying vec2 vUv;
  varying float vZ;
  void main() {
    vUv = uv;
    vZ = position.z - uOrbZ;
    mat4 pm = projectionMatrix * modelViewMatrix;
    vec4 c0 = pm * vec4(position, 1.0);
    vec4 c1 = pm * vec4(position + aDir, 1.0);
    vec2 dv = (c1.xy / c1.w - c0.xy / c0.w) * uRes;
    float l = length(dv);
    vec2 dir = l > 1e-5 ? dv / l : vec2(1.0, 0.0);
    c0.xy += vec2(-dir.y, dir.x) * uv.y * uHalfPx * 2.0 / uRes * c0.w;
    gl_Position = c0;
  }
`;

const common = `
  precision highp float;
  uniform float uTime, uOpacity, uSeed, uCross, uRw;
  uniform vec2 uOrbPx;
  uniform float uOrbR;
  varying vec2 vUv;
  varying float vZ;
  float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash2(i), hash2(i + vec2(1.0, 0.0)), f.x), mix(hash2(i + vec2(0.0, 1.0)), hash2(i + vec2(1.0, 1.0)), f.x), f.y);
  }
  float lit() {
    vec2 c = vec2(cos(vUv.x * 6.28318), sin(vUv.x * 6.28318));
    float a = noise(c * 1.6 + uSeed + vec2(uTime * 0.050, -uTime * 0.035));
    float b = noise(c * 4.1 + uSeed * 1.7 + vec2(-uTime * 0.080, uTime * 0.060));
    return smoothstep(0.28, 0.82, a * 0.65 + b * 0.35);
  }
  float ringMask() {
    float inner = mix(0.97, uCross, smoothstep(-0.15, 0.35, vZ));
    return smoothstep(uOrbR * inner, uOrbR * (inner + 0.2), distance(gl_FragCoord.xy, uOrbPx));
  }
  float depthLight() { return mix(0.45, 1.15, smoothstep(-0.9, 0.9, vZ / max(uRw, 1e-4))); }
`;

const coreFS =
  common +
  `
  uniform float uGlow, uGlowVar, uCoreFrac, uGold;
  uniform float uHot, uHotK, uHotStrength;
  void main() {
    float v = abs(vUv.y);
    float wire = exp(-pow(v / max(uCoreFrac, 0.01), 2.0));
    float halo = exp(-v * v * 7.0) * 0.14;
    float p = lit();
    float b = mix(1.0, 0.07 + pow(p, 1.7) * 2.1, uGlowVar);
    vec3 violet = vec3(0.50, 0.20, 1.0), magenta = vec3(0.88, 0.38, 1.0), white = vec3(1.5, 1.25, 1.7);
    vec3 warm = vec3(1.0, 0.56, 0.22);
    vec3 col = mix(mix(violet, magenta, p), warm * 0.85, uGold) * b;
    col += white * smoothstep(0.62, 1.0, p) * 0.55 * uGlowVar * (1.0 - 0.5 * uGold);
    float d = abs(vUv.x - uHot); d = min(d, 1.0 - d);
    col += white * exp(-d * d * uHotK) * uHotStrength;
    col += vec3(0.85, 0.60, 1.0) * exp(-d * d * uHotK * 0.2) * 0.20 * uHotStrength;
    gl_FragColor = vec4(col * (wire + halo) * uGlow * depthLight(), ringMask() * uOpacity);
  }
`;

const smokeFS =
  common +
  `
  uniform float uSmoke;
  void main() {
    float v = vUv.y;
    float fall = max(0.0, exp(-v * v * 3.2) - 0.0408) / 0.9592;
    vec2 c = vec2(cos(vUv.x * 6.28318), sin(vUv.x * 6.28318)) * 2.7;
    vec2 q = c + vec2(v * 0.9, -v * 0.7) + uSeed * 2.3;
    float w = noise(q + vec2(uTime * 0.045, uTime * 0.03)) * 0.62 + noise(q * 2.3 - vec2(uTime * 0.06, -uTime * 0.04)) * 0.38;
    w = smoothstep(0.32, 0.80, w);
    vec3 col = mix(vec3(0.34, 0.12, 0.85), vec3(0.62, 0.26, 1.0), w);
    float a = fall * w * (0.30 + 0.70 * lit()) * uSmoke * 0.34 * depthLight();
    gl_FragColor = vec4(col * a, ringMask() * uOpacity);
  }
`;

const ringGlowVS = `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const ringGlowFS = `
  precision highp float;
  uniform float uOpacity, uTime, uVoice, uTalk, uNeon, uNeonW, uSpill;
  uniform vec2 uOrbPx;
  uniform float uOrbR;
  void main() {
    float d = distance(gl_FragCoord.xy, uOrbPx) / max(uOrbR, 1.0);
    float neon = exp(-pow((d - 1.0) * uOrbR / max(1.0, uNeonW + 1.2 * uVoice), 2.0));
    float outer = smoothstep(1.6, 1.0, d) * step(1.0, d);
    vec3 white = vec3(1.4, 1.3, 1.5), violet = vec3(0.60, 0.28, 1.0);
    vec3 col = white * neon * uNeon * (0.9 + 0.7 * uVoice)
             + violet * outer * outer * uSpill * (0.18 + 0.20 * uVoice + 0.05 * uTalk) * (0.9 + 0.1 * sin(uTime * 0.5));
    gl_FragColor = vec4(col, uOpacity);
  }
`;

const ribbonVS = `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;
const ribbonFS = `
  precision highp float;
  uniform float uTime, uOpacity, uEnergy, uSeed;
  uniform vec2 uOrbPx;
  uniform float uOrbR;
  varying vec2 vUv;
  float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash2(i), hash2(i + vec2(1.0, 0.0)), f.x), mix(hash2(i + vec2(0.0, 1.0)), hash2(i + vec2(1.0, 1.0)), f.x), f.y);
  }
  float fbm3(vec2 p) { float v = 0.0, a = 0.5; for (int i = 0; i < 3; i++) { v += a * noise(p); p = p * 2.03 + vec2(17.1, 9.2); a *= 0.5; } return v; }
  void main() {
    float bright = 1.0 - smoothstep(0.0, 0.16, vUv.y);
    float body = (1.0 - smoothstep(0.10, 0.95, vUv.y)) * 0.55 + 0.10;
    float endFade = smoothstep(0.0, 0.14, vUv.x) * (1.0 - smoothstep(0.86, 1.0, vUv.x));
    vec2 q = vec2(vUv.x * 9.0 + uSeed, vUv.y * 2.5);
    float f = fbm3(q + vec2(uTime * 0.05, -uTime * 0.03));
    float fold = pow(1.0 - abs(f * 2.0 - 1.0), 8.0);
    float holes = smoothstep(0.25, 0.65, fbm3(q * 0.7 + 3.1 + vec2(-uTime * 0.02, uTime * 0.035)));
    float light = fbm3(vec2(vUv.x * 3.5, vUv.y * 0.8) + uSeed * 1.7 + vec2(uTime * 0.045, uTime * 0.02));
    float lit = smoothstep(0.40, 0.72, light);
    float hot = pow(smoothstep(0.66, 0.84, light), 1.5) * max(bright, fold);
    vec3 dark = vec3(0.24, 0.08, 0.52), violet = vec3(0.48, 0.20, 1.00), brightV = vec3(0.72, 0.38, 1.00);
    vec3 lav = vec3(0.88, 0.72, 1.00), white = vec3(1.00, 0.92, 1.00);
    vec3 col = mix(dark, violet, lit);
    col = mix(col, brightV, bright * (0.4 + 0.6 * lit));
    col = mix(col, lav, clamp(fold * 0.8 + bright * lit * 0.5, 0.0, 1.0));
    col = mix(col, white, clamp(hot * 1.4, 0.0, 1.0));
    float a = (0.05 * body * holes + 0.30 * bright * (0.5 + 0.5 * lit) + 0.45 * fold * holes) * endFade * uOpacity * (1.0 + uEnergy * 0.12);
    a += hot * 0.22 * endFade * uOpacity;
    float behind = smoothstep(uOrbR * 0.92, uOrbR * 1.28, distance(gl_FragCoord.xy, uOrbPx));
    a *= behind;
    gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
  }
`;

function makeSprite(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.35, "rgba(255,255,255,0.55)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function makeGlowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.14, "rgba(238,220,255,0.72)");
  g.addColorStop(0.38, "rgba(160,96,255,0.26)");
  g.addColorStop(0.72, "rgba(110,50,220,0.06)");
  g.addColorStop(1, "rgba(80,30,180,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const MPOOLS = [
  { n: 220, size: 0.015, color: "#8B5CFF", alpha: 0.58 },
  { n: 56, size: 0.032, color: "#C084FC", alpha: 0.78 },
  { n: 12, size: 0.056, color: "#F4E8FF", alpha: 0.95 },
];
const CORE_N = 1000;
const RIBBON_N = 3;
const RIBBON_SEG = 64;

export function MiraCore3D({ state = "idle" }: { state?: HudState }) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef<HudState>(state);
  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const renderer = new THREE.WebGLRenderer({
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setClearColor(0x000000, 0);
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.domElement.style.background = "transparent";
    renderer.domElement.style.pointerEvents = "none";
    host.appendChild(renderer.domElement);

    const unhide = hideWhileLost(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
    camera.position.set(0, 0, CAM_Z);

    const spriteTex = makeSprite();
    const glowTex = makeGlowTexture();

    // 1. Far violet ribbons
    const ribbonGroup = new THREE.Group();
    const ribbonDust = createDust(48, RIBBON_N, { size: 2.8, seed: 5, color: [0.9, 0.78, 1] });
    ribbonGroup.add(ribbonDust.points);
    const ribbons = Array.from({ length: RIBBON_N }, (_, i) => {
      const seed = i * 7.31 + 1.7;
      const n = 6 + (i % 2);
      const y0 = -3 + (i / (RIBBON_N - 1)) * 6 + Math.sin(seed) * 0.8;
      const tilt = Math.sin(seed * 1.9) * 0.55;
      const z = -2.2 - (i % 3) * 0.6;
      const pts = Array.from({ length: n }, (__, k) => {
        const u = k / (n - 1);
        return {
          base: new THREE.Vector3(-9 + u * 18, y0 + (u - 0.5) * tilt * 6, z),
          off: seed * 3.1 + k * 1.37,
          freq: 0.045 + (0.025 * ((k * 3 + i) % 5)) / 4,
          amp: 0.9 + (1.3 * ((k * 7 + i * 3) % 6)) / 5,
          cur: new THREE.Vector3(),
        };
      });
      const geometry = new THREE.BufferGeometry();
      const count = (RIBBON_SEG + 1) * 2;
      const pos = new Float32Array(count * 3);
      const uvs = new Float32Array(count * 2);
      const idx: number[] = [];
      for (let s = 0; s <= RIBBON_SEG; s++) {
        uvs[s * 4] = s / RIBBON_SEG;
        uvs[s * 4 + 1] = 0;
        uvs[s * 4 + 2] = s / RIBBON_SEG;
        uvs[s * 4 + 3] = 1;
        if (s < RIBBON_SEG) {
          const a = s * 2;
          idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
      }
      geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geometry.setIndex(idx);
      const material = new THREE.ShaderMaterial({
        vertexShader: ribbonVS,
        fragmentShader: ribbonFS,
        transparent: true,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
        uniforms: {
          uTime: { value: 0 },
          uOpacity: { value: 0 },
          uEnergy: { value: 0 },
          uSeed: { value: seed },
          uOrbPx: { value: new THREE.Vector2(-9999, -9999) },
          uOrbR: { value: 1 },
        },
      });
      const curve = new THREE.CatmullRomCurve3(pts.map((p) => p.cur), false, "centripetal", 0.5);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.frustumCulled = false;
      mesh.renderOrder = -10;
      ribbonGroup.add(mesh);
      return { pts, geometry, material, curve, mesh, seed, width: 0.2 + (0.14 * ((i * 5) % 3)) / 2, pos };
    });
    scene.add(ribbonGroup);

    // 2. Center glow sprite + ring neon/spill plane
    const lightMat = new THREE.SpriteMaterial({
      map: glowTex,
      color: new THREE.Color(1, 0.96, 1.1),
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      ...ADD_RGB_ONLY,
    });
    const lightSprite = new THREE.Sprite(lightMat);
    lightSprite.renderOrder = -3;
    scene.add(lightSprite);

    const ringPlaneGeom = new THREE.PlaneGeometry(1, 1);
    const ringMat = new THREE.ShaderMaterial({
      vertexShader: ringGlowVS,
      fragmentShader: ringGlowFS,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      ...ADD_RGB_ONLY,
      uniforms: {
        uOpacity: { value: 0 },
        uTime: { value: 0 },
        uVoice: { value: 0 },
        uTalk: { value: 0 },
        uNeon: { value: 0.2 },
        uNeonW: { value: 1.8 },
        uSpill: { value: 1.6 },
        uOrbPx: { value: new THREE.Vector2(-9999, -9999) },
        uOrbR: { value: 1 },
      },
    });
    const ringGlowMesh = new THREE.Mesh(ringPlaneGeom, ringMat);
    ringGlowMesh.frustumCulled = false;
    ringGlowMesh.renderOrder = 4;
    scene.add(ringGlowMesh);

    // 3. Orbiting glowing light lines + smoke + star dust
    const lineDust = createDust(MAX_GRAINS, MAX_LINES, { size: 3, seed: 2 });
    lineDust.points.renderOrder = 7;
    scene.add(lineDust.points);

    const seatN = MAX_GRAINS * MAX_LINES;
    const seats = {
      ox: new Float32Array(seatN),
      oy: new Float32Array(seatN),
      oz: new Float32Array(seatN),
      far: new Float32Array(seatN),
      wob: new Float32Array(seatN),
    };
    for (let g = 0; g < seatN; g++) {
      const a = hash(g, 101) * TAU;
      const z = hash(g, 102) * 2 - 1;
      const s = Math.sqrt(1 - z * z);
      seats.ox[g] = Math.cos(a) * s;
      seats.oy[g] = Math.sin(a) * s;
      seats.oz[g] = z * 0.6;
      seats.far[g] = Math.pow(hash(g, 103), 2.6);
      seats.wob[g] = hash(g, 104) * TAU;
    }

    const linesGroup = new THREE.Group();
    const lines = Array.from({ length: MAX_LINES }, (_, i) => {
      const h = (k: number) => hash(i + 1, k);
      const count = (SEG + 1) * 2;
      const pos = new Float32Array(count * 3);
      const dir = new Float32Array(count * 3);
      const uvs = new Float32Array(count * 2);
      const idx: number[] = [];
      for (let s = 0; s <= SEG; s++) {
        uvs[s * 4] = s / SEG;
        uvs[s * 4 + 1] = -1;
        uvs[s * 4 + 2] = s / SEG;
        uvs[s * 4 + 3] = 1;
        if (s < SEG) {
          const a = s * 2;
          idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geometry.setAttribute("aDir", new THREE.BufferAttribute(dir, 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geometry.setIndex(idx);
      const seed = i * 5.17 + 2.3;
      const shared = () => ({
        uTime: { value: 0 },
        uOpacity: { value: 0 },
        uSeed: { value: seed },
        uOrbZ: { value: 0 },
        uCross: { value: 0.8 },
        uRw: { value: 1 },
        uOrbPx: { value: new THREE.Vector2(-9999, -9999) },
        uOrbR: { value: 1 },
        uRes: { value: new THREE.Vector2(1, 1) },
        uHalfPx: { value: 1 },
      });
      const coreMat = new THREE.ShaderMaterial({
        vertexShader: lineVS,
        fragmentShader: coreFS,
        transparent: true,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
        ...ADD_RGB_ONLY,
        uniforms: {
          ...shared(),
          uGlow: { value: 1 },
          uGlowVar: { value: 0.8 },
          uCoreFrac: { value: 0.33 },
          uGold: { value: 0 },
          uHot: { value: 0 },
          uHotK: { value: 120 },
          uHotStrength: { value: 0 },
        },
      });
      const smokeMat = new THREE.ShaderMaterial({
        vertexShader: lineVS,
        fragmentShader: smokeFS,
        transparent: true,
        depthWrite: false,
        depthTest: false,
        side: THREE.DoubleSide,
        ...ADD_RGB_ONLY,
        uniforms: { ...shared(), uSmoke: { value: 0 } },
      });
      const smokeMesh = new THREE.Mesh(geometry, smokeMat);
      smokeMesh.frustumCulled = false;
      smokeMesh.renderOrder = 5;
      smokeMesh.visible = false;
      const coreMesh = new THREE.Mesh(geometry, coreMat);
      coreMesh.frustumCulled = false;
      coreMesh.renderOrder = 6;
      coreMesh.visible = false;
      linesGroup.add(smokeMesh, coreMesh);

      return {
        seed,
        geometry,
        coreMat,
        smokeMat,
        smokeMesh,
        coreMesh,
        pos,
        dir,
        c: new Float32Array((SEG + 1) * 3),
        harm: [1, 2, 3, 4, 5].map((k) => ({
          k,
          amp: [0.1, 0.17, 0.11, 0.07, 0.045][k - 1] * (0.5 + h(10 + k)),
          ph: h(20 + k) * TAU,
          w: (0.02 + 0.05 * h(30 + k)) * (h(40 + k) < 0.5 ? -1 : 1),
        })),
        lift: [2, 3].map((k, j) => ({
          k,
          amp: [0.22, 0.13][j] * (0.4 + 0.9 * h(50 + k)),
          ph: h(60 + k) * TAU,
          w: (0.015 + 0.04 * h(70 + k)) * (h(80 + k) < 0.5 ? -1 : 1),
        })),
        rank: frac((i + 1) * 0.618034),
        oval: 0.25 + 0.75 * h(1),
        th0: (h(2) - 0.5) * rad(70),
        thA: 0.3 + 0.45 * h(3),
        thW: 0.018 + 0.03 * h(4),
        thP: h(5) * TAU,
        tilt: 0.25 + 0.75 * h(6),
        az: h(7) * TAU,
        prec: (0.012 + 0.03 * h(8)) * (h(9) < 0.5 ? -1 : 1),
        lag: 0.45 + 1.3 * h(90),
        goldPick: h(91),
        smokePick: 0.35 + 0.65 * h(92),
        bright: 0.16 + 1.05 * Math.pow(h(93), 2),
        hotDir: h(94) < 0.5 ? -1 : 1,
        hotSpeed: 0.03 + 0.07 * h(95),
        hotK: 70 + 160 * h(96),
        hotGain: 0.6 + 0.6 * h(97),
        phase: h(98),
        jumps: 0,
        R: 0,
        U: new THREE.Vector3(),
        V: new THREE.Vector3(),
        N: new THREE.Vector3(),
      };
    });
    scene.add(linesGroup);

    // 4. Central particle core + floating motes
    const coreGroup = new THREE.Group();
    const coreDir = new Float32Array(CORE_N * 3);
    const corePhase = new Float32Array(CORE_N);
    const coreSpeed = new Float32Array(CORE_N);
    const coreBallR = new Float32Array(CORE_N);
    const corePos = new Float32Array(CORE_N * 3);
    for (let i = 0; i < CORE_N; i++) {
      const theta = Math.random() * TAU;
      const phi = Math.acos(2 * Math.random() - 1);
      coreDir[i * 3] = Math.sin(phi) * Math.cos(theta);
      coreDir[i * 3 + 1] = Math.sin(phi) * Math.sin(theta);
      coreDir[i * 3 + 2] = Math.cos(phi);
      corePhase[i] = Math.random() * TAU;
      coreSpeed[i] = 0.7 + Math.random() * 1.7;
      coreBallR[i] = 0.16 + Math.pow(Math.random(), 0.6) * 0.84;
    }
    const coreGeom = new THREE.BufferGeometry();
    coreGeom.setAttribute("position", new THREE.BufferAttribute(corePos, 3));
    const corePtsMat = new THREE.PointsMaterial({
      size: 0.026,
      map: spriteTex,
      color: new THREE.Color("#d8b4fe"),
      transparent: true,
      opacity: 0.92,
      sizeAttenuation: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      alphaTest: 0.01,
    });
    const corePoints = new THREE.Points(coreGeom, corePtsMat);
    coreGroup.add(corePoints);

    const motes = MPOOLS.map((pool) => {
      const n = pool.n;
      const home = new Float32Array(n);
      const vel = new Float32Array(n * 3);
      const pos = new Float32Array(n * 3);
      const seed = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const a = Math.random() * TAU;
        const h = 1.2 + Math.pow(Math.random(), 0.8) * (pool.size < 0.02 ? 2.2 : 1.3);
        home[i] = h;
        pos[i * 3] = Math.cos(a) * h;
        pos[i * 3 + 1] = Math.sin(a) * h * 0.9;
        pos[i * 3 + 2] = (Math.random() - 0.5) * 0.6;
        seed[i] = Math.random() * TAU;
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      const mat = new THREE.PointsMaterial({
        size: pool.size,
        map: spriteTex,
        color: new THREE.Color(pool.color),
        transparent: true,
        opacity: pool.alpha,
        sizeAttenuation: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        alphaTest: 0.01,
      });
      const pts = new THREE.Points(geom, mat);
      coreGroup.add(pts);
      return { ...pool, home, vel, pos, seed, geom, mat, pts };
    });
    scene.add(coreGroup);

    const colViolet = new THREE.Color("#d8b4fe");
    const colGold = new THREE.Color("#f5a623");
    const colCyan = new THREE.Color("#93c5fd");

    const onResize = () => {
      const w = window.innerWidth;
      const h = Math.max(1, window.innerHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    let raf = 0;
    let lastNow = performance.now();
    let elapsed = 0;
    let lineClock = 0;
    let waveClock = 0;
    let motionClock = 0;
    let rtSmooth = 0.85;
    let orbTick = 0;
    const orbPx = { seen: false, tx: 0, ty: 0, tr: 155, trw: 1.35, x: 0, y: 0, r: 155 };
    const upAxis = new THREE.Vector3(0, 1, 0);

    let disposed = false;
    const mq =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    let reducedMotion = Boolean(mq?.matches);

    const animate = (now: number) => {
      if (disposed) return;
      if (!reducedMotion) {
        raf = requestAnimationFrame(animate);
      } else {
        raf = 0;
      }
      const dt = reducedMotion ? 0 : Math.min((now - lastNow) / 1000, 0.05);
      lastNow = now;
      elapsed += dt;

      const s = stateRef.current;
      const mi = getMiraStage();
      const sleeping = s === "idle";
      const listening = s === "listening";
      const thinking = s === "thinking";
      const speaking = s === "speaking";
      const voice = speaking ? Math.max(mi.voice, getVoiceEnergy("output")) : listening ? getVoiceEnergy("input") : 0;
      const talk = mi.talk;

      const cv = renderer.domElement;
      const resX = cv.width || 1;
      const resY = cv.height || 1;
      const px = resX / Math.max(1, cv.clientWidth || window.innerWidth);

      if (orbTick++ % 10 === 0) {
        const o = readOrbScreen();
        if (o) {
          const b = cv.getBoundingClientRect();
          const sx = resX / Math.max(1, b.width);
          const sy = resY / Math.max(1, b.height);
          orbPx.tx = (o.cx - b.left) * sx;
          orbPx.ty = (b.bottom - o.cy) * sy;
          orbPx.tr = o.r * sx;
          orbPx.trw = (o.r / Math.max(1, b.height)) * 2 * HALF_H;
          if (!orbPx.seen) {
            orbPx.seen = true;
            orbPx.x = orbPx.tx;
            orbPx.y = orbPx.ty;
            orbPx.r = orbPx.tr;
          }
        }
      }
      const kf = Math.min(1, dt * 14);
      orbPx.x += (orbPx.tx - orbPx.x) * kf;
      orbPx.y += (orbPx.ty - orbPx.y) * kf;
      orbPx.r += (orbPx.tr - orbPx.r) * kf;
      const Rt = orbPx.trw;

      // Far ribbons update
      waveClock += dt * dial("waves.speed") * (mi.pace || 1);
      const wWidth = dial("waves.width");
      const wOpacity = dial("waves.opacity");
      for (const r of ribbons) {
        for (const p of r.pts) {
          const a = waveClock * p.freq;
          p.cur.set(
            p.base.x + Math.sin(a * 0.7 + p.off) * p.amp * 0.6,
            p.base.y + Math.sin(a + p.off) * p.amp + Math.sin(a * 2.3 + p.off * 1.7) * p.amp * 0.35,
            p.base.z + Math.sin(a * 0.5 + p.off * 0.6) * 0.3
          );
        }
        const pts = r.curve.getPoints(RIBBON_SEG);
        for (let k = 0; k <= RIBBON_SEG; k++) {
          const c = pts[k];
          const n = pts[Math.min(k + 1, RIBBON_SEG)];
          const m = pts[Math.max(k - 1, 0)];
          let tx = n.x - m.x;
          let ty = n.y - m.y;
          const len = Math.hypot(tx, ty) || 1e-4;
          tx /= len;
          ty /= len;
          const u = k / RIBBON_SEG;
          const w = r.width * wWidth * (0.55 + 0.45 * Math.sin(u * TAU * 1.3 + waveClock * 0.11 + r.seed));
          const idx = k * 6;
          r.pos[idx] = c.x + ty * w * 0.5;
          r.pos[idx + 1] = c.y - tx * w * 0.5;
          r.pos[idx + 2] = c.z;
          r.pos[idx + 3] = c.x - ty * w * 0.5;
          r.pos[idx + 4] = c.y + tx * w * 0.5;
          r.pos[idx + 5] = c.z;
        }
        r.geometry.attributes.position.needsUpdate = true;
        r.material.uniforms.uTime.value = waveClock;
        r.material.uniforms.uOpacity.value = mi.matter * wOpacity;
        r.material.uniforms.uEnergy.value = voice;
        r.material.uniforms.uOrbPx.value.set(orbPx.x, orbPx.y);
        r.material.uniforms.uOrbR.value = orbPx.r;
      }
      ribbonDust.points.visible = wOpacity > 0.01;
      if (ribbonDust.points.visible) {
        stepDust(
          ribbonDust,
          dt,
          waveClock,
          (i) => ({ curve: ribbons[i].curve, width: ribbons[i].width * wWidth }),
          { px, opacity: mi.matter * 0.68 * Math.min(1, wOpacity / 0.3), spread: 0.8 }
        );
      }

      // Core glow sprite + ring glow
      const vRing = dial("voice.ring");
      const vLines = dial("voice.lines");
      const ls = Rt * dial("light.size") * (1 + 0.14 * voice * vRing);
      lightSprite.position.set(0, 0, -0.05);
      lightSprite.scale.set(ls, ls, 1);
      lightMat.opacity = Math.min(1, mi.orb * dial("light.bright") * (0.34 + (0.32 * voice + 0.06 * talk) * vRing));

      ringGlowMesh.scale.set(Rt * 4.4, Rt * 4.4, 1);
      ringMat.uniforms.uOpacity.value = mi.orb * 0.78;
      ringMat.uniforms.uTime.value = lineClock;
      ringMat.uniforms.uVoice.value = voice * vRing;
      ringMat.uniforms.uTalk.value = talk * vRing;
      ringMat.uniforms.uNeon.value = dial("ring.neon");
      ringMat.uniforms.uNeonW.value = dial("ring.neonWidth") * px;
      ringMat.uniforms.uSpill.value = dial("ring.spill");
      ringMat.uniforms.uOrbPx.value.set(orbPx.x, orbPx.y);
      ringMat.uniforms.uOrbR.value = orbPx.r;

      // Orbiting light lines
      const speed = dial("lines.speed");
      lineClock += dt * speed;
      const count = Math.round(dial("lines.count"));
      const rMin = dial("lines.rMin");
      const rMax = Math.max(rMin + 0.05, dial("lines.rMax"));
      const stretch = dial("lines.stretch");
      const chaos = dial("lines.chaos");
      const tiltMax = rad(dial("lines.tilt"));
      const widthPx = dial("lines.width") * px * (1 + 0.25 * voice * vLines);
      const glow = dial("lines.glow") * (1 + (0.55 * voice + 0.12 * talk) * vLines);
      const glowVar = dial("lines.glowVar");
      const hotGainAll = dial("lines.hot");
      const goldShare = dial("lines.gold");
      const cross = dial("lines.cross");
      const follow = dial("lines.follow");
      const smokeAmt = dial("smoke.amount");
      const smokeHalfPx = dial("smoke.width") * orbPx.r;
      const grains = Math.round(dial("dust.amount"));
      const dustSpread = dial("dust.spread");

      for (let i = 0; i < lines.length; i++) {
        const ln = lines[i];
        const active = i < count;
        ln.coreMesh.visible = active;
        ln.smokeMesh.visible = active && smokeAmt * ln.smokePick > 0.02;
        if (!active) {
          ln.R = 0;
          continue;
        }
        if (ln.R <= 0) ln.R = Rt;
        ln.R += (Rt - ln.R) * Math.min(1, dt * follow * ln.lag);
        const R = ln.R;
        const az = ln.az + ln.prec * lineClock + 0.4 * Math.sin(lineClock * 0.013 + ln.seed);
        const tilt = tiltMax * ln.tilt * (0.8 + 0.2 * Math.sin(lineClock * 0.017 + ln.seed * 1.3));
        ln.N.set(Math.sin(tilt) * Math.sin(az), -Math.sin(tilt) * Math.cos(az), Math.cos(tilt));
        ln.U.copy(upAxis).cross(ln.N).normalize();
        ln.V.crossVectors(ln.N, ln.U);
        const th =
          ln.th0 +
          ln.thA * (0.7 * Math.sin(lineClock * ln.thW + ln.thP) + 0.3 * Math.sin(lineClock * ln.thW * 2.3 + ln.thP * 1.7));
        const cth = Math.cos(th);
        const sth = Math.sin(th);
        const rb = rMin + (rMax - rMin) * ln.rank;
        const ex = 1 + stretch * ln.oval * 0.85;
        for (let k = 0; k <= SEG; k++) {
          const a = ((k % SEG) / SEG) * TAU;
          let rr = 1;
          for (const hm of ln.harm) rr += chaos * hm.amp * Math.sin(hm.k * a + hm.ph + hm.w * lineClock);
          rr = rb * rr;
          rr = 0.86 + Math.log(1 + Math.exp((rr - 0.86) * 9)) / 9;
          let no = 0;
          for (const lf of ln.lift) no += lf.amp * Math.sin(lf.k * a + lf.ph + lf.w * lineClock);
          no *= chaos * rb;
          const lx = Math.cos(a) * rr * ex;
          const ly = Math.sin(a) * rr;
          const ux = (lx * cth - ly * sth) * R;
          const vy = (lx * sth + ly * cth) * R;
          const nz = no * R;
          const q = k * 3;
          ln.c[q] = ux * ln.U.x + vy * ln.V.x + nz * ln.N.x;
          ln.c[q + 1] = ux * ln.U.y + vy * ln.V.y + nz * ln.N.y;
          ln.c[q + 2] = ux * ln.U.z + vy * ln.V.z + nz * ln.N.z;
        }
        for (let k = 0; k <= SEG; k++) {
          const q = k * 3;
          const n = ((k + 1) % SEG) * 3;
          const m = ((k - 1 + SEG) % SEG) * 3;
          const w = k * 6;
          ln.pos[w] = ln.pos[w + 3] = ln.c[q];
          ln.pos[w + 1] = ln.pos[w + 4] = ln.c[q + 1];
          ln.pos[w + 2] = ln.pos[w + 5] = ln.c[q + 2];
          ln.dir[w] = ln.dir[w + 3] = ln.c[n] - ln.c[m];
          ln.dir[w + 1] = ln.dir[w + 4] = ln.c[n + 1] - ln.c[m + 1];
          ln.dir[w + 2] = ln.dir[w + 5] = ln.c[n + 2] - ln.c[m + 2];
        }
        ln.geometry.attributes.position.needsUpdate = true;
        ln.geometry.attributes.aDir.needsUpdate = true;

        ln.phase += ln.hotDir * ln.hotSpeed * dt * speed * (1 + 1.5 * talk * vLines);
        if (ln.phase >= 1 || ln.phase < 0) {
          ln.jumps++;
          ln.phase = frac(Math.sin(ln.seed * 12.9898 + ln.jumps * 78.233) * 43758.5453);
        }
        const env = Math.min(1, Math.max(0, (Math.sin(lineClock * 0.08 + ln.seed * 1.9) + 0.2) / 0.7));
        const isGold = ln.goldPick < goldShare ? 1 : 0;

        for (const mat of [ln.coreMat, ln.smokeMat]) {
          mat.uniforms.uTime.value = lineClock;
          mat.uniforms.uOpacity.value = mi.matter;
          mat.uniforms.uOrbPx.value.set(orbPx.x, orbPx.y);
          mat.uniforms.uOrbR.value = orbPx.r;
          mat.uniforms.uCross.value = cross;
          mat.uniforms.uRw.value = R;
          mat.uniforms.uRes.value.set(resX, resY);
        }
        ln.coreMat.uniforms.uHalfPx.value = Math.max(2.5 * px, widthPx * 3);
        ln.coreMat.uniforms.uCoreFrac.value = Math.min(0.9, (widthPx * 0.5) / ln.coreMat.uniforms.uHalfPx.value * 1.2);
        ln.coreMat.uniforms.uGlow.value = glow * ln.bright * (isGold ? 0.7 : 1);
        ln.coreMat.uniforms.uGlowVar.value = glowVar;
        ln.coreMat.uniforms.uGold.value = isGold;
        ln.coreMat.uniforms.uHot.value = ln.phase;
        ln.coreMat.uniforms.uHotK.value = ln.hotK;
        ln.coreMat.uniforms.uHotStrength.value =
          hotGainAll * ln.hotGain * env * (isGold ? 0.45 : 1) * (1 + 0.9 * voice * vLines);
        ln.smokeMat.uniforms.uHalfPx.value = Math.max(4, smokeHalfPx);
        ln.smokeMat.uniforms.uSmoke.value = smokeAmt * ln.smokePick * (isGold ? 0.5 : 1) * (1 + 0.35 * voice * vLines);
      }

      // Star dust along orbiting lines
      lineDust.points.visible = grains > 0;
      if (lineDust.points.visible) {
        for (let i = 0; i < MAX_LINES; i++) {
          const ln = lines[i];
          const lit = i < count;
          for (let j = 0; j < MAX_GRAINS; j++) {
            const g = i * MAX_GRAINS + j;
            const k = g * 3;
            if (!lit || j >= grains) {
              lineDust.pos[k] = 1e6;
              lineDust.pos[k + 1] = 1e6;
              lineDust.pos[k + 2] = 0;
              continue;
            }
            let uu = lineDust.u[g] + lineDust.speed[g] * dt * speed * (1 + 0.8 * talk * vLines);
            uu -= Math.floor(uu);
            lineDust.u[g] = uu;
            const f = uu * SEG;
            const s0 = Math.floor(f);
            const fr = f - s0;
            const a = s0 * 3;
            const b = ((s0 + 1) % (SEG + 1)) * 3;
            const off =
              ln.R * dustSpread * (0.04 + seats.far[g]) * (0.8 + 0.2 * Math.sin(lineClock * 0.3 + seats.wob[g]));
            lineDust.pos[k] = ln.c[a] + (ln.c[b] - ln.c[a]) * fr + seats.ox[g] * off;
            lineDust.pos[k + 1] = ln.c[a + 1] + (ln.c[b + 1] - ln.c[a + 1]) * fr + seats.oy[g] * off;
            lineDust.pos[k + 2] = ln.c[a + 2] + (ln.c[b + 2] - ln.c[a + 2]) * fr + seats.oz[g] * off;
          }
        }
        lineDust.geometry.attributes.position.needsUpdate = true;
        lineDust.material.uniforms.uTime.value = lineClock;
        lineDust.material.uniforms.uPx.value = px * dial("dust.size");
        lineDust.material.uniforms.uOpacity.value = Math.min(
          1.5,
          mi.matter * 0.9 * dial("dust.bright") * (1 + 0.4 * voice * vLines)
        );
      }

      // Particle core + ambient motes
      const speedFactor = speaking ? 1.4 : thinking ? 1.6 : listening ? 1.25 : 1.0;
      motionClock += dt * speedFactor;
      const baseTarget = sleeping ? 0.62 : speaking ? 1.18 + voice * 0.28 : listening ? 1.1 + voice * 0.35 : 1.28;
      rtSmooth = THREE.MathUtils.lerp(rtSmooth, baseTarget, 0.08);
      const bubbleAmp = sleeping ? 0.16 : 0.12 + 0.08 * rtSmooth;
      const waveAmp = speaking ? 0.45 * (0.5 + voice) : listening ? 0.25 * (0.4 + voice) : 0.14;
      coreGroup.rotation.x = 0.3;
      coreGroup.rotation.y += dt * 0.09 * speedFactor;
      coreGroup.scale.setScalar(0.55 * (Rt / 1.35));
      orbWorld.scale = coreGroup.scale.x;

      for (let i = 0; i < CORE_N; i++) {
        let r = coreBallR[i] * rtSmooth + Math.sin(motionClock * coreSpeed[i] + corePhase[i]) * bubbleAmp;
        if (speaking || listening) {
          r += Math.sin(coreBallR[i] * 5.0 - motionClock * 4.5) * waveAmp;
        }
        const k = i * 3;
        corePos[k] += (coreDir[k] * r - corePos[k]) * 0.35;
        corePos[k + 1] += (coreDir[k + 1] * r - corePos[k + 1]) * 0.35;
        corePos[k + 2] += (coreDir[k + 2] * r - corePos[k + 2]) * 0.35;
      }
      coreGeom.attributes.position.needsUpdate = true;
      corePtsMat.size = sleeping ? 0.028 : 0.022 + voice * 0.012;
      if (thinking) {
        corePtsMat.color.copy(colViolet).lerp(colGold, 0.5 + 0.3 * Math.sin(elapsed * 4));
      } else if (listening) {
        corePtsMat.color.copy(colCyan).lerp(colViolet, 0.45);
      } else {
        corePtsMat.color.copy(colViolet);
      }

      const tt = elapsed * 0.11;
      const moteOp = dial("motes.opacity");
      const moteSz = dial("motes.size");
      const moteSpd = sleeping ? 0.35 : listening ? 0.55 : thinking ? 0.65 : 0.58 + voice * 0.25;
      for (const pool of motes) {
        for (let i = 0; i < pool.n; i++) {
          const k = i * 3;
          const x0 = pool.pos[k];
          const y0 = pool.pos[k + 1];
          const fx = Math.sin(y0 * 1.3 + tt * 0.9 + pool.seed[i]) * 0.55 + Math.cos(x0 * 0.7 - tt * 0.6) * 0.35 - y0 * 0.12;
          const fy = Math.cos(x0 * 1.1 - tt * 0.7 + pool.seed[i] * 0.5) * 0.55 + Math.sin(y0 * 0.8 + tt * 0.5) * 0.35 + x0 * 0.12;
          pool.vel[k] += (fx - pool.vel[k]) * 0.6 * dt;
          pool.vel[k + 1] += (fy - pool.vel[k + 1]) * 0.6 * dt;
          let x = x0 + pool.vel[k] * moteSpd * dt;
          let y = y0 + pool.vel[k + 1] * moteSpd * dt;
          let z = pool.pos[k + 2];
          const r = Math.sqrt(x * x + y * y) || 1e-4;
          const pull = (pool.home[i] - r) * 0.55 * dt;
          x += (x / r) * pull;
          y += (y / r) * pull;
          z += (Math.sin(tt * 0.3 + pool.seed[i]) * 0.25 - z) * 0.3 * dt;
          pool.pos[k] = x;
          pool.pos[k + 1] = y;
          pool.pos[k + 2] = z;
        }
        pool.geom.attributes.position.needsUpdate = true;
        pool.mat.opacity = Math.min(1, pool.alpha * mi.matter * moteOp);
        pool.mat.size = pool.size * moteSz;
      }

      renderer.render(scene, camera);
    };

    const onMotionChange = (ev: MediaQueryListEvent) => {
      reducedMotion = ev.matches;
      if (reducedMotion) {
        if (raf) {
          cancelAnimationFrame(raf);
          raf = 0;
        }
        renderer.render(scene, camera);
      } else if (!disposed && !raf) {
        lastNow = performance.now();
        raf = requestAnimationFrame(animate);
      }
    };
    mq?.addEventListener?.("change", onMotionChange);

    if (reducedMotion) {
      animate(performance.now());
    } else {
      raf = requestAnimationFrame(animate);
    }

    return () => {
      disposed = true;
      if (raf) cancelAnimationFrame(raf);
      mq?.removeEventListener?.("change", onMotionChange);
      window.removeEventListener("resize", onResize);
      unhide();
      ribbons.forEach((r) => {
        r.geometry.dispose();
        r.material.dispose();
      });
      ribbonDust.geometry.dispose();
      ribbonDust.material.dispose();
      lineDust.geometry.dispose();
      lineDust.material.dispose();
      lines.forEach((l) => {
        l.geometry.dispose();
        l.coreMat.dispose();
        l.smokeMat.dispose();
      });
      coreGeom.dispose();
      corePtsMat.dispose();
      motes.forEach((m) => {
        m.geom.dispose();
        m.mat.dispose();
      });
      ringPlaneGeom.dispose();
      ringMat.dispose();
      lightMat.dispose();
      spriteTex.dispose();
      glowTex.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 15,
        pointerEvents: "none",
        background: "transparent",
      }}
    />
  );
}
