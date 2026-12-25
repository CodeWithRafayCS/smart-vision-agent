import * as THREE from "three";
import { visionManager } from "../../vision/mediaPipeLoader";
import {
  XRayFit,
  XRayLayerKey,
  XRayMirrorSnapshot,
  XRayPreset,
  XRayRenderMode,
  XRayRevealMode,
} from "./types";

type Vec3 = [number, number, number];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const mix = (a: Vec3, b: Vec3, t: number): Vec3 => add(a, mul(sub(b, a), t));
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const length = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const norm = (a: Vec3): Vec3 => mul(a, 1 / (length(a) || 1));
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

const constant = () => 1;
const boneProfile = (t: number) => 0.62 + 0.38 * Math.pow(Math.abs(t * 2 - 1), 3);
const muscleProfile = (t: number) => 0.18 + 0.82 * Math.sin(Math.PI * t);
const closed = (ids: number[]) => [...ids, ids[0], ids[1]];

class Tube {
  private profile: (t: number) => number;
  private segments: number;
  private sides: number;
  private position: THREE.BufferAttribute;
  private normal: THREE.BufferAttribute;
  public mesh: THREE.Mesh;

  constructor(
    parent: THREE.Object3D,
    material: THREE.Material,
    profile: (t: number) => number,
    segments = 28,
    sides = 8
  ) {
    this.profile = profile;
    this.segments = segments;
    this.sides = sides;

    const count = (segments + 1) * (sides + 1);
    const uv: number[] = [];
    const indices: number[] = [];

    for (let i = 0; i <= segments; i++) {
      for (let j = 0; j <= sides; j++) {
        uv.push(i / segments, j / sides);
        if (i < segments && j < sides) {
          const a = i * (sides + 1) + j;
          const b = a + sides + 1;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
    }

    const geometry = new THREE.BufferGeometry();
    this.position = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
    this.normal = new THREE.BufferAttribute(new Float32Array(count * 3), 3);

    geometry.setAttribute("position", this.position);
    geometry.setAttribute("normal", this.normal);
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geometry.setIndex(indices);

    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = (material.userData?.order as number) || 0;
    parent.add(this.mesh);
  }

  public set(path: Vec3[], scale: number): void {
    if (!path || path.length < 2) return;
    const last = path.length - 1;
    const at = (t: number): Vec3 => {
      const x = Math.min(last - 1e-6, Math.max(0, t * last));
      const i = Math.floor(x);
      const u = x - i;
      const p0 = path[Math.max(0, i - 1)];
      const p1 = path[i];
      const p2 = path[i + 1];
      const p3 = path[Math.min(last, i + 2)];
      return [0, 1, 2].map(
        (k) =>
          0.5 *
          (2 * p1[k] +
            (p2[k] - p0[k]) * u +
            (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u * u +
            (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * u * u * u)
      ) as Vec3;
    };

    let side: Vec3 | null = null;
    let vertex = 0;

    for (let i = 0; i <= this.segments; i++) {
      const t = i / this.segments;
      const point = at(t);
      let tangent = norm(sub(at(Math.min(1, t + 0.006)), at(Math.max(0, t - 0.006))));
      if (length(tangent) < 0.01) tangent = [0, 0, 1];
      if (!side) {
        side = norm(cross(tangent, Math.abs(tangent[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
      }
      side = norm(sub(side, mul(tangent, dot(side, tangent))));
      const other = norm(cross(tangent, side));
      const radius = Math.max(0.001, this.profile(t) * scale);

      for (let j = 0; j <= this.sides; j++) {
        const angle = (j / this.sides) * Math.PI * 2;
        const n = add(mul(side, Math.cos(angle)), mul(other, Math.sin(angle)));
        const q = add(point, mul(n, radius));
        this.position.setXYZ(vertex, q[0], q[1], q[2]);
        this.normal.setXYZ(vertex, n[0], n[1], n[2]);
        vertex++;
      }
    }

    this.position.needsUpdate = true;
    this.normal.needsUpdate = true;
  }
}

/**
 * Computes layer visibility flags for an X-Ray Anatomy preset.
 */
export function resolveXRayPresetLayers(preset: XRayPreset): Record<XRayLayerKey, boolean> {
  if (preset === "skull") {
    return { skull: true, brain: false, muscles: false, eyes: true, outline: true, hands: false, labels: true };
  }
  if (preset === "brain") {
    return { skull: false, brain: true, muscles: false, eyes: false, outline: true, hands: false, labels: true };
  }
  if (preset === "muscles") {
    return { skull: false, brain: false, muscles: true, eyes: true, outline: false, hands: false, labels: true };
  }
  return { skull: true, brain: true, muscles: true, eyes: true, outline: true, hands: true, labels: true };
}

/**
 * X-Ray Mirror Real-Time Anatomy Viewer (ported faithfully from xray1.html).
 * Renders procedural Three.js skull/brain/muscles/teeth/eyes/hand-skeletons with custom shader modes,
 * anatomical leader labels, interactive drag/wheel lens, calibration fit controls, and mixed reality feathering.
 */
export class XRayMirrorEngine {
  private container: HTMLElement;
  private video: HTMLVideoElement;
  private glCanvas: HTMLCanvasElement;
  private lensShade: HTMLDivElement;
  private labelCanvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private inferCanvas = document.createElement("canvas");

  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.OrthographicCamera;
  private overlayRoot: THREE.Group;

  private W = 1280;
  private H = 720;
  private pixelRatio = 1;
  private mirrored = true;
  private running = false;
  private raf = 0;

  private faceWidth = 0;
  private faceHeight = 0;
  private face: Vec3[] | null = null;
  private facePose: {
    origin: Vec3;
    X: Vec3;
    Y: Vec3;
    Z: Vec3;
    width: number;
    height: number;
  } | null = null;
  private handPoints: [Vec3[] | null, Vec3[] | null] = [null, null];
  private faceSeen = 0;
  private handSeen: [number, number] = [0, 0];
  private lastVideoTime = -1;
  private lastInferMs = 0;

  private fps = 0;
  private fpsFrames = 0;
  private fpsStart = performance.now();
  private lastEmitMs = 0;
  private onChange?: (snap: XRayMirrorSnapshot) => void;

  private layerState: Record<XRayLayerKey, boolean> = resolveXRayPresetLayers("all");
  private preset: XRayPreset | null = "all";
  private fit: XRayFit = { width: 100, height: 100, depth: 100, x: 0, y: 0, z: 0 };
  private renderMode: XRayRenderMode = "xray";
  private brightness = 100;
  private realThrough = 28;
  private edgeFeather = 17;
  private revealMode: XRayRevealMode = "whole";
  private lensOn = false;
  private debugDots = false;
  private lensSpot = { x: 0, y: 0, r: 175 };

  private commonUniforms = {
    mode: { value: 0 },
    brightness: { value: 1 },
    realMe: { value: 0.28 },
    revealMode: { value: 0 },
    edgeFeather: { value: 0.17 },
    headCenter: { value: new THREE.Vector2() },
    headRadius: { value: new THREE.Vector2(250, 300) },
    lensEnabled: { value: 0 },
    lensCenter: { value: new THREE.Vector2() },
    lensRadius: { value: 0 },
  };

  private layers: Record<"skull" | "brain" | "muscles" | "eyes" | "outline", THREE.Group>;
  private headGroups: Record<"skull" | "brain" | "outline", THREE.Group>;
  private faceParts: Array<{ tube: Tube; ids: number[]; factor: number; inset: number }> = [];
  private eyeMeshes: THREE.Mesh[] = [];
  private teeth: Array<{ id: number; direction: number; tube: Tube }> = [];
  private handRigs: Array<{
    group: THREE.Group;
    bones: Tube[];
    joints: THREE.Mesh[];
  }> = [];

  private readonly handEdges: ReadonlyArray<[number, number]> = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17],
  ];

  private readonly labelDefinitions: ReadonlyArray<{
    text: string;
    layer: "skull" | "brain" | "muscles" | "eyes";
    side: number;
    local?: Vec3;
    index?: number;
  }> = [
    { text: "PARIETAL LOBE", layer: "brain", side: -1, local: [-0.28, 0.52, -0.08] },
    { text: "TEMPORAL LOBE", layer: "brain", side: -1, local: [-0.4, 0.02, 0.02] },
    { text: "CEREBELLUM", layer: "brain", side: -1, local: [-0.18, -0.3, -0.2] },
    { text: "FRONTAL BONE", layer: "skull", side: 1, index: 10 },
    { text: "ORBITAL RIM", layer: "eyes", side: 1, index: 33 },
    { text: "NASAL BONE", layer: "skull", side: 1, index: 6 },
    { text: "ZYGOMATIC BONE", layer: "skull", side: -1, index: 117 },
    { text: "MAXILLA", layer: "skull", side: 1, index: 165 },
    { text: "MANDIBLE", layer: "skull", side: 1, index: 150 },
    { text: "MASSETER", layer: "muscles", side: -1, index: 172 },
  ];

  constructor(
    container: HTMLElement,
    video: HTMLVideoElement,
    mirrored: boolean,
    onChange?: (snap: XRayMirrorSnapshot) => void
  ) {
    this.container = container;
    this.video = video;
    this.mirrored = mirrored;
    this.onChange = onChange;

    this.glCanvas = document.createElement("canvas");
    this.glCanvas.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;z-index:1;";

    this.lensShade = document.createElement("div");
    this.lensShade.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;opacity:0;pointer-events:none;transition:opacity 0.18s ease;z-index:2;";

    this.labelCanvas = document.createElement("canvas");
    this.labelCanvas.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;pointer-events:none;z-index:3;";
    const ctx = this.labelCanvas.getContext("2d");
    if (!ctx) throw new Error("2D context unavailable for X-Ray Mirror");
    this.ctx = ctx;

    container.appendChild(this.glCanvas);
    container.appendChild(this.lensShade);
    container.appendChild(this.labelCanvas);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.glCanvas,
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 5000);
    this.camera.position.set(0, 0, 1500);
    this.camera.lookAt(0, 0, 0);

    this.overlayRoot = new THREE.Group();
    this.scene.add(this.overlayRoot);

    this.layers = {
      skull: new THREE.Group(),
      brain: new THREE.Group(),
      muscles: new THREE.Group(),
      eyes: new THREE.Group(),
      outline: new THREE.Group(),
    };
    for (const g of Object.values(this.layers)) {
      g.visible = false;
      this.overlayRoot.add(g);
    }

    this.headGroups = {
      skull: new THREE.Group(),
      brain: new THREE.Group(),
      outline: new THREE.Group(),
    };
    (["skull", "brain", "outline"] as const).forEach((k) => {
      this.headGroups[k].matrixAutoUpdate = false;
      this.layers[k].add(this.headGroups[k]);
    });

    this.buildAnatomy();

    this.labelCanvas.addEventListener("pointerdown", this.onPointerDown);
    this.labelCanvas.addEventListener("pointermove", this.onPointerMove);
    this.labelCanvas.addEventListener("wheel", this.onWheel, { passive: true });

    this.resize();
    this.updateRenderSettings();
    this.emit(true);
  }

  private onPointerDown = (e: PointerEvent) => {
    if (!this.lensOn) return;
    this.labelCanvas.setPointerCapture(e.pointerId);
    this.moveLens(e);
  };

  private onPointerMove = (e: PointerEvent) => {
    if (this.lensOn && e.buttons) this.moveLens(e);
  };

  private onWheel = (e: WheelEvent) => {
    if (!this.lensOn) return;
    this.lensSpot.r = Math.max(65, Math.min(420, this.lensSpot.r - e.deltaY * 0.28));
    this.updateLens();
  };

  private moveLens(event: PointerEvent): void {
    const rect = this.container.getBoundingClientRect();
    this.lensSpot.x = event.clientX - rect.left;
    this.lensSpot.y = event.clientY - rect.top;
    this.updateLens();
  }

  private xrayMat(color: number, base: number, rim: number, order: number, stripes = 0): THREE.ShaderMaterial {
    const material = new THREE.ShaderMaterial({
      uniforms: {
        color: { value: new THREE.Color(color) },
        base: { value: base },
        rim: { value: rim },
        stripes: { value: stripes },
        ...this.commonUniforms,
      },
      transparent: true,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
      vertexShader: `
        varying vec3 vNormal;
        varying vec2 vUv;
        void main() {
          vUv = uv;
          vNormal = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform vec3 color;
        uniform float base;
        uniform float rim;
        uniform float stripes;
        uniform float mode;
        uniform float brightness;
        uniform float realMe;
        uniform float revealMode;
        uniform float edgeFeather;
        uniform vec2 headCenter;
        uniform vec2 headRadius;
        uniform float lensEnabled;
        uniform vec2 lensCenter;
        uniform float lensRadius;
        varying vec3 vNormal;
        varying vec2 vUv;
        void main() {
          float facing = abs(normalize(vNormal).z);
          float edge = pow(clamp(1.0 - facing, 0.0, 1.0), 1.55);
          float fiber = 1.0;
          if (stripes > 0.0) {
            fiber = 0.62 + 0.38 * abs(sin(vUv.y * stripes * 3.14159));
          }
          vec3 rgb = color * brightness * (0.82 + 0.18 * fiber) + vec3(edge * 0.28);
          float xrayAlpha = base * fiber + edge * rim;
          float solidAlpha = base * 1.75 * fiber + edge * rim * 0.55;
          float alpha = mix(xrayAlpha, solidAlpha, mode);
          alpha *= 1.0 - 0.48 * realMe;
          float areaMask = 1.0;
          if (revealMode > 0.5) {
            vec2 radius = max(headRadius, vec2(1.0));
            if (revealMode > 1.5) radius *= vec2(0.72, 0.78);
            float ellipse = length((gl_FragCoord.xy - headCenter) / radius);
            float feather = max(edgeFeather, 0.015);
            areaMask = 1.0 - smoothstep(1.0 - feather, 1.0 + feather, ellipse);
          }
          float lensMask = 1.0;
          if (lensEnabled > 0.5) {
            float d = distance(gl_FragCoord.xy, lensCenter);
            lensMask = 1.0 - smoothstep(lensRadius * 0.92, lensRadius, d);
          }
          alpha *= areaMask * lensMask;
          if (alpha < 0.004) discard;
          gl_FragColor = vec4(rgb, clamp(alpha, 0.0, 0.92));
        }
      `,
    });
    material.userData.order = order;
    return material;
  }

  private buildAnatomy(): void {
    const BRAIN_FRONTAL = this.xrayMat(0xff8fa7, 0.2, 0.56, 1);
    const BRAIN_PARIETAL = this.xrayMat(0x8c8bff, 0.19, 0.58, 1);
    const BRAIN_TEMPORAL = this.xrayMat(0x61b8ff, 0.18, 0.6, 1);
    const BRAIN_CEREBELLUM = this.xrayMat(0x56dfc7, 0.21, 0.62, 1, 18);
    const CRANIUM = this.xrayMat(0xa9d9ff, 0.035, 0.58, 2);
    const SOFT_BONE = this.xrayMat(0x9dcced, 0.07, 0.66, 3);
    const MUSCLE = this.xrayMat(0xf05564, 0.12, 0.54, 4, 6);
    const BONE = this.xrayMat(0xd9efff, 0.19, 0.78, 5);
    const EYE = this.xrayMat(0x9de4ff, 0.09, 0.72, 6);
    const TOOTH = this.xrayMat(0xffffff, 0.4, 0.58, 7);
    const HAND = this.xrayMat(0xbfe5ff, 0.21, 0.75, 7);

    const blob = (
      parent: THREE.Object3D,
      material: THREE.Material,
      radii: Vec3,
      center: Vec3,
      shape: ((v: Vec3) => Vec3) | null = null,
      detail = 56
    ) => {
      const geometry = new THREE.SphereGeometry(1, detail, Math.max(28, Math.round(detail * 0.72)));
      const pos = geometry.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i++) {
        let v: Vec3 = [pos.getX(i), pos.getY(i), pos.getZ(i)];
        if (shape) v = shape(v);
        pos.setXYZ(i, v[0] * radii[0] + center[0], v[1] * radii[1] + center[1], v[2] * radii[2] + center[2]);
      }
      pos.needsUpdate = true;
      geometry.computeVertexNormals();
      const mesh = new THREE.Mesh(geometry, material);
      mesh.renderOrder = (material.userData?.order as number) || 0;
      mesh.frustumCulled = false;
      parent.add(mesh);
      return mesh;
    };

    blob(this.headGroups.outline, CRANIUM, [0.55, 0.57, 0.46], [0, 0.17, -0.16], (v) => {
      let [x, y, z] = v;
      if (y < -0.25 && z > 0) z *= Math.max(0.15, 1 + (y + 0.25) * 1.25);
      if (y < -0.62) y = -0.62 + (y + 0.62) * 0.38;
      return [x, y, z];
    });

    const folds = ([x, y, z]: Vec3): Vec3 => {
      const w =
        Math.sin(8.2 * x + 2.7 * Math.sin(7 * z)) +
        Math.sin(8.7 * y + 2.5 * Math.sin(7 * x)) +
        Math.sin(8.5 * z + 2.4 * Math.sin(6 * y));
      const k = 1 + 0.025 * w + 0.025 * Math.sin(w * 1.7);
      return [x * k, y * k, z * k];
    };
    const hemisphere = (side: number) => (v: Vec3): Vec3 => {
      let [x, y, z] = folds(v);
      if (x * side < 0) x *= 0.16;
      if (y < -0.48) y *= 0.82;
      return [x, y, z];
    };

    for (const side of [-1, 1]) {
      blob(this.headGroups.brain, BRAIN_FRONTAL, [0.245, 0.31, 0.22], [side * 0.17, 0.34, 0.02], hemisphere(side));
      blob(this.headGroups.brain, BRAIN_PARIETAL, [0.245, 0.28, 0.22], [side * 0.17, 0.06, -0.12], hemisphere(side));
      blob(this.headGroups.brain, BRAIN_TEMPORAL, [0.15, 0.18, 0.22], [side * 0.31, -0.17, 0.01], folds);
    }
    blob(this.headGroups.brain, BRAIN_CEREBELLUM, [0.25, 0.17, 0.19], [0, -0.31, -0.22], folds);
    new Tube(this.headGroups.brain, BRAIN_TEMPORAL, (t) => 0.012 + 0.008 * (1 - t), 24, 8).set(
      [[0, 0.37, 0.12], [0, 0.12, 0.18], [0, -0.12, 0.13], [0, -0.38, -0.05]],
      1
    );
    new Tube(this.headGroups.outline, SOFT_BONE, () => 0.008, 28, 6).set(
      [[0, 0.67, -0.03], [0, 0.46, 0.12], [0, 0.2, 0.16], [0, -0.02, 0.12]],
      1
    );
    new Tube(this.headGroups.outline, SOFT_BONE, () => 0.006, 22, 6).set(
      [[-0.48, 0.26, -0.04], [-0.31, 0.48, 0.02], [0, 0.58, 0.04], [0.31, 0.48, 0.02], [0.48, 0.26, -0.04]],
      1
    );

    const part = (
      layer: keyof typeof this.layers,
      ids: number[],
      factor: number,
      material: THREE.Material,
      profile = boneProfile,
      options: { segments?: number; sides?: number; inset?: number } = {}
    ) => {
      const tube = new Tube(this.layers[layer], material, profile, options.segments || 30, options.sides || 8);
      this.faceParts.push({ tube, ids, factor, inset: options.inset || 0 });
    };

    const FACE_OVAL = [
      234, 127, 162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251,
      389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
      148, 176, 149, 150, 136, 172, 58, 132, 93,
    ];
    part("outline", closed(FACE_OVAL), 0.008, SOFT_BONE, constant, { segments: 64 });
    part("skull", closed([234, 132, 172, 136, 150, 176, 152, 377, 400, 379, 365, 397, 361, 454]), 0.014, BONE, boneProfile, { segments: 52, inset: 0.02 });
    part("skull", [234, 117, 116, 123, 147, 93], 0.012, BONE, boneProfile, { segments: 34 });
    part("skull", [454, 346, 345, 352, 376, 323], 0.012, BONE, boneProfile, { segments: 34 });
    part("skull", [117, 116, 227, 234], 0.012, BONE, boneProfile, { segments: 28, inset: 0.035 });
    part("skull", [346, 345, 447, 454], 0.012, BONE, boneProfile, { segments: 28, inset: 0.035 });
    part("skull", [168, 6, 197, 195, 5, 4], 0.01, BONE, boneProfile, { segments: 30, inset: 0.025 });
    part("skull", closed([197, 198, 129, 98, 97, 2, 326, 327, 358, 420]), 0.007, SOFT_BONE, constant, { segments: 40 });
    part("skull", [117, 205, 206, 165, 0, 391, 426, 425, 346], 0.01, BONE, boneProfile, { segments: 40, inset: 0.06 });
    part("skull", [61, 91, 181, 84, 17, 314, 405, 321, 291], 0.009, SOFT_BONE, boneProfile, { segments: 40, inset: 0.12 });

    const ORBIT_A = [33, 160, 158, 157, 173, 133, 155, 154, 153, 145, 144];
    const ORBIT_B = [362, 385, 387, 386, 388, 263, 466, 374, 380, 381, 382];
    part("eyes", closed(ORBIT_A), 0.01, EYE, constant, { segments: 40 });
    part("eyes", closed(ORBIT_B), 0.01, EYE, constant, { segments: 40 });

    for (const ids of [
      [116, 213, 172], [123, 192, 136], [147, 187, 150],
      [345, 433, 397], [352, 416, 365], [376, 411, 379],
      [116, 205, 61], [345, 425, 291], [234, 187, 61], [454, 411, 291],
      [54, 71, 127], [21, 162, 234], [68, 139, 227],
      [284, 301, 356], [251, 389, 454], [298, 368, 447],
      [105, 104, 103], [66, 69, 67], [107, 108, 109],
      [336, 337, 338], [296, 299, 297], [334, 333, 332],
    ]) {
      part("muscles", ids, 0.017, MUSCLE, muscleProfile, { segments: 22 });
    }
    part("muscles", closed([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]), 0.009, MUSCLE, constant, { segments: 48 });
    part("muscles", closed([362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]), 0.009, MUSCLE, constant, { segments: 48 });
    part("muscles", closed([61, 185, 40, 37, 0, 267, 270, 409, 291, 375, 321, 314, 17, 84, 91, 146]), 0.014, MUSCLE, constant, { segments: 52 });

    const eyeGeo = new THREE.SphereGeometry(1, 24, 18);
    for (let i = 0; i < 2; i++) {
      const m = new THREE.Mesh(eyeGeo, EYE);
      m.renderOrder = EYE.userData.order;
      m.frustumCulled = false;
      this.layers.eyes.add(m);
      this.eyeMeshes.push(m);
    }

    const UPPER_TEETH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308];
    const LOWER_TEETH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
    for (const [ids, direction] of [
      [UPPER_TEETH, -1],
      [LOWER_TEETH, 1],
    ] as const) {
      for (let i = 1; i < ids.length - 1; i++) {
        this.teeth.push({
          id: ids[i],
          direction,
          tube: new Tube(this.layers.skull, TOOTH, (t) => 0.65 + 0.35 * Math.abs(t * 2 - 1), 7, 6),
        });
      }
    }

    const jointGeo = new THREE.SphereGeometry(1, 12, 8);
    for (let h = 0; h < 2; h++) {
      const group = new THREE.Group();
      this.overlayRoot.add(group);
      const bones = this.handEdges.map(() => new Tube(group, HAND, boneProfile, 10, 7));
      const joints: THREE.Mesh[] = [];
      for (let i = 0; i < 21; i++) {
        const mesh = new THREE.Mesh(jointGeo, HAND);
        mesh.renderOrder = HAND.userData.order;
        mesh.frustumCulled = false;
        group.add(mesh);
        joints.push(mesh);
      }
      this.handRigs.push({ group, bones, joints });
    }
  }

  public setMirrored(m: boolean): void {
    this.mirrored = m;
  }

  public setLayer(key: XRayLayerKey, visible: boolean): void {
    this.layerState[key] = visible;
    this.preset = null;
    this.emit(true);
  }

  public applyPreset(preset: XRayPreset): void {
    this.layerState = resolveXRayPresetLayers(preset);
    this.preset = preset;
    this.emit(true);
  }

  public setFit(partial: Partial<XRayFit>): void {
    this.fit = { ...this.fit, ...partial };
    this.applyFit();
    this.emit(true);
  }

  public resetFit(): void {
    this.fit = { width: 100, height: 100, depth: 100, x: 0, y: 0, z: 0 };
    this.applyFit();
    this.emit(true);
  }

  public setRenderMode(mode: XRayRenderMode): void {
    this.renderMode = mode;
    this.updateRenderSettings();
    this.emit(true);
  }

  public setBrightness(val: number): void {
    this.brightness = Math.max(60, Math.min(160, val));
    this.updateRenderSettings();
    this.emit(true);
  }

  public setRealThrough(val: number): void {
    this.realThrough = Math.max(0, Math.min(100, val));
    this.updateRenderSettings();
    this.emit(true);
  }

  public setEdgeFeather(val: number): void {
    this.edgeFeather = Math.max(4, Math.min(45, val));
    this.updateRenderSettings();
    this.emit(true);
  }

  public setRevealMode(mode: XRayRevealMode): void {
    this.revealMode = mode;
    this.updateRenderSettings();
    this.emit(true);
  }

  public toggleLens(): void {
    this.lensOn = !this.lensOn;
    this.updateLens();
    this.emit(true);
  }

  public setDebugDots(enabled: boolean): void {
    this.debugDots = enabled;
    this.emit(true);
  }

  private updateRenderSettings(): void {
    this.commonUniforms.mode.value = this.renderMode === "solid" ? 1 : 0;
    this.commonUniforms.brightness.value = this.brightness / 100;
    this.commonUniforms.realMe.value = this.realThrough / 100;
    this.commonUniforms.edgeFeather.value = this.edgeFeather / 100;
    this.commonUniforms.revealMode.value =
      this.revealMode === "head" ? 1 : this.revealMode === "face" ? 2 : 0;
  }

  private updateLens(): void {
    const d = this.pixelRatio;
    this.commonUniforms.lensEnabled.value = this.lensOn ? 1 : 0;
    this.commonUniforms.lensRadius.value = this.lensOn ? this.lensSpot.r * d : 0;
    this.commonUniforms.lensCenter.value.set(this.lensSpot.x * d, (this.H - this.lensSpot.y) * d);
    this.labelCanvas.style.pointerEvents = this.lensOn ? "auto" : "none";
    this.labelCanvas.style.cursor = this.lensOn ? "grab" : "default";

    if (this.lensOn) {
      const inner = Math.max(0, this.lensSpot.r - 3);
      this.lensShade.style.background =
        `radial-gradient(circle ${this.lensSpot.r}px at ${this.lensSpot.x}px ${this.lensSpot.y}px,` +
        `rgba(120,210,245,.035) 0,rgba(120,210,245,.035) ${inner}px,` +
        `rgba(240,250,255,.48) ${this.lensSpot.r - 1}px,rgba(0,0,0,.28) ${this.lensSpot.r + 2}px,rgba(0,0,0,.28) 100%)`;
      this.lensShade.style.opacity = "1";
    } else {
      this.lensShade.style.opacity = "0";
    }
  }

  public resize(): void {
    this.W = Math.max(1, this.container.clientWidth || window.innerWidth);
    this.H = Math.max(1, this.container.clientHeight || window.innerHeight);
    this.pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

    this.renderer.setPixelRatio(this.pixelRatio);
    this.renderer.setSize(this.W, this.H, false);

    this.labelCanvas.width = Math.round(this.W * this.pixelRatio);
    this.labelCanvas.height = Math.round(this.H * this.pixelRatio);
    this.ctx.setTransform(this.pixelRatio, 0, 0, this.pixelRatio, 0, 0);

    this.camera.left = -this.W / 2;
    this.camera.right = this.W / 2;
    this.camera.top = this.H / 2;
    this.camera.bottom = -this.H / 2;
    this.camera.updateProjectionMatrix();

    if (!this.lensSpot.x && !this.lensSpot.y) {
      this.lensSpot.x = this.W / 2;
      this.lensSpot.y = this.H / 2;
    } else {
      this.lensSpot.x = Math.min(this.W, Math.max(0, this.lensSpot.x));
      this.lensSpot.y = Math.min(this.H, Math.max(0, this.lensSpot.y));
    }
    this.updateLens();
    this.updateHeadUniforms();
  }

  private toWorld(list: Array<{ x: number; y: number; z?: number }>): Vec3[] {
    const vw = this.video.videoWidth || this.W;
    const vh = this.video.videoHeight || this.H;
    const scale = Math.max(this.W / vw, this.H / vh);
    return list.map((p) => [
      (this.mirrored ? 0.5 - p.x : p.x - 0.5) * vw * scale,
      (0.5 - p.y) * vh * scale,
      -(p.z || 0) * vw * scale,
    ]);
  }

  private smoothPoints(previous: Vec3[] | null, next: Vec3[]): Vec3[] {
    if (!previous || previous.length !== next.length) return next.map((p) => [...p] as Vec3);
    return next.map((p, i) => {
      const m = length(sub(p, previous[i]));
      const amount = Math.min(0.92, 0.3 + m / 42);
      return mix(previous[i], p, amount);
    });
  }

  private applyFit(): void {
    this.overlayRoot.scale.set(this.fit.width / 100, this.fit.height / 100, this.fit.depth / 100);
    const unit = this.faceWidth || 180;
    this.overlayRoot.position.set(
      (this.fit.x * unit) / 100,
      (this.fit.y * unit) / 100,
      (this.fit.z * unit) / 100
    );
    this.updateHeadUniforms();
  }

  private updateHeadUniforms(): void {
    if (!this.facePose) return;
    const d = this.pixelRatio;
    this.commonUniforms.headCenter.value.set(
      (this.W * 0.5 + (this.facePose.origin[0] * this.fit.width) / 100 + this.overlayRoot.position.x) * d,
      (this.H * 0.5 + (this.facePose.origin[1] * this.fit.height) / 100 + this.overlayRoot.position.y) * d
    );
    this.commonUniforms.headRadius.value.set(
      Math.max(1, ((this.faceWidth * 0.72 * this.fit.width) / 100) * d),
      Math.max(1, ((this.faceHeight * 0.8 * this.fit.height) / 100) * d)
    );
  }

  private updateFace(points: Vec3[]): void {
    if (points.length < 468) return;
    const rawX = sub(points[234], points[454]);
    const width = length(rawX);
    if (width < 10) return;

    let X = norm(rawX);
    let rawY = sub(points[10], points[152]);
    rawY = sub(rawY, mul(X, dot(rawY, X)));
    let Y = norm(rawY);
    if (length(Y) < 0.01) Y = [0, 1, 0];
    let Z = norm(cross(X, Y));
    if (Z[2] < 0) {
      X = mul(X, -1);
      Z = norm(cross(X, Y));
    }

    const origin = mix(points[234], points[454], 0.5);
    const center = sub(origin, mul(Z, width * 0.055));
    const height = length(sub(points[10], points[152]));

    this.faceWidth = width;
    this.faceHeight = height;
    this.facePose = { origin, X, Y, Z, width, height };

    for (const group of Object.values(this.headGroups)) {
      group.matrix.set(
        X[0] * width, Y[0] * width, Z[0] * width, origin[0],
        X[1] * width, Y[1] * width, Z[1] * width, origin[1],
        X[2] * width, Y[2] * width, Z[2] * width, origin[2],
        0, 0, 0, 1
      );
      group.matrixWorldNeedsUpdate = true;
    }

    for (const partInfo of this.faceParts) {
      const path = partInfo.ids.map((id) =>
        partInfo.inset ? mix(points[id], center, partInfo.inset) : points[id]
      );
      partInfo.tube.set(path, width * partInfo.factor);
    }

    for (const tooth of this.teeth) {
      const root = mix(points[tooth.id], center, 0.09);
      const start = add(root, mul(Y, tooth.direction * width * 0.005));
      const tip = add(root, mul(Y, tooth.direction * width * 0.046));
      tooth.tube.set([start, tip], width * 0.006);
    }

    const eyeSets = [
      { center: [33, 133, 159, 145], width: [33, 133], height: [159, 145] },
      { center: [362, 263, 386, 374], width: [362, 263], height: [386, 374] },
    ];
    eyeSets.forEach((set, index) => {
      const avg = set.center
        .reduce<Vec3>((sum, id) => add(sum, points[id]), [0, 0, 0])
        .map((v) => v / set.center.length) as Vec3;
      const eyeW = length(sub(points[set.width[0]], points[set.width[1]]));
      const eyeH = length(sub(points[set.height[0]], points[set.height[1]]));
      const mesh = this.eyeMeshes[index];
      mesh.position.set(avg[0], avg[1], avg[2] + 1);
      mesh.scale.set(Math.max(2, eyeW * 0.43), Math.max(2, eyeH * 0.48), Math.max(2, eyeW * 0.22));
    });

    this.applyFit();
  }

  private poseHand(rig: { bones: Tube[]; joints: THREE.Mesh[] }, points: Vec3[]): void {
    const palm = Math.max(12, length(sub(points[9], points[0])));
    this.handEdges.forEach(([a, b], i) => rig.bones[i].set([points[a], points[b]], palm * 0.035));
    rig.joints.forEach((mesh, i) => {
      const p = points[i];
      mesh.position.set(p[0], p[1], p[2]);
      mesh.scale.setScalar(palm * (i === 0 ? 0.052 : 0.031));
    });
  }

  private headLocal(x: number, y: number, z: number): Vec3 {
    if (!this.facePose) return [0, 0, 0];
    return add(
      this.facePose.origin,
      add(
        mul(this.facePose.X, this.facePose.width * x),
        add(mul(this.facePose.Y, this.facePose.width * y), mul(this.facePose.Z, this.facePose.width * z))
      )
    );
  }

  private screenPoint(p: Vec3): { x: number; y: number } {
    return {
      x: this.W * 0.5 + (p[0] * this.fit.width) / 100 + this.overlayRoot.position.x,
      y: this.H * 0.5 - ((p[1] * this.fit.height) / 100 + this.overlayRoot.position.y),
    };
  }

  private drawColumn(items: Array<{ x: number; y: number; text: string }>, dir: number): void {
    if (!items.length) return;
    items.sort((a, b) => a.y - b.y);
    const xs = items.map((item) => item.x);
    const labelX =
      dir < 0
        ? Math.max(108, Math.min(this.W * 0.42, Math.min(...xs) - 34))
        : Math.min(this.W - 116, Math.max(this.W * 0.58, Math.max(...xs) + 34));
    const gap = Math.min(19, (this.H - 36) / Math.max(1, items.length - 1));
    const ys = items.map((item) => Math.max(18, Math.min(this.H - 18, item.y)));
    for (let i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + gap);
    const overflow = ys[ys.length - 1] - (this.H - 18);
    if (overflow > 0) for (let i = 0; i < ys.length; i++) ys[i] -= overflow;
    const underflow = 18 - ys[0];
    if (underflow > 0) for (let i = 0; i < ys.length; i++) ys[i] += underflow;

    const ctx = this.ctx;
    ctx.save();
    ctx.font = `${this.W < 430 ? 9 : 10}px system-ui, sans-serif`;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(220, 239, 250, .66)";
    ctx.fillStyle = "#f1f8fc";
    ctx.shadowColor = "rgba(0,0,0,.9)";
    ctx.shadowBlur = 4;
    ctx.textBaseline = "middle";
    ctx.textAlign = dir < 0 ? "right" : "left";

    items.forEach((item, index) => {
      const y = ys[index];
      const elbowX = labelX + (dir < 0 ? 8 : -8);
      ctx.beginPath();
      ctx.moveTo(item.x, item.y);
      ctx.lineTo(elbowX, y);
      ctx.lineTo(labelX, y);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(item.x, item.y, 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText(item.text, labelX + dir * 5, y, this.W * 0.28);
    });
    ctx.restore();
  }

  private drawLabels(hasFace: boolean): void {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.W, this.H);

    if (this.lensOn) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(this.lensSpot.x, this.lensSpot.y, this.lensSpot.r, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(235, 249, 255, .72)";
      ctx.lineWidth = 1.4;
      ctx.shadowColor = "rgba(0,0,0,.8)";
      ctx.shadowBlur = 5;
      ctx.stroke();
      ctx.restore();
    }

    if (!hasFace || !this.face) return;

    if (this.debugDots) {
      ctx.save();
      ctx.fillStyle = "rgba(123, 224, 255, .82)";
      for (let i = 0; i < this.face.length; i += 17) {
        const p = this.screenPoint(this.face[i]);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.35, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    if (!this.layerState.labels) return;

    const left: Array<{ x: number; y: number; text: string }> = [];
    const right: Array<{ x: number; y: number; text: string }> = [];
    for (const def of this.labelDefinitions) {
      if (!this.layerState[def.layer]) continue;
      const point = def.local ? this.headLocal(...def.local) : this.face[def.index!];
      if (!point) continue;
      const p = this.screenPoint(point);
      if (this.lensOn && Math.hypot(p.x - this.lensSpot.x, p.y - this.lensSpot.y) > this.lensSpot.r) continue;
      (def.side < 0 ? left : right).push({ x: p.x, y: p.y, text: def.text });
    }

    if (this.layerState.hands) {
      for (const hand of this.handPoints) {
        if (!hand) continue;
        const items = [
          { point: hand[0], text: "CARPALS" },
          { point: hand[9], text: "METACARPALS" },
          { point: hand[8], text: "PHALANGES" },
        ]
          .map((item) => ({ ...this.screenPoint(item.point), text: item.text }))
          .filter((item) => !this.lensOn || Math.hypot(item.x - this.lensSpot.x, item.y - this.lensSpot.y) <= this.lensSpot.r);
        if (hand[0][0] < 0) left.push(...items);
        else right.push(...items);
      }
    }

    this.drawColumn(left, -1);
    this.drawColumn(right, 1);
  }

  public start(): void {
    if (this.running) return;
    this.running = true;
    this.fpsStart = performance.now();
    const loop = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      this.render(now);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private render(now: number): void {
    const cw = this.container.clientWidth || 1280;
    const ch = this.container.clientHeight || 720;
    if (cw !== this.W || ch !== this.H) this.resize();

    if (this.video.readyState >= 2 && this.video.currentTime !== this.lastVideoTime && now - this.lastInferMs >= 30) {
      this.lastVideoTime = this.video.currentTime;
      this.lastInferMs = now;
      const vw = this.video.videoWidth || 1280;
      const vh = this.video.videoHeight || 720;
      let src: HTMLVideoElement | HTMLCanvasElement = this.video;
      if (vw > 640) {
        const iw = 640;
        const ih = Math.max(180, Math.round((vh / vw) * 640));
        if (this.inferCanvas.width !== iw || this.inferCanvas.height !== ih) {
          this.inferCanvas.width = iw;
          this.inferCanvas.height = ih;
        }
        this.inferCanvas.getContext("2d")?.drawImage(this.video, 0, 0, iw, ih);
        src = this.inferCanvas;
      }

      void Promise.all([visionManager.getFaceLandmarker(), visionManager.getGestureRecognizer()]).then(
        ([faceLM, handLM]) => {
          if (!this.running) return;
          if (faceLM) {
            try {
              const res = faceLM.detectForVideo(src, visionManager.nextFaceTimestamp(now));
              const detected = res.faceLandmarks?.[0];
              if (detected) {
                this.face = this.smoothPoints(this.face, this.toWorld(detected));
                this.faceSeen = performance.now();
                this.updateFace(this.face);
              }
            } catch {
              // Skip transient frame
            }
          }
          if (handLM) {
            try {
              const res = handLM.recognizeForVideo(src, visionManager.nextGestureTimestamp(now));
              const found = (res.landmarks || []).map((l) => this.toWorld(l));
              const used = [false, false];
              for (const points of found) {
                const free = [0, 1].filter((i) => !used[i]);
                if (!free.length) break;
                let chosen = free[0];
                let bestDist = Infinity;
                for (const i of free) {
                  const d = this.handPoints[i] ? length(sub(points[0], this.handPoints[i]![0])) : Infinity;
                  if (d < bestDist) {
                    bestDist = d;
                    chosen = i;
                  }
                }
                used[chosen] = true;
                this.handSeen[chosen] = performance.now();
                this.handPoints[chosen] = this.smoothPoints(bestDist < 260 ? this.handPoints[chosen] : null, points);
                this.poseHand(this.handRigs[chosen], this.handPoints[chosen]!);
              }
              for (const i of [0, 1] as const) {
                if (!used[i] && performance.now() - this.handSeen[i] > 380) this.handPoints[i] = null;
              }
            } catch {
              // Skip transient frame
            }
          }
        }
      );
    }

    if (this.face && now - this.faceSeen > 650) {
      this.face = null;
      this.facePose = null;
    }

    const hasFace = !!(this.face && now - this.faceSeen <= 650);
    this.layers.skull.visible = hasFace && this.layerState.skull;
    this.layers.brain.visible = hasFace && this.layerState.brain;
    this.layers.muscles.visible = hasFace && this.layerState.muscles;
    this.layers.eyes.visible = hasFace && this.layerState.eyes;
    this.layers.outline.visible = hasFace && this.layerState.outline;
    this.handRigs.forEach((rig, i) => {
      rig.group.visible = !!(this.layerState.hands && this.handPoints[i]);
    });

    this.renderer.render(this.scene, this.camera);
    this.drawLabels(hasFace);

    this.fpsFrames++;
    if (now - this.fpsStart >= 1000) {
      this.fps = Math.round((this.fpsFrames * 1000) / (now - this.fpsStart));
      this.fpsFrames = 0;
      this.fpsStart = now;
    }
    if (now - this.lastEmitMs > 250) this.emit(false, now);
  }

  private emit(force = false, now = performance.now()): void {
    if (!force && now - this.lastEmitMs < 200) return;
    this.lastEmitMs = now;
    const hasFace = !!(this.face && now - this.faceSeen <= 650);
    this.onChange?.({
      status: hasFace
        ? "Anatomy locked — turn your head, open your mouth, or hold up a hand."
        : "Look directly at the camera to align X-Ray anatomy.",
      liveBadge: hasFace ? "FACE LOCKED" : "SEARCHING FOR FACE",
      faceLocked: hasFace,
      handsCount: this.handPoints.filter(Boolean).length,
      fps: this.fps,
      layers: { ...this.layerState },
      preset: this.preset,
      fit: { ...this.fit },
      renderMode: this.renderMode,
      brightness: this.brightness,
      realThrough: this.realThrough,
      edgeFeather: this.edgeFeather,
      revealMode: this.revealMode,
      lensOn: this.lensOn,
      debugDots: this.debugDots,
    });
  }

  public dispose(): void {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.labelCanvas.removeEventListener("pointerdown", this.onPointerDown);
    this.labelCanvas.removeEventListener("pointermove", this.onPointerMove);
    this.labelCanvas.removeEventListener("wheel", this.onWheel);

    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      mesh.geometry?.dispose();
      const mat = mesh.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat?.dispose();
    });
    this.renderer.dispose();

    this.glCanvas.remove();
    this.lensShade.remove();
    this.labelCanvas.remove();
  }
}
