/**
 * The drawing taken apart, in 3D.
 *
 * Each stage of the drawing is a sheet of tracing paper carrying only what was
 * added at that stage, read from its layer map (tools/stage-layers.py): red is
 * how dark each mark is, green when in the stage it goes down, blue the marks
 * blurred, for the shadow a raised sheet casts. Laid flat, the sheets give the
 * finished drawing back exactly. Every colour here is worked in the same sRGB
 * numbers the photos were cleaned in, so black at each mark's darkness over
 * the paper is the photo again. Lifted apart, they show how it was built.
 *
 * Mounted by Layers.astro, which keeps the photographs on the page and drops
 * this view if anything here fails.
 */
import { Mesh, NoColorSpace, PerspectiveCamera, PlaneGeometry, Scene, ShaderMaterial, TextureLoader, Vector3, WebGLRenderer } from 'three';
import type { IUniform, Texture } from 'three';
import { fitRing } from './pen';

interface Data {
  /** The drawing's width over its height. */
  aspect: number;
  /** Room kept clear round it, as fractions of the view's width and height.
   *  The poster in Layers.astro is inset by the same. */
  margin: [number, number];
  layers: { src: string; caption: string }[];
}

type Vec3 = [number, number, number];

const FOV = 18;
const RAD = Math.PI / 180;
/** How far out a sheet waits, in sheet heights, before it is laid on. */
const LIFT = 0.55;
/** Where the light is: a shadow on the paper falls from the point of its
 *  sheet this much left and up, per sheet height the sheet is raised. */
const LIGHT = [-0.16, 0.22];
/** Taken apart, the sheets come off one after another, the top one first:
 *  each starts this much of the way after the one above it. */
const PEEL = 0.07;

/** The paper of the cleaned photos (as their JPEGs decode), the pen as it
 *  looks on paper, and graphite for the edge of a sheet. sRGB numbers. */
const PAPER: Vec3 = [246 / 255, 241 / 255, 235 / 255];
const PEN: Vec3 = [0, 112 / 255, 71 / 255];
const GRAPHITE: Vec3 = [42 / 255, 43 / 255, 46 / 255];

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** x moved toward `to` by at most `by`. */
const toward = (x: number, to: number, by: number) => (x < to ? Math.min(to, x + by) : Math.max(to, x - by));
/** x closing on `to`, most of the way in about `tau` seconds. */
const follow = (x: number, to: number, dt: number, tau: number) => to + (x - to) * Math.exp(-dt / tau);
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const smoothstep = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// ── Shaders ──────────────────────────────────────────────────────────────────
// Colours go in and out as sRGB numbers, unconverted, and the blending is done
// on those, the way the photos were cleaned.

const FLAT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/** A sheet of tracing paper is never quite flat: it bows a little, and more
 *  while it is being moved. */
const BOWED = /* glsl */ `
  uniform float uBow;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec3 p = position;
    p.z += uBow * sin(3.14159265 * uv.x) * sin(3.14159265 * uv.y);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`;

const BOX = /* glsl */ `
  // 1 inside a rectangle of half-size h, fading to 0 over blur either side
  // of its edge.
  float box(vec2 p, vec2 h, float blur) {
    vec2 d = abs(p) - h;
    float o = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
    return 1.0 - smoothstep(-blur, blur, o);
  }
`;

/** One stage's sheet. Its marks come in along their own times: green says
 *  when, 0 … 254 through the stage, and everything at or before uP is down.
 *  Just behind that point the line is still wet pen; then it is pencil. */
const SHEET = /* glsl */ `
  uniform sampler2D uMap;
  uniform float uP;
  uniform float uWet;
  uniform float uInk;
  uniform float uSheet;
  uniform float uRim;
  uniform float uHot;
  uniform vec3 uPaper;
  uniform vec3 uPen;
  uniform vec3 uGraphite;
  varying vec2 vUv;

  const float POINT = 0.05;

  void main() {
    vec4 t = texture2D(uMap, vUv);
    float when = t.g * (255.0 / 254.0);
    float a = t.r * (1.0 - smoothstep(uP - POINT, uP, when)) * uInk;
    vec3 ink = uPen * smoothstep(uP - 0.18, uP - POINT * 0.5, when) * uWet;

    // the edge of the sheet, about a pixel and a half wide at any angle
    vec2 e = min(vUv, 1.0 - vUv) / fwidth(vUv);
    float rim = (1.0 - smoothstep(0.5, 1.6, min(e.x, e.y))) * uRim * (1.0 + uHot);
    vec3 rimColor = mix(uGraphite, uPen, uHot);

    // the sheet, the marks over it, the edge over both
    float a1 = a + uSheet * (1.0 - a);
    vec3 c = (ink * a + uPaper * uSheet * (1.0 - a)) / max(a1, 1e-4);
    float a2 = rim + a1 * (1.0 - rim);
    c = (rimColor * rim + c * a1 * (1.0 - rim)) / max(a2, 1e-4);
    gl_FragColor = vec4(c, a2);
  }
`;

/** The paper under them, and the shadows of the sheets above it: each casts
 *  its marks, blurred more the higher it is, and faintly the sheet itself. */
const paper = (n: number) => /* glsl */ `
  uniform vec3 uPaper;
  uniform vec2 uSize;
  uniform vec2 uLight;
  ${Array.from({ length: n }, (_, k) => `uniform sampler2D uMap${k};\n  uniform vec3 uCast${k};`).join('\n  ')}
  varying vec2 vUv;
  ${BOX}

  // c: how high the sheet is, how much of its marks are down, how much of
  // the sheet is there
  float shade(sampler2D map, vec3 c) {
    if (c.y + c.z <= 0.0) return 0.0;
    vec2 q = (vUv - 0.5) * uSize + c.x * uLight;
    float marks = textureLod(map, q / uSize + 0.5, log2(1.0 + c.x * 40.0)).b * box(q, uSize * 0.5, 0.002);
    float sheet = box(q, uSize * 0.5, 0.008 + c.x * 0.05);
    return (c.y * marks * 0.22 + c.z * sheet * 0.025) / (1.0 + c.x);
  }

  void main() {
    float lit = 1.0;
    ${Array.from({ length: n }, (_, k) => `lit *= 1.0 - shade(uMap${k}, uCast${k});`).join('\n    ')}
    gl_FragColor = vec4(uPaper * lit, 1.0);
  }
`;

/** The paper's own shadow on the page, after the prints' --lift. */
const PAGE = /* glsl */ `
  uniform vec2 uSize;
  uniform float uPad;
  uniform float uDark;
  varying vec2 vUv;
  ${BOX}
  void main() {
    vec2 p = (vUv - 0.5) * (uSize + 2.0 * uPad);
    vec2 h = uSize * 0.5;
    float a = mix(0.3, 0.7, uDark) * box(p + vec2(0.0, mix(0.016, 0.022, uDark)), h - 0.016, mix(0.035, 0.045, uDark))
            + mix(0.14, 0.5, uDark) * box(p + vec2(0.0, 0.0016), h, 0.003);
    gl_FragColor = vec4(0.0, 0.0, 0.0, min(a, 1.0));
  }
`;

// ── The view ─────────────────────────────────────────────────────────────────

export async function mount(root: HTMLElement): Promise<void> {
  const data = JSON.parse(root.dataset.layers ?? '') as Data;
  const N = data.layers.length;
  const W = data.aspect;
  const H = 1;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const mouse = matchMedia('(hover: hover) and (pointer: fine)').matches;

  const view = root.querySelector<HTMLElement>('.layers-stage')!;
  const poster = view.querySelector('img')!;
  const now = root.querySelector<HTMLElement>('.layers-now')!;
  const hint = root.querySelector<HTMLElement>('.layers-hint')!;
  const tags = [...root.querySelectorAll<HTMLElement>('[data-tag]')];
  const steps = [...root.querySelectorAll<HTMLButtonElement>('[data-stage]')];
  const apartButton = root.querySelector<HTMLButtonElement>('[data-act="apart"]')!;
  const againButton = root.querySelector<HTMLButtonElement>('[data-act="again"]')!;
  const live = root.querySelector<HTMLElement>('[data-say]')!;

  const renderer = new WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-hidden', 'true');

  // The layer maps are data, not pictures: no colour conversion on the way
  // in, sharp at an angle.
  const loader = new TextureLoader();
  const maps: Texture[] = await Promise.all(data.layers.map((layer) => loader.loadAsync(layer.src)));
  const anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  for (const map of maps) {
    map.colorSpace = NoColorSpace;
    map.anisotropy = anisotropy;
  }

  // A stage is given time in proportion to how much it adds, more or less, so
  // the pencil seems to move at one speed.
  const shares = (() => {
    const c = document.createElement('canvas');
    c.width = 60;
    c.height = 80;
    const g = c.getContext('2d', { willReadFrequently: true });
    if (!g) return maps.map(() => 1 / N);
    const sums = maps.map((map) => {
      g.clearRect(0, 0, 60, 80);
      g.drawImage(map.image as CanvasImageSource, 0, 0, 60, 80);
      const px = g.getImageData(0, 0, 60, 80).data;
      let sum = 0;
      for (let i = 0; i < px.length; i += 4) sum += px[i];
      return sum;
    });
    const total = sums.reduce((a, b) => a + b, 0) || 1;
    return sums.map((s) => s / total);
  })();

  // ── The scene: the paper's shadow, the paper, a sheet per stage ──
  const scene = new Scene();
  const camera = new PerspectiveCamera(FOV, 1, 0.01, 50);
  const PAD = 0.12;
  const common = { transparent: true, depthTest: false, depthWrite: false };

  const page = new ShaderMaterial({
    ...common,
    vertexShader: FLAT,
    fragmentShader: PAGE,
    uniforms: { uSize: { value: [W, H] }, uPad: { value: PAD }, uDark: { value: 0 } },
  });
  const pageMesh = new Mesh(new PlaneGeometry(W + 2 * PAD, H + 2 * PAD), page);
  pageMesh.renderOrder = 0;
  scene.add(pageMesh);

  const paperUniforms: Record<string, IUniform> = {
    uPaper: { value: PAPER },
    uSize: { value: [W, H] },
    uLight: { value: LIGHT },
  };
  maps.forEach((map, k) => {
    paperUniforms[`uMap${k}`] = { value: map };
    paperUniforms[`uCast${k}`] = { value: [0, 0, 0] };
  });
  const paperMesh = new Mesh(
    new PlaneGeometry(W, H),
    new ShaderMaterial({ ...common, vertexShader: FLAT, fragmentShader: paper(N), uniforms: paperUniforms }),
  );
  paperMesh.renderOrder = 1;
  scene.add(paperMesh);

  const sheetShape = new PlaneGeometry(W, H, 12, 16);
  const sheets = maps.map((map, k) => {
    const material = new ShaderMaterial({
      ...common,
      vertexShader: BOWED,
      fragmentShader: SHEET,
      uniforms: {
        uMap: { value: map },
        uP: { value: 1.1 },
        uWet: { value: 0 },
        uInk: { value: 1 },
        uSheet: { value: 0 },
        uRim: { value: 0 },
        uHot: { value: 0 },
        uBow: { value: 0 },
        uPaper: { value: PAPER },
        uPen: { value: PEN },
        uGraphite: { value: GRAPHITE },
      },
    });
    const mesh = new Mesh(sheetShape, material);
    mesh.renderOrder = 2 + k;
    scene.add(mesh);
    return {
      mesh,
      u: material.uniforms,
      /** How far it is laid on (1) or taken off (0). */
      there: 1,
      /** How much of it is drawn, 0 … 1 through its own times. */
      drawn: 1,
      /** How much of the line just drawn is still pen-green. */
      wet: 0,
      hot: 0,
      /** Seconds to draw it, at the one speed. */
      takes: 0.8 + 2 * shares[k] ** 0.75,
      /** How far it is lifted off the sheet below, 0 … 1. */
      off: 0,
      z: 0,
    };
  });

  // ── State ──
  let stage = N; // the sheets up to this one are laid on; 0 is the blank page
  let apartGoal = 0; // 1 = taken apart
  let apartT = 0; // on its way there, 0 … 1
  let yawUser = 0; // the reader's own turn, in degrees, on top of the set view
  let pitchUser = 0;
  let spinYaw = 0; // degrees a second, after a flick
  let spinPitch = 0;
  let homing = false; // turning back to face on, when it is put back together
  let parYaw = 0; // a little give toward the mouse
  let parPitch = 0;
  let parYawGoal = 0;
  let parPitchGoal = 0;
  let hot = -1; // the sheet under the pointer
  let playing = false;
  let telling = false; // the opening is drawing the stages, one by one
  let seq = 0;
  let turned = false;
  let dragging = false;
  let started = false;
  let visible = false;
  let dark = document.documentElement.dataset.theme === 'dark';
  let cam = { d: 0, cx: 0, cy: 0 };
  let placed = false;
  let basis = { back: [0, 0, 1], right: [1, 0, 0], up: [0, 1, 0] };
  let width = 1;
  let height = 1;

  // ── Waiting on time, or on the state, for the opening sequence ──
  type Waiter = { left: number; test?: () => boolean; done: (ok: boolean) => void };
  let waiters: Waiter[] = [];
  const wait = (seconds: number) =>
    new Promise<boolean>((done) => {
      waiters.push({ left: seconds, done });
      kick();
    });
  const until = (test: () => boolean) =>
    new Promise<boolean>((done) => {
      waiters.push({ left: 0, test, done });
      kick();
    });
  /** Stop the opening sequence, if it is running. Says whether it was. */
  const stop = () => {
    const was = playing;
    playing = telling = false;
    seq++;
    const pending = waiters;
    waiters = [];
    pending.forEach((w) => w.done(false));
    return was;
  };

  /** The set view when taken apart: from the left and above, so the sheets
   *  step down and to the right in the order they were drawn. A narrow view
   *  looks down more, so the stack runs down the screen instead of across. */
  const preset = () => {
    const t = clamp((camera.aspect - 0.65) / 0.7, 0, 1);
    return { yaw: lerp(-16, -36, t), pitch: lerp(30, 17, t), gap: lerp(0.34, 0.42, t) };
  };

  /** Where the camera has to be, looking from (yaw, pitch), for every corner
   *  given to be in view, inside the margin, with the whole lot centred. */
  const fit = (yaw: number, pitch: number, corners: number[][]) => {
    const y = yaw * RAD;
    const p = pitch * RAD;
    const back = [Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)];
    const right = [Math.cos(y), 0, -Math.sin(y)];
    const up = [-Math.sin(p) * Math.sin(y), Math.cos(p), -Math.sin(p) * Math.cos(y)];
    const tanY = Math.tan((FOV / 2) * RAD);
    const sx = (1 - 2 * data.margin[0]) * tanY * camera.aspect;
    const sy = (1 - 2 * data.margin[1]) * tanY;
    const pts = corners.map((c) => [dot(c, right), dot(c, up), dot(c, back)]);
    const zMid = pts.reduce((sum, q) => sum + q[2], 0) / pts.length;
    let cx = 0;
    let cy = 0;
    let d = 1;
    const far = () => {
      d = 0;
      for (const [x, yy, z] of pts) d = Math.max(d, z + Math.abs(x - cx) / sx, z + Math.abs(yy - cy) / sy);
    };
    for (let i = 0; i < 4; i++) {
      far();
      let x0 = Infinity;
      let x1 = -Infinity;
      let y0 = Infinity;
      let y1 = -Infinity;
      for (const [x, yy, z] of pts) {
        const k = 1 / (d - z);
        x0 = Math.min(x0, (x - cx) * k);
        x1 = Math.max(x1, (x - cx) * k);
        y0 = Math.min(y0, (yy - cy) * k);
        y1 = Math.max(y1, (yy - cy) * k);
      }
      cx += ((x0 + x1) / 2) * (d - zMid);
      cy += ((y0 + y1) / 2) * (d - zMid);
    }
    far();
    return { d, cx, cy, back, right, up };
  };

  /** The sheet under a point on the screen: the nearest one laid on. */
  const pick = (clientX: number, clientY: number) => {
    if (apartT < 0.5) return -1;
    for (let k = N - 1; k >= 0; k--) {
      if (k >= stage || +tags[k].style.opacity < 0.5) continue;
      const t = tags[k].getBoundingClientRect();
      if (clientX >= t.left && clientX <= t.right && clientY >= t.top && clientY <= t.bottom) return k;
    }
    const r = view.getBoundingClientRect();
    const nx = ((clientX - r.left) / r.width) * 2 - 1;
    const ny = 1 - ((clientY - r.top) / r.height) * 2;
    const tanY = Math.tan((FOV / 2) * RAD);
    const { back, right, up } = basis;
    const dir = [0, 1, 2].map((i) => nx * tanY * camera.aspect * right[i] + ny * tanY * up[i] - back[i]);
    const o = camera.position;
    for (let k = N - 1; k >= 0; k--) {
      const s = sheets[k];
      if (k >= stage || s.there < 0.5 || Math.abs(dir[2]) < 1e-6) continue;
      const t = (s.z - o.z) / dir[2];
      if (t <= 0) continue;
      if (Math.abs(o.x + t * dir[0]) <= W / 2 && Math.abs(o.y + t * dir[1]) <= H / 2) return k;
    }
    return -1;
  };

  // ── One frame ──
  /** Moves everything on by dt seconds. Says whether anything is still moving. */
  const step = (dt: number) => {
    let busy = waiters.length > 0 || dragging;
    waiters = waiters.filter((w) => {
      if (w.test ? w.test() : (w.left -= dt) <= 0) {
        w.done(true);
        return false;
      }
      return true;
    });

    apartT = toward(apartT, apartGoal, reduce ? 1 : dt / 1.4);
    const apart = ease(apartT);
    busy ||= apartT !== apartGoal;
    // how far each sheet is lifted off the one below
    const off = sheets.map((_, k) => ease(clamp((apartT - (N - 1 - k) * PEEL) / (1 - (N - 1) * PEEL), 0, 1)));

    // Sheets are laid on in order and each drawn once the one before it is
    // done; taken off last first, rubbed out before they go. Several waiting
    // at once go quicker, so a jump of three stages does not take all day.
    const waiting = sheets.filter((s, k) => k < stage && s.drawn < 1).length;
    const pace = 1 + Math.max(0, waiting - 1) * 0.9;
    const anyHot = hot >= 0 ? 1 : 0;
    sheets.forEach((s, k) => {
      if (k < stage) {
        s.there = toward(s.there, 1, reduce ? 1 : dt / (0.1 + 0.5 * apart));
        if (s.there >= 1 && (k === 0 || sheets[k - 1].drawn >= 1) && s.drawn < 1) {
          s.drawn = toward(s.drawn, 1, (dt * pace) / s.takes);
          s.wet = 1;
        } else if (s.drawn >= 1) {
          s.wet = toward(s.wet, 0, dt / 0.7);
        }
      } else {
        s.wet = 0;
        if (k === N - 1 || sheets[k + 1].drawn <= 0.35) s.drawn = toward(s.drawn, 0, dt / 0.4);
        if (s.drawn <= 0) s.there = toward(s.there, 0, reduce ? 1 : dt / (0.1 + 0.45 * apart));
      }
      s.hot = toward(s.hot, k === hot ? 1 : 0, dt / 0.2);
      const goal = k < stage ? 1 : 0;
      busy ||= s.there !== goal || s.drawn !== goal || s.wet !== 0 || s.hot !== (k === hot ? 1 : 0);
    });

    // The angle: the set view as far as it is taken apart, the reader's own
    // turn on top, and a little give toward the mouse.
    const set = preset();
    if (!dragging && (spinYaw || spinPitch)) {
      yawUser += spinYaw * dt;
      pitchUser += spinPitch * dt;
      const f = Math.exp(-dt / 0.3);
      spinYaw *= f;
      spinPitch *= f;
      if (Math.abs(spinYaw) < 0.5 && Math.abs(spinPitch) < 0.5) spinYaw = spinPitch = 0;
      busy = true;
    }
    if (homing) {
      yawUser = follow(yawUser, 0, dt, reduce ? 0.001 : 0.3);
      pitchUser = follow(pitchUser, 0, dt, reduce ? 0.001 : 0.3);
      if (Math.abs(yawUser) + Math.abs(pitchUser) < 0.02) yawUser = pitchUser = 0;
      homing = yawUser !== 0 || pitchUser !== 0;
      busy ||= homing;
    }
    // Never so far round that the sheets go edge on and the drawing with them
    yawUser = clamp(yawUser, -60 - set.yaw * apart, 60 - set.yaw * apart);
    pitchUser = clamp(pitchUser, -20 - set.pitch * apart, 65 - set.pitch * apart);
    parYaw = follow(parYaw, parYawGoal, dt, 0.35);
    parPitch = follow(parPitch, parPitchGoal, dt, 0.35);
    busy ||= Math.abs(parYaw - parYawGoal) + Math.abs(parPitch - parPitchGoal) > 0.01;
    const yaw = set.yaw * apart + yawUser + parYaw;
    const pitch = set.pitch * apart + pitchUser + parPitch;

    // Where everything is.
    const sheetAlpha = dark ? 0.58 : 0.3;
    const rimAlpha = dark ? 0.5 : 0.32;
    sheets.forEach((s, k) => {
      const there = ease(s.there);
      s.off = off[k];
      s.z = ((k + 1) * set.gap + (1 - there) * LIFT) * off[k];
      s.mesh.position.z = s.z;
      const u = s.u;
      u.uP.value = lerp(-0.05, 1.1, s.drawn);
      u.uWet.value = s.wet;
      u.uInk.value = there * (1 - 0.3 * anyHot * apart * (1 - s.hot));
      u.uSheet.value = sheetAlpha * off[k] * there;
      u.uRim.value = rimAlpha * off[k] * there;
      u.uHot.value = s.hot * off[k];
      u.uBow.value = off[k] * (0.008 + 0.1 * (1 - there));
      const raised = smoothstep(0.02, 0.3, s.z);
      paperUniforms[`uCast${k}`].value = [s.z, raised * there * s.drawn, raised * there];
    });
    page.uniforms.uDark.value = dark ? 1 : 0;

    // The camera: every corner laid on (or on its way) in view.
    const corners: number[][] = [];
    const add = (z: number) =>
      corners.push([-W / 2, -H / 2, z], [W / 2, -H / 2, z], [W / 2, H / 2, z], [-W / 2, H / 2, z]);
    add(0);
    sheets.forEach((_, k) => k < stage && add((k + 1) * set.gap * off[k]));
    const goal = fit(yaw, pitch, corners);
    if (!placed || reduce) {
      cam = { d: goal.d, cx: goal.cx, cy: goal.cy };
      placed = true;
    } else {
      cam.d = follow(cam.d, goal.d, dt, 0.2);
      cam.cx = follow(cam.cx, goal.cx, dt, 0.2);
      cam.cy = follow(cam.cy, goal.cy, dt, 0.2);
      busy ||= Math.abs(cam.d - goal.d) + Math.abs(cam.cx - goal.cx) + Math.abs(cam.cy - goal.cy) > 1e-4;
    }
    basis = goal;
    const at = [0, 1, 2].map((i) => goal.right[i] * cam.cx + goal.up[i] * cam.cy + goal.back[i] * cam.d);
    camera.position.set(at[0], at[1], at[2]);
    camera.lookAt(at[0] - goal.back[0], at[1] - goal.back[1], at[2] - goal.back[2]);
    camera.updateMatrixWorld();
    return busy;
  };

  // ── What the page says ──
  const shown = { now: -1, hint: false, stage: -1, apart: -1 };
  const corner = new Vector3();
  const caption = (k: number) => data.layers[k - 1]?.caption ?? '';
  const number = (k: number) => String(k).padStart(2, '0');
  // Each tag's size, measured once its font is in (and again on a resize).
  let tagSizes = tags.map(() => [0, 0]);
  const measureTags = () => (tagSizes = tags.map((el) => [el.offsetWidth, el.offsetHeight]));
  const sync = () => {
    // Each tag sits on a top corner of its sheet, like a tab, hung inward
    // over the sheet: the corner on the side the stack steps toward, which
    // nothing in front covers. Placed front to back, a tag that would run
    // into one already placed slides back along its own sheet's top edge to
    // make room; where there is no room for that, as at a steep turn, it goes
    // up a step instead, or down one if it is already at the top. All of them
    // stay inside the view.
    let front = 0;
    sheets.forEach((s, k) => k < stage && s.there > 0.5 && (front = s.z));
    corner.set(0, 0, front).project(camera);
    const ahead = corner.x;
    corner.set(0, 0, 0).project(camera);
    const side = ahead >= corner.x ? 1 : -1;
    const placed: number[][] = []; // left, top, right and bottom of each tag in front
    for (let k = N - 1; k >= 0; k--) {
      const el = tags[k];
      const s = sheets[k];
      const o = s.off * ease(s.there);
      el.style.opacity = o < 0.01 ? '0' : o.toFixed(3);
      if (o < 0.01) continue;
      const [w, h] = tagSizes[k];
      const right = Math.max(4, width - w - 4);
      const low = Math.max(h + 4, height - 4);
      corner.set((side * W) / 2, H / 2, s.z).project(camera);
      const cx = ((corner.x + 1) / 2) * width;
      const x0 = clamp(side > 0 ? cx - w : cx, 4, right); // its left edge
      const y0 = clamp(((1 - corner.y) / 2) * height, h + 4, low); // and its foot
      const free = (x: number, y: number) =>
        y - h >= 4 &&
        y <= low &&
        !placed.some(([l, t, r, b]) => x < r + 6 && x + w + 6 > l && y - h < b + 4 && y > t - 4);
      const nearest = (options: number[], from: number) =>
        options.sort((a, b) => Math.abs(a - from) - Math.abs(b - from))[0];
      let x = x0;
      let y = y0;
      if (!free(x, y)) {
        const slid = nearest(
          placed
            .map(([l, , r]) => (side > 0 ? l - 6 - w : r + 6))
            .filter((sx) => side * (x0 - sx) >= 0 && side * (x0 - sx) <= w * 0.9 && sx >= 4 && sx <= right && free(sx, y0)),
          x0,
        );
        if (slid !== undefined) x = slid;
        else y = nearest(placed.flatMap(([, t, , b]) => [t - 4, b + 4 + h]).filter((sy) => free(x0, sy)), y0) ?? y0;
      }
      if (s.there > 0.5) placed.push([x, y - h, x + w, y]);
      el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translateY(-100%) rotate(var(--tilt))`;
      el.classList.toggle('is-hot', k === hot);
    }

    // A line of narration while it is drawn, or while it is put back
    // together at an earlier stage.
    const told = (playing && telling && stage > 0) || (!playing && apartGoal === 0 && stage > 0 && stage < N) ? stage : 0;
    if (told !== shown.now) {
      shown.now = told;
      if (told) {
        const n = Object.assign(document.createElement('span'), { className: 'mono', textContent: number(told) });
        now.replaceChildren(n, ` ${caption(told)}`);
      }
      now.classList.toggle('is-on', told > 0);
    }

    const hinted = !turned && !playing && apartT === 1 && apartGoal === 1;
    if (hinted !== shown.hint) hint.classList.toggle('is-on', (shown.hint = hinted));

    if (stage !== shown.stage) {
      shown.stage = stage;
      steps.forEach((b, k) => b.setAttribute('aria-pressed', String(k + 1 === stage)));
    }
    if (apartGoal !== shown.apart) {
      shown.apart = apartGoal;
      apartButton.textContent = apartGoal ? 'put it back together' : 'take it apart';
      root.classList.toggle('is-apart', apartGoal === 1);
    }
  };

  // ── The loop: frames only while something moves and it is on screen ──
  let running = false;
  let last = 0;
  const frame = (t: number) => {
    const dt = last ? Math.min(0.05, (t - last) / 1000) : 1 / 60;
    last = t;
    const busy = step(dt);
    sync();
    renderer.render(scene, camera);
    if (busy && visible) requestAnimationFrame(frame);
    else running = false;
  };
  function kick() {
    if (running || !visible) return;
    running = true;
    last = 0;
    requestAnimationFrame(frame);
  }

  const resize = () => {
    const r = view.getBoundingClientRect();
    width = Math.max(1, r.width);
    height = Math.max(1, r.height);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    placed = false;
    steps.forEach(fitRing);
    measureTags();
    kick();
  };

  // ── The opening: rubbed out back to the blank page, drawn again stage by
  //    stage, then taken apart ──
  const play = async () => {
    stop();
    const run = seq;
    const on = (ok: boolean) => ok && run === seq;
    playing = true;
    if (apartGoal || apartT > 0) {
      apartGoal = 0;
      homing = true;
      if (!on(await until(() => apartT === 0))) return;
    }
    if (!on(await wait(0.5))) return;
    stage = 0;
    if (!on(await until(() => sheets.every((s) => s.drawn === 0 && s.there === 0)))) return;
    if (!on(await wait(0.3))) return;
    telling = true;
    for (let k = 1; k <= N; k++) {
      stage = k;
      if (!on(await until(() => sheets[k - 1].drawn >= 1))) return;
      if (!on(await wait(k < N ? 0.3 : 0.6))) return;
    }
    playing = telling = false;
    apartGoal = 1;
    kick();
  };

  const say = (text: string) => {
    live.textContent = text;
  };

  const goTo = (k: number) => {
    stop();
    stage = k;
    say(`Stage ${k} of ${N}: ${caption(k)}.`);
    kick();
  };

  const setApart = (on: boolean) => {
    if (stop() && stage < N) stage = N;
    apartGoal = on ? 1 : 0;
    if (!on) homing = true;
    say(on ? 'Taken apart, a sheet for each stage.' : 'Put back together.');
    kick();
  };

  // ── Hands on ──
  steps.forEach((b, k) => {
    b.addEventListener('click', () => goTo(k + 1));
    const light = (on: boolean) => {
      hot = on ? k : -1;
      kick();
    };
    b.addEventListener('pointerenter', () => light(true));
    b.addEventListener('pointerleave', () => light(false));
    b.addEventListener('focus', () => light(true));
    b.addEventListener('blur', () => light(false));
  });
  apartButton.addEventListener('click', () => setApart(apartGoal === 0));
  againButton.addEventListener('click', () => {
    say('Drawing it again, stage by stage.');
    play();
  });

  // Turned by dragging: with a mouse or pen any way, with a finger only side
  // to side, so that up and down still scrolls the page (touch-action: pan-y).
  let grab: { id: number; x: number; y: number; t: number; moved: boolean; touch: boolean } | null = null;
  view.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    grab = { id: e.pointerId, x: e.clientX, y: e.clientY, t: e.timeStamp, moved: false, touch: e.pointerType === 'touch' };
    spinYaw = spinPitch = 0;
  });
  view.addEventListener('pointermove', (e) => {
    if (!grab || e.pointerId !== grab.id) {
      if (e.pointerType === 'mouse' && !reduce) {
        const r = view.getBoundingClientRect();
        parYawGoal = -(((e.clientX - r.left) / r.width) * 2 - 1) * 4;
        parPitchGoal = (((e.clientY - r.top) / r.height) * 2 - 1) * 3;
      }
      const k = e.pointerType === 'mouse' ? pick(e.clientX, e.clientY) : -1;
      if (k !== hot) hot = k;
      kick();
      return;
    }
    const dx = e.clientX - grab.x;
    const dy = grab.touch ? 0 : e.clientY - grab.y;
    if (!grab.moved) {
      if (Math.hypot(dx, dy) < 5) return;
      grab.moved = true;
      dragging = true;
      turned = true;
      homing = false;
      view.setPointerCapture(e.pointerId);
      view.classList.add('is-turning');
      if (stop()) {
        stage = N;
        apartGoal = 1;
      }
    }
    const K = 0.32; // degrees a pixel
    const dt = Math.max(1, e.timeStamp - grab.t) / 1000;
    yawUser -= dx * K;
    pitchUser += dy * K;
    if (!reduce) {
      spinYaw = lerp(spinYaw, (-dx * K) / dt, 0.5);
      spinPitch = lerp(spinPitch, (dy * K) / dt, 0.5);
    }
    grab.x = e.clientX;
    grab.y = e.clientY;
    grab.t = e.timeStamp;
    kick();
  });
  const release = (e: PointerEvent) => {
    if (!grab || e.pointerId !== grab.id) return;
    const { moved, t } = grab;
    grab = null;
    dragging = false;
    view.classList.remove('is-turning');
    // A flick keeps turning a little; a drag that stopped before letting go
    // does not.
    if (e.timeStamp - t > 80) spinYaw = spinPitch = 0;
    if (!moved && e.type === 'pointerup') {
      // A click: on the drawing put together, take it apart; on a sheet, go
      // to that stage.
      if (apartGoal === 0) setApart(true);
      else {
        const k = pick(e.clientX, e.clientY);
        if (k >= 0) goTo(k + 1);
      }
    }
    kick();
  };
  view.addEventListener('pointerup', release);
  view.addEventListener('pointercancel', release);
  view.addEventListener('pointerleave', (e) => {
    if (e.pointerType !== 'mouse') return;
    parYawGoal = parPitchGoal = 0;
    hot = -1;
    kick();
  });
  const keys: Record<string, [number, number]> = {
    ArrowLeft: [10, 0],
    ArrowRight: [-10, 0],
    ArrowUp: [0, 8],
    ArrowDown: [0, -8],
  };
  view.addEventListener('keydown', (e) => {
    const by = keys[e.key];
    if (!by) return;
    e.preventDefault();
    if (stop() && stage < N) stage = N;
    if (apartGoal === 0) setApart(true);
    yawUser += by[0];
    pitchUser += by[1];
    turned = true;
    kick();
  });

  new MutationObserver(() => {
    dark = document.documentElement.dataset.theme === 'dark';
    kick();
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // If the browser takes the GPU back, the poster stands in until it returns.
  canvas.addEventListener('webglcontextlost', () => root.classList.remove('is-live'));
  canvas.addEventListener('webglcontextrestored', () => {
    maps.forEach((map) => (map.needsUpdate = true));
    root.classList.add('is-live');
    kick();
  });

  hint.textContent = mouse ? 'drag to turn it' : 'swipe across it to turn it';
  poster.after(canvas);
  new ResizeObserver(resize).observe(view);
  resize();
  document.fonts.ready.then(() => {
    steps.forEach(fitRing);
    measureTags();
    kick();
  });

  // The first frame is the poster exactly: the finished drawing, flat, face
  // on. Once it is up, the poster goes.
  step(1 / 60);
  sync();
  renderer.render(scene, camera);
  root.classList.add('is-live');

  // The opening waits until most of the drawing is in view, so that it is
  // seen whole rather than started under the title, half off the screen.
  new IntersectionObserver(
    ([e]) => {
      visible = e.isIntersecting;
      if (visible) kick();
      if (!started && e.intersectionRatio >= 0.7) {
        started = true;
        if (!reduce) play();
      }
    },
    { threshold: [0, 0.7] },
  ).observe(view);
}
