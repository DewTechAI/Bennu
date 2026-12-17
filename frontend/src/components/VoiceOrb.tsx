import { useEffect, useRef, type CSSProperties } from 'react';

export type VoiceOrbPhase = 'idle' | 'listening' | 'thinking' | 'speaking';
export type OrbThemeKey = 'aurora' | 'obsidian' | 'solar' | 'emerald' | 'rose';

export type OrbTheme = {
  name: string;
  c1: string;
  c2: string;
  c3: string;
  c4: string;
  glow: string;
  rim: string;
  particleRgb: [number, number, number];
};

export const ORB_THEME_ORDER: OrbThemeKey[] = ['aurora', 'obsidian', 'solar', 'emerald', 'rose'];

export const ORB_THEMES: Record<OrbThemeKey, OrbTheme> = {
  aurora: {
    name: 'Aurora Mist',
    c1: '#00e5ff',
    c2: '#4f46e5',
    c3: '#9333ea',
    c4: '#0d9488',
    glow: 'rgba(0, 229, 255, 0.36)',
    rim: 'rgba(165, 243, 252, 0.48)',
    particleRgb: [125, 211, 252],
  },
  obsidian: {
    name: 'Obsidian Frost',
    c1: '#cbd5e1',
    c2: '#64748b',
    c3: '#38bdf8',
    c4: '#1e293b',
    glow: 'rgba(148, 163, 184, 0.28)',
    rim: 'rgba(226, 232, 240, 0.42)',
    particleRgb: [226, 232, 240],
  },
  solar: {
    name: 'Solar Flare',
    c1: '#fbbf24',
    c2: '#f97316',
    c3: '#ec4899',
    c4: '#be123c',
    glow: 'rgba(249, 115, 22, 0.38)',
    rim: 'rgba(253, 186, 116, 0.5)',
    particleRgb: [253, 224, 71],
  },
  emerald: {
    name: 'Emerald Pulse',
    c1: '#6ee7b7',
    c2: '#10b981',
    c3: '#06b6d4',
    c4: '#0f766e',
    glow: 'rgba(16, 185, 129, 0.36)',
    rim: 'rgba(167, 243, 208, 0.46)',
    particleRgb: [110, 231, 183],
  },
  rose: {
    name: 'Rose Nebula',
    c1: '#fda4af',
    c2: '#e879f9',
    c3: '#a855f7',
    c4: '#6d28d9',
    glow: 'rgba(232, 121, 249, 0.36)',
    rim: 'rgba(245, 208, 254, 0.48)',
    particleRgb: [244, 114, 182],
  },
};

type OrbState = {
  speed: number;
  orbitRadius: number;
  breathAmp: number;
  breathFreq: number;
  rippleStrength: number;
  swirlSpeed: number;
  coreScale: number;
  hueShiftAmp: number;
};

const STATES: Record<VoiceOrbPhase, OrbState> = {
  idle: {
    speed: 0.55,
    orbitRadius: 22,
    breathAmp: 0.025,
    breathFreq: 0.9,
    rippleStrength: 0,
    swirlSpeed: 0.25,
    coreScale: 0.95,
    hueShiftAmp: 0,
  },
  listening: {
    speed: 0.95,
    orbitRadius: 28,
    breathAmp: 0.055,
    breathFreq: 1.9,
    rippleStrength: 0.72,
    swirlSpeed: 0.45,
    coreScale: 1.06,
    hueShiftAmp: 6,
  },
  thinking: {
    speed: 1.85,
    orbitRadius: 20,
    breathAmp: 0.032,
    breathFreq: 2.6,
    rippleStrength: 0.25,
    swirlSpeed: 1.9,
    coreScale: 0.88,
    hueShiftAmp: 22,
  },
  speaking: {
    speed: 1.45,
    orbitRadius: 31,
    breathAmp: 0.07,
    breathFreq: 3.1,
    rippleStrength: 0.95,
    swirlSpeed: 0.9,
    coreScale: 1.12,
    hueShiftAmp: 10,
  },
};

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (v: number, min: number, max: number) =>
  Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : min;

type Props = {
  phase: VoiceOrbPhase;
  levelRef: { current: number };
  onActivate: () => void;
  label: string;
  theme?: OrbThemeKey;
  blur?: number;
  speed?: number;
  glow?: number;
};

/**
 * Solid-blur liquid-glass voice orb. The DOM layers (ambient aura, blurred
 * colour masses, frosted lens, specular arc, acoustic ripples) give the soft
 * glass look, while a high-DPI canvas adds drifting luminous micro-particles.
 * Animation params ease between the active voice phase and the live level.
 */
export function VoiceOrb({
  phase,
  levelRef,
  onActivate,
  label,
  theme = 'aurora',
  blur = 44,
  speed = 1,
  glow = 1,
}: Props) {
  const phaseRef = useRef(phase);
  phaseRef.current = phase;

  const activeTheme = ORB_THEMES[theme] ?? ORB_THEMES.aurora;
  const cfgRef = useRef({
    theme: activeTheme,
    blur: clamp(blur, 18, 90),
    speed: clamp(speed, 0.2, 2.6),
    glow: clamp(glow, 0.3, 1.6),
  });
  cfgRef.current = {
    theme: activeTheme,
    blur: clamp(blur, 18, 90),
    speed: clamp(speed, 0.2, 2.6),
    glow: clamp(glow, 0.3, 1.6),
  };

  const sphereRef = useRef<HTMLButtonElement>(null);
  const glassRef = useRef<HTMLDivElement>(null);
  const blurRef = useRef<HTMLDivElement>(null);
  const m1Ref = useRef<HTMLDivElement>(null);
  const m2Ref = useRef<HTMLDivElement>(null);
  const m3Ref = useRef<HTMLDivElement>(null);
  const m4Ref = useRef<HTMLDivElement>(null);
  const coreRef = useRef<HTMLDivElement>(null);
  const aura1Ref = useRef<HTMLDivElement>(null);
  const aura2Ref = useRef<HTMLDivElement>(null);
  const aura3Ref = useRef<HTMLDivElement>(null);
  const ripple1Ref = useRef<HTMLDivElement>(null);
  const ripple2Ref = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const sphere = sphereRef.current;
    const glass = glassRef.current;
    const blurLayer = blurRef.current;
    const m1 = m1Ref.current;
    const m2 = m2Ref.current;
    const m3 = m3Ref.current;
    const m4 = m4Ref.current;
    const core = coreRef.current;
    const aura1 = aura1Ref.current;
    const aura2 = aura2Ref.current;
    const aura3 = aura3Ref.current;
    const ripple1 = ripple1Ref.current;
    const ripple2 = ripple2Ref.current;
    const canvas = canvasRef.current;
    if (!sphere || !glass || !blurLayer || !m1 || !m2 || !m3 || !m4 || !core || !aura1 || !aura2 || !aura3 || !ripple1 || !ripple2 || !canvas) {
      return;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const live: OrbState = { ...STATES.idle };
    const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
    const particles = Array.from({ length: 24 }, () => ({
      angle: Math.random() * Math.PI * 2,
      radius: 0.25 + Math.random() * 0.62,
      speed: (0.12 + Math.random() * 0.28) * (Math.random() > 0.5 ? 1 : -1),
      size: 0.9 + Math.random() * 1.9,
      alpha: 0.14 + Math.random() * 0.35,
      phase: Math.random() * Math.PI * 2,
    }));

    const onMove = (e: MouseEvent) => {
      pointer.tx = (e.clientX / window.innerWidth - 0.5) * 2;
      pointer.ty = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    const onLeave = () => {
      pointer.tx = 0;
      pointer.ty = 0;
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseleave', onLeave);

    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    };
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resizeCanvas) : null;
    observer?.observe(canvas);
    window.addEventListener('resize', resizeCanvas);
    resizeCanvas();

    let raf = 0;
    let lastTime = performance.now();
    let simTime = 0;
    let rippleTime = 0;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const rawDt = Math.min(0.05, (now - lastTime) / 1000);
      const dt = reducedMotion ? 0 : Math.max(0, rawDt);
      lastTime = now;

      const currentPhase = phaseRef.current;
      const target = STATES[currentPhase];
      if (reducedMotion) {
        Object.assign(live, target);
      } else {
        const k = Math.min(1, dt * 4);
        live.speed = lerp(live.speed, target.speed, k);
        live.orbitRadius = lerp(live.orbitRadius, target.orbitRadius, k);
        live.breathAmp = lerp(live.breathAmp, target.breathAmp, k);
        live.breathFreq = lerp(live.breathFreq, target.breathFreq, k);
        live.rippleStrength = lerp(live.rippleStrength, target.rippleStrength, k);
        live.swirlSpeed = lerp(live.swirlSpeed, target.swirlSpeed, k);
        live.coreScale = lerp(live.coreScale, target.coreScale, k);
        live.hueShiftAmp = lerp(live.hueShiftAmp, target.hueShiftAmp, k);

        pointer.x = lerp(pointer.x, pointer.tx, Math.min(1, dt * 4.5));
        pointer.y = lerp(pointer.y, pointer.ty, Math.min(1, dt * 4.5));
      }

      const cfg = cfgRef.current;
      const rawMic = Math.max(0, Math.min(1, Number.isFinite(levelRef.current) ? levelRef.current : 0));
      const mic = reducedMotion ? 0 : rawMic;

      simTime += dt * live.speed * cfg.speed;
      rippleTime += dt * (currentPhase === 'speaking' ? 1.15 : 0.72);

      const voiceCadence =
        currentPhase === 'speaking'
          ? (Math.sin(simTime * 5.2) * 0.45 + Math.sin(simTime * 8.7) * 0.35 + Math.cos(simTime * 12.1) * 0.2) * 0.045
          : 0;

      const breath = Math.sin(simTime * live.breathFreq) * live.breathAmp;
      const orbScale = 1 + breath + voiceCadence + mic * 0.16;
      const px = reducedMotion ? 0 : pointer.x * 10;
      const py = reducedMotion ? 0 : pointer.y * 8;
      sphere.style.transform = `translate3d(${px.toFixed(2)}px, ${(-12 + py).toFixed(2)}px, 0) scale(${orbScale.toFixed(4)})`;

      const r = live.orbitRadius + mic * 12;
      const swirl = simTime * live.swirlSpeed;

      const m1x = 16 + Math.cos(simTime * 0.9 + swirl) * r;
      const m1y = 14 + Math.sin(simTime * 1.1 + swirl) * r;
      const m2x = 20 + Math.cos(simTime * 0.8 + Math.PI * 0.55 - swirl * 0.8) * r;
      const m2y = 22 + Math.sin(simTime * 0.95 + Math.PI * 0.55 - swirl * 0.8) * r;
      const m3x = 22 + Math.cos(simTime * 1.15 + Math.PI * 1.15 + swirl * 0.6) * (r * 0.92);
      const m3y = 18 + Math.sin(simTime * 0.85 + Math.PI * 1.15 + swirl * 0.6) * (r * 0.92);
      const m4x = 26 + Math.cos(simTime * 0.72 + Math.PI * 1.65 - swirl) * (r * 0.85);
      const m4y = 26 + Math.sin(simTime * 1.05 + Math.PI * 1.65 - swirl) * (r * 0.85);

      m1.style.transform = `translate3d(${m1x.toFixed(1)}%, ${m1y.toFixed(1)}%, 0) scale(${(1 + Math.sin(simTime * 1.3) * 0.14).toFixed(3)})`;
      m2.style.transform = `translate3d(${m2x.toFixed(1)}%, ${m2y.toFixed(1)}%, 0) scale(${(1 + Math.cos(simTime * 1.1) * 0.16).toFixed(3)})`;
      m3.style.transform = `translate3d(${m3x.toFixed(1)}%, ${m3y.toFixed(1)}%, 0) scale(${(1 + Math.sin(simTime * 1.5 + 1) * 0.15).toFixed(3)})`;
      m4.style.transform = `translate3d(${m4x.toFixed(1)}%, ${m4y.toFixed(1)}%, 0) scale(${(1 + Math.cos(simTime * 1.4 + 2) * 0.14).toFixed(3)})`;

      const coreX = 48 + Math.sin(simTime * 0.7) * 14;
      const coreY = 44 + Math.cos(simTime * 0.9) * 14;
      const coreS = live.coreScale + mic * 0.45 + (currentPhase === 'speaking' ? voiceCadence * 4 : 0);
      core.style.transform = `translate3d(${coreX.toFixed(1)}%, ${coreY.toFixed(1)}%, 0) scale(${coreS.toFixed(3)})`;

      const hueRot = Math.sin(simTime * 0.9) * live.hueShiftAmp;
      const dynamicBlur = cfg.blur * (1 - mic * 0.14);
      blurLayer.style.filter = `blur(${dynamicBlur.toFixed(1)}px) saturate(148%) hue-rotate(${hueRot.toFixed(1)}deg)`;

      aura1.style.transform = `translate3d(${(Math.sin(simTime * 0.5) * 10).toFixed(1)}%, ${(Math.cos(simTime * 0.45) * 8).toFixed(1)}%, 0)`;
      aura2.style.transform = `translate3d(${(Math.cos(simTime * 0.42) * -10).toFixed(1)}%, ${(Math.sin(simTime * 0.52) * -8).toFixed(1)}%, 0)`;
      aura3.style.transform = `translate3d(${(Math.sin(simTime * 0.6 + 1) * 8).toFixed(1)}%, ${(Math.cos(simTime * 0.55 + 2) * 10).toFixed(1)}%, 0)`;

      const ripStrength = Math.min(1, live.rippleStrength + mic * 1.2);
      const p1 = rippleTime % 1;
      const p2 = (rippleTime + 0.5) % 1;
      ripple1.style.transform = `scale(${(0.95 + p1 * 0.48).toFixed(3)})`;
      ripple1.style.opacity = ((1 - p1) * ripStrength * 0.42).toFixed(3);
      ripple2.style.transform = `scale(${(0.95 + p2 * 0.48).toFixed(3)})`;
      ripple2.style.opacity = ((1 - p2) * ripStrength * 0.34).toFixed(3);

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.max(1, Math.round(w * dpr));
        canvas.height = Math.max(1, Math.round(h * dpr));
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.5;
      const radius = Math.min(w, h) * 0.48;
      const rgb = cfg.theme.particleRgb;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.angle += p.speed * dt * (live.speed * 0.9 + mic * 1.5);
        const pr = radius * (p.radius + Math.sin(simTime * 1.2 + p.phase) * 0.04);
        const x = cx + Math.cos(p.angle) * pr;
        const y = cy + Math.sin(p.angle) * pr * 0.88;
        const alpha = p.alpha * (0.65 + 0.35 * Math.sin(simTime * 2 + p.phase)) * cfg.glow;
        ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${Math.min(0.8, alpha).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, p.size, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      observer?.disconnect();
      window.removeEventListener('resize', resizeCanvas);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseleave', onLeave);
    };
  }, [levelRef]);

  const vars = {
    '--vo-c1': activeTheme.c1,
    '--vo-c2': activeTheme.c2,
    '--vo-c3': activeTheme.c3,
    '--vo-c4': activeTheme.c4,
    '--vo-glow': String(clamp(glow, 0.3, 1.6)),
    '--vo-glow-color': activeTheme.glow,
    '--vo-rim': activeTheme.rim,
  } as CSSProperties;

  return (
    <div className="vo-root" style={vars}>
      <div className="vo-aura" aria-hidden="true">
        <div className="vo-aura-blob b1" ref={aura1Ref} />
        <div className="vo-aura-blob b2" ref={aura2Ref} />
        <div className="vo-aura-blob b3" ref={aura3Ref} />
      </div>
      <button type="button" ref={sphereRef} className="vb-sphere vo-wrapper" onClick={onActivate} aria-label={label} title={label}>
        <div className="vo-ripple" ref={ripple1Ref} aria-hidden="true" />
        <div className="vo-ripple" ref={ripple2Ref} aria-hidden="true" />
        <div className="vo-glass" ref={glassRef} aria-hidden="true">
          <div className="vo-blur" ref={blurRef}>
            <div className="vo-mass m1" ref={m1Ref} />
            <div className="vo-mass m2" ref={m2Ref} />
            <div className="vo-mass m3" ref={m3Ref} />
            <div className="vo-mass m4" ref={m4Ref} />
            <div className="vo-mass core" ref={coreRef} />
          </div>
          <canvas ref={canvasRef} className="vo-canvas" />
          <div className="vo-lens" />
          <div className="vo-arc" />
        </div>
      </button>
    </div>
  );
}

export const VOICE_ORB_CSS = `
.vo-root{--vo-glow:1;position:relative;display:grid;place-items:center;width:100%;height:100%}
.vo-aura{position:absolute;left:50%;top:50%;width:215%;height:215%;max-width:680px;max-height:680px;transform:translate(-50%,-50%) translateY(-12px);border-radius:50%;pointer-events:none;z-index:0;filter:blur(56px);opacity:calc(.40 * var(--vo-glow,1));will-change:transform,opacity;transition:opacity .6s ease}
.vo-aura-blob{position:absolute;border-radius:50%;will-change:transform}
.vo-aura-blob.b1{width:62%;height:62%;top:10%;left:12%;background:var(--vo-c1,#00e5ff)}
.vo-aura-blob.b2{width:58%;height:58%;bottom:10%;right:10%;background:var(--vo-c2,#4f46e5)}
.vo-aura-blob.b3{width:54%;height:54%;top:24%;right:16%;background:var(--vo-c3,#9333ea)}
.vb-sphere{position:relative;z-index:1;display:grid;place-items:center;width:100%;height:100%;padding:0;border:0;border-radius:50%;background:transparent;cursor:pointer;outline:none;overflow:visible;will-change:transform}
.vb-sphere:focus-visible{outline:2px solid #7dd3fc;outline-offset:6px}
.vo-ripple{position:absolute;inset:-14%;border-radius:50%;border:1px solid var(--vo-rim,rgba(165,243,252,.48));opacity:0;pointer-events:none;will-change:transform,opacity}
.vo-glass{position:relative;width:100%;height:100%;border-radius:50%;overflow:hidden;background:rgba(5,7,14,.72);border:1px solid rgba(255,255,255,.22);transform:translateZ(0);will-change:transform,box-shadow;
  box-shadow:0 26px 60px rgba(0,0,0,.32),0 0 calc(64px * var(--vo-glow,1)) var(--vo-glow-color,rgba(0,229,255,.32)),inset 0 1.5px 2px rgba(255,255,255,.42),inset 0 -18px 38px rgba(0,0,0,.55)}
.vo-blur{position:absolute;inset:-22%;border-radius:50%;filter:blur(44px) saturate(148%);will-change:transform,filter;transform:translateZ(0)}
.vo-mass{position:absolute;border-radius:50%;mix-blend-mode:plus-lighter;opacity:.92;will-change:transform}
.vo-mass.m1{width:68%;height:68%;background:var(--vo-c1,#00e5ff);top:0;left:0}
.vo-mass.m2{width:66%;height:66%;background:var(--vo-c2,#4f46e5);top:0;left:0}
.vo-mass.m3{width:62%;height:62%;background:var(--vo-c3,#9333ea);top:0;left:0}
.vo-mass.m4{width:58%;height:58%;background:var(--vo-c4,#0d9488);top:0;left:0}
.vo-mass.core{width:42%;height:42%;top:0;left:0;background:radial-gradient(circle,rgba(255,255,255,.9) 0%,rgba(255,255,255,0) 70%);opacity:.45;mix-blend-mode:screen}
.vo-canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2;border-radius:50%}
.vo-lens{position:absolute;inset:0;border-radius:50%;pointer-events:none;z-index:3;backdrop-filter:blur(18px) saturate(135%);-webkit-backdrop-filter:blur(18px) saturate(135%);
  background:radial-gradient(circle at 30% 24%,rgba(255,255,255,.30) 0%,rgba(255,255,255,.05) 26%,transparent 52%),radial-gradient(circle at 72% 82%,rgba(255,255,255,.16) 0%,transparent 45%),radial-gradient(circle at 50% 50%,transparent 64%,rgba(255,255,255,.09) 92%,rgba(255,255,255,.26) 100%);
  box-shadow:inset 0 0 28px rgba(255,255,255,.09),inset 0 2px 6px rgba(255,255,255,.4),inset 0 -3px 12px rgba(0,0,0,.4)}
.vo-arc{position:absolute;top:5%;left:16%;width:68%;height:36%;border-radius:50%;background:linear-gradient(180deg,rgba(255,255,255,.40) 0%,rgba(255,255,255,0) 100%);filter:blur(6px);transform:rotate(-12deg);pointer-events:none;z-index:4;opacity:.8}
@media (max-width:640px){
  .vo-aura{width:175%;height:175%;max-width:360px;max-height:360px;filter:blur(48px)}
}
@media (prefers-reduced-motion:reduce){
  .vo-aura{transition:none}
}
`;
