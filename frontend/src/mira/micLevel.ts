// Real microphone loudness reader (0..1) for the MIRA-inspired JARVIS HUD.
// Starts only after a user gesture, stops cleanly when released, and never records or uploads audio.

let stream: MediaStream | null = null;
let ctx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;
let buf: Float32Array<ArrayBuffer> | null = null;
let smooth = 0;
let starting: Promise<void> | null = null;
let generation = 0;

export function isMicActive(): boolean {
  return Boolean(analyser && stream);
}

export async function startMic(): Promise<void> {
  if (analyser || starting) return starting ?? undefined;
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) return undefined;
  const myGen = ++generation;
  starting = (async () => {
    let mediaStream: MediaStream | null = null;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (myGen !== generation) {
        mediaStream.getTracks().forEach((t) => t.stop());
        return;
      }
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        mediaStream.getTracks().forEach((t) => t.stop());
        return;
      }
      const audioCtx = new AudioCtx();
      if (myGen !== generation) {
        mediaStream.getTracks().forEach((t) => t.stop());
        audioCtx.close().catch(() => {});
        return;
      }
      const src = audioCtx.createMediaStreamSource(mediaStream);
      const node = audioCtx.createAnalyser();
      node.fftSize = 1024;
      src.connect(node);
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      stream = mediaStream;
      ctx = audioCtx;
      analyser = node;
      buf = new Float32Array(new ArrayBuffer(node.fftSize * 4));
    } catch {
      mediaStream?.getTracks().forEach((t) => t.stop());
      if (myGen === generation) stopMic();
    } finally {
      if (myGen === generation) starting = null;
    }
  })();
  return starting;
}

export function stopMic(): void {
  generation += 1;
  stream?.getTracks().forEach((t) => t.stop());
  ctx?.close().catch(() => {});
  stream = null;
  ctx = null;
  analyser = null;
  buf = null;
  smooth = 0;
  starting = null;
}

// Returns null if no live mic is active; otherwise a smoothed 0..1 loudness.
export function micLevel(): number | null {
  if (!analyser || !buf) return null;
  analyser.getFloatTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    sum += buf[i] * buf[i];
  }
  const rms = Math.sqrt(sum / buf.length);
  const target = Math.min(1, Math.max(0, (rms - 0.008) * 9));
  smooth += (target - smooth) * (target > smooth ? 0.5 : 0.15);
  return smooth;
}
