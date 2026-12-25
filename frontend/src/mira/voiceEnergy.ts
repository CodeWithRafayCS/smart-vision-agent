// Real-time voice energy (0..1) for input (microphone) and output (assistant speech).
export type VoiceEnergyKind = "input" | "output";

const levels: Record<VoiceEnergyKind, number> = {
  input: 0,
  output: 0,
};

const clamp = (value: number): number => Math.max(0, Math.min(1, Number(value) || 0));

export function setVoiceEnergy(kind: VoiceEnergyKind, value: number): void {
  levels[kind] = clamp(value);
}

export function getVoiceEnergy(kind: VoiceEnergyKind): number {
  return levels[kind] || 0;
}

export function clearVoiceEnergy(kind: VoiceEnergyKind): void {
  levels[kind] = 0;
}
