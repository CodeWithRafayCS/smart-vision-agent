// Choreographer: holds the per-frame envelope values every visual HUD layer reads.
export interface MiraStageState {
  mira: number;
  orb: number;
  matter: number;
  routes: number;
  live: boolean;
  voice: number;
  talk: number;
  listen: number;
  pace: number;
}

const stage: MiraStageState = {
  mira: 1,
  orb: 1,
  matter: 1,
  routes: 0,
  live: false,
  voice: 0,
  talk: 0,
  listen: 0,
  pace: 1,
};

export const getMiraStage = (): MiraStageState => stage;

export function enterMira(): void {
  stage.mira = 1;
  stage.orb = 1;
  stage.matter = 1;
  stage.routes = 0;
  if (typeof document !== "undefined") {
    document.documentElement.setAttribute("data-mira", "1");
    document.documentElement.setAttribute("data-mira-listen-waves", "1");
  }
}

export function tickMiraVoice(
  dt: number,
  opts: { energy?: number; speaking?: boolean; listening?: boolean; inputEnergy?: number } = {}
): MiraStageState {
  const { energy = 0, speaking = false, listening = false, inputEnergy = 0 } = opts;
  const d = Math.min(Math.max(dt || 0, 0), 0.1);
  const raw = speaking
    ? Math.min(1, Math.max(0, energy))
    : listening
    ? Math.min(1, Math.max(0, inputEnergy))
    : 0;
  stage.voice += (raw - stage.voice) * Math.min(1, d * (raw > stage.voice ? 28 : 7));
  const tk = speaking ? 1 : 0;
  stage.talk += (tk - stage.talk) * Math.min(1, d * (tk > stage.talk ? 10 : 2.2));
  const ls = listening && !speaking ? 1 : 0;
  stage.listen += (ls - stage.listen) * Math.min(1, d * 4);
  if (stage.voice < 0.01) stage.voice = 0;
  if (stage.talk < 0.01) stage.talk = 0;
  if (stage.listen < 0.01) stage.listen = 0;
  return stage;
}
