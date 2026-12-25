// Reads where the central SVG orb ring sits on screen and its radius.
export const ORB_SVG = { W: 900, H: 520, R: 155 };

export interface OrbScreenRect {
  cx: number;
  cy: number;
  r: number;
  source: "ring" | "wrapper";
}

export function readOrbScreen(): OrbScreenRect | null {
  if (typeof document === "undefined") return null;
  const svg = document.querySelector("[data-orb-ring]");
  if (svg) {
    const b = svg.getBoundingClientRect();
    if (b.width > 0) {
      return {
        cx: b.left + b.width / 2,
        cy: b.top + b.height / 2,
        r: b.width / 2,
        source: "ring",
      };
    }
  }
  const el = document.querySelector("[data-mira-orb]");
  if (el) {
    const b = el.getBoundingClientRect();
    if (b.width > 0) {
      return {
        cx: b.left + b.width / 2,
        cy: b.top + b.height / 2,
        r: ORB_SVG.R,
        source: "wrapper",
      };
    }
  }
  return null;
}
