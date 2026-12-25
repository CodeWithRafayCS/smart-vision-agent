// Native TypeScript AR.js integration utilities:
// - Official local marker/NFT/calibration URLs served from /models/arjs/
// - Location-Based AR Haversine distance, compass bearing & lightweight HUD overlay
// Keeps Three.js 0.186.1 + React 19 completely clean (no conflicting A-Frame / Three.js 0.164 globals).

export const ARJS_LOCAL_ASSETS = {
  cameraPara: "/models/arjs/camera_para.dat",
  hiroPattern: "/models/arjs/markers/patt.hiro",
  hiroImage: "/models/arjs/markers/hiro.png",
  kanjiPattern: "/models/arjs/markers/patt.kanji",
  nftPinballBase: "/models/arjs/nft/pinball",
} as const;

export interface GeoCoords {
  latitude: number;
  longitude: number;
}

export interface ARWaypoint {
  id: string;
  label: string;
  coords: GeoCoords;
}

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

export function haversineDistanceMeters(a: GeoCoords, b: GeoCoords): number {
  const r = 6371000;
  const phi1 = a.latitude * DEG_TO_RAD;
  const phi2 = b.latitude * DEG_TO_RAD;
  const dphi = (b.latitude - a.latitude) * DEG_TO_RAD;
  const dlam = (b.longitude - a.longitude) * DEG_TO_RAD;
  const s =
    Math.sin(dphi / 2) ** 2 +
    Math.cos(phi1) * Math.cos(phi2) * Math.sin(dlam / 2) ** 2;
  return 2 * r * Math.atan2(Math.sqrt(s), Math.sqrt(Math.max(0, 1 - s)));
}

export function calculateBearingDegrees(from: GeoCoords, to: GeoCoords): number {
  const phi1 = from.latitude * DEG_TO_RAD;
  const phi2 = to.latitude * DEG_TO_RAD;
  const dlam = (to.longitude - from.longitude) * DEG_TO_RAD;
  const y = Math.sin(dlam) * Math.cos(phi2);
  const x =
    Math.cos(phi1) * Math.sin(phi2) -
    Math.sin(phi1) * Math.cos(phi2) * Math.cos(dlam);
  return (Math.atan2(y, x) * RAD_TO_DEG + 360) % 360;
}

export function formatDistance(meters: number): string {
  if (meters >= 1000) return `${(meters / 1000).toFixed(2)} km`;
  return `${Math.round(meters)} m`;
}

export function headingToCardinal(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round(((deg % 360) + 360) % 360 / 45) % 8;
  return dirs[idx];
}

export function drawLocationARCompass(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  headingDeg: number,
  coords: GeoCoords | null,
  anchor: ARWaypoint | null
): void {
  ctx.clearRect(0, 0, width, height);
  ctx.save();

  // Top center compass ribbon (un-flipped on mirrored view handled by caller if desired)
  const barW = Math.min(420, width * 0.65);
  const barX = (width - barW) / 2;
  const barY = 34;

  ctx.fillStyle = "rgba(8, 4, 18, 0.72)";
  ctx.strokeStyle = "rgba(167, 139, 250, 0.65)";
  ctx.lineWidth = 1.5;
  ctx.fillRect(barX, barY, barW, 34);
  ctx.strokeRect(barX, barY, barW, 34);

  ctx.font = "600 13px 'Share Tech Mono', ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.fillStyle = "#e9d5ff";
  const label = `HDG ${Math.round(headingDeg)}° ${headingToCardinal(headingDeg)}${
    coords ? ` · ${coords.latitude.toFixed(4)}, ${coords.longitude.toFixed(4)}` : " · GPS ACQUIRING"
  }`;
  ctx.fillText(label, width / 2, barY + 21);

  // If user dropped an AR waypoint anchor, project its relative bearing marker
  if (coords && anchor) {
    const dist = haversineDistanceMeters(coords, anchor.coords);
    const bearing = calculateBearingDegrees(coords, anchor.coords);
    let rel = ((bearing - headingDeg + 540) % 360) - 180; // -180..+180
    rel = Math.max(-60, Math.min(60, rel));
    const x = width / 2 + (rel / 60) * (barW * 0.45);
    const y = height * 0.42;

    ctx.strokeStyle = "#f5a623";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 16, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = "#fde68a";
    ctx.fillText(`${anchor.label} · ${formatDistance(dist)}`, x, y - 24);
  }

  ctx.restore();
}
