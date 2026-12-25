// Ultra-compact AR.js v3.4.8 panel inside the slim VISION / AR dock:
// - Status for Marker Tracking (Hiro/Kanji), NFT Image Tracking, and Location-Based AR
// - One-click Location AR compass HUD toggle + Waypoint anchor drop
// - Printable Hiro marker preview & local pattern download links
import { useCallback, useEffect, useState } from "react";
import { ARjsStatusResponse, fetchARjsStatus } from "../../api/client";
import { ARJS_LOCAL_ASSETS } from "../../vision/arjsEngine";

interface ARjsLabProps {
  locationArEnabled: boolean;
  onToggleLocationAr: () => void;
  onDropAnchor: () => void;
  locationStatus: string | null;
}

export function ARjsLab({
  locationArEnabled,
  onToggleLocationAr,
  onDropAnchor,
  locationStatus,
}: ARjsLabProps) {
  const [status, setStatus] = useState<ARjsStatusResponse | null>(null);
  const [showMarker, setShowMarker] = useState(false);

  const loadStatus = useCallback(async () => {
    try {
      setStatus(await fetchARjsStatus());
    } catch {
      setStatus(null);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  return (
    <section className="yolo-lab" aria-label="AR.js WebAR Lab">
      <div className="yolo-lab-head">
        <div>
          <strong>AR.JS</strong>
          <span className="yolo-lab-meta">
            {status ? `v${status.version} · marker / NFT / location` : "local"}
            {locationStatus ? ` · ${locationStatus}` : ""}
          </span>
        </div>
        <div style={{ display: "inline-flex", gap: 5 }}>
          <button
            type="button"
            className={`mira-drawer-btn ${showMarker ? "active" : ""}`}
            onClick={() => setShowMarker((p) => !p)}
          >
            {showMarker ? "Hide Hiro" : "Hiro Marker"}
          </button>
        </div>
      </div>

      <div className="yolo-lab-actions" style={{ marginBottom: showMarker ? 6 : 0 }}>
        <button
          type="button"
          className={`mira-drawer-btn ${locationArEnabled ? "active" : ""}`}
          aria-pressed={locationArEnabled}
          onClick={onToggleLocationAr}
        >
          {locationArEnabled ? "● Location AR ON" : "Location AR"}
        </button>
        <button
          type="button"
          className="mira-drawer-btn yolo-run-btn"
          disabled={!locationArEnabled}
          onClick={onDropAnchor}
        >
          Drop Waypoint
        </button>
        <a
          className="mira-drawer-btn"
          href={ARJS_LOCAL_ASSETS.hiroPattern}
          download="patt.hiro"
          style={{ textDecoration: "none" }}
        >
          patt.hiro
        </a>
        <a
          className="mira-drawer-btn"
          href={ARJS_LOCAL_ASSETS.kanjiPattern}
          download="patt.kanji"
          style={{ textDecoration: "none" }}
        >
          patt.kanji
        </a>
        <a
          className="mira-drawer-btn"
          href={ARJS_LOCAL_ASSETS.cameraPara}
          download="camera_para.dat"
          style={{ textDecoration: "none" }}
        >
          camera_para
        </a>
      </div>

      {showMarker && (
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 4 }}>
          <img
            src={ARJS_LOCAL_ASSETS.hiroImage}
            alt="AR.js Hiro Marker"
            style={{ width: 68, height: 68, borderRadius: 6, background: "#fff", padding: 3 }}
          />
          <small style={{ color: "#cbd5e1", fontSize: 11, lineHeight: 1.4 }}>
            Official AR.js Hiro marker &amp; Kanji/NFT descriptors are served locally from{" "}
            <code>/models/arjs/</code>. Use Location AR above for live GPS compass waypoints.
          </small>
        </div>
      )}
    </section>
  );
}
