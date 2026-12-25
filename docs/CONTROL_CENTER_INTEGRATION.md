# AI Vision Control Center Integration Guide

Smart Vision Agent integrates the standout interactive features from [`malakmohamed172/ai-vision-control-center`](https://github.com/malakmohamed172/ai-vision-control-center) directly into the voice-first MIRA-HUD (**no Streamlit UI, zero extra downloads, zero server-side frame storage**).

## Capabilities Integrated

| Feature | Voice Command | Hand Gesture / Button | Privacy |
| --- | --- | --- | --- |
| **Finger Air Drawing** | *"start air drawing"*, *"stop air drawing"* | Index finger up = draw · Open palm = pause · Thumbs up = cycle color · `VISION / AR → Air Draw` | In-memory canvas only |
| **Brush Controls** | *"clear drawing"*, *"undo stroke"*, *"change brush color"* | 5 neon colors (Cyan, Pink, Violet, Gold, Lime) | In-memory only |
| **Screenshot Capture** | *"take a screenshot"*, *"capture photo"* | `VISION / AR → Shot` (shutter flash + instant PNG download) | Browser download only |
| **Video Recording** | *"start recording"*, *"stop recording"* | `VISION / AR → Rec` (WebM `MediaRecorder` + download on stop) | Browser download only |
| **Status API** | — | `GET /vision/control-center/status` | Metadata only |

The upstream reference clone sits in `vendor/ai-vision-control-center/` (gitignored).
