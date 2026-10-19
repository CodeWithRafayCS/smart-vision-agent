# AR Filter Asset Licences & Anchor Metadata

All filter overlay assets in `assets/filters/` are transparent PNGs with full RGBA alpha channels.

### 1. `glasses.png` (Sunglasses / Tinted Frames)
- **Description**: Dark-tinted sunglasses with anti-reflective sheen and modern silver frames.
- **Source**: Procedurally rendered vector asset for the Smart Vision Agent project.
- **Licence**: CC0 1.0 Universal (Public Domain Dedication).
- **Native Dimensions**: 500 x 180 px.
- **Anchor Definition**:
  - Center: Midpoint between Left Eye (MediaPipe landmark 33/159) and Right Eye (MediaPipe landmark 263/386).
  - Scale: Inter-ocular distance multiplied by `2.2` (outer temple to outer temple).
  - Rotation: Angle of the eye-to-eye baseline vector ($\arctan2(\Delta y, \Delta x)$).

### 2. `hat.png` (Fedora / Top Hat)
- **Description**: Dark felt fedora with a red-and-gold satin band.
- **Source**: Procedurally rendered vector asset for the Smart Vision Agent project.
- **Licence**: CC0 1.0 Universal (Public Domain Dedication).
- **Native Dimensions**: 500 x 260 px.
- **Anchor Definition**:
  - Center: Forehead/hairline anchor (MediaPipe landmark 10) offset vertically upward by `0.65` of face height.
  - Scale: Face width (temple-to-temple) multiplied by `1.65`.
  - Rotation: Angle of the eye-to-eye baseline vector.

### 3. `mustache.png` (Classic Handlebar Mustache)
- **Description**: Classic dark brown handlebar mustache.
- **Source**: Procedurally rendered vector asset for the Smart Vision Agent project.
- **Licence**: CC0 1.0 Universal (Public Domain Dedication).
- **Native Dimensions**: 300 x 100 px.
- **Anchor Definition**:
  - Center: Philtrum point directly above the upper lip (MediaPipe landmark 164 or between nose 2 and upper lip 0).
  - Scale: Mouth width multiplied by `1.2`.
  - Rotation: Angle of the mouth line or eye-to-eye baseline vector.
