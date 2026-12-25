import * as THREE from "three";

/**
 * Generates recognizable stylized 3D procedural fallback accessories in Three.js
 * when optional external `.glb` files are not hosted on static deployments (e.g. Vercel
 * without `VITE_MODELS_BASE_URL`). Keeps all 22+ 3D filters visibly working with zero 404 errors.
 */
export function createProceduralFaceAccessory(modelId: string): THREE.Group {
  const group = new THREE.Group();

  const std = (color: number, metalness = 0.25, roughness = 0.45, opacity = 1) =>
    new THREE.MeshStandardMaterial({
      color,
      metalness,
      roughness,
      side: THREE.DoubleSide,
      transparent: opacity < 1,
      opacity,
    });

  switch (modelId) {
    case "cowboy_hat":
    case "hat": {
      const darkBrown = std(modelId === "hat" ? 0x1e293b : 0x5c3a21, 0.1, 0.72);
      const bandMat = std(modelId === "hat" ? 0xf59e0b : 0xd97706, 0.55, 0.35);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.54, 0.58, 0.04, 32), darkBrown);
      brim.scale.set(1.0, 1.0, 1.15);
      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.31, 0.32, 24), darkBrown);
      crown.position.y = 0.18;
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.315, 0.315, 0.045, 24), bandMat);
      band.position.y = 0.045;
      group.add(brim, crown, band);
      break;
    }

    case "cap":
    case "military_hat": {
      const baseColor = modelId === "military_hat" ? 0x365314 : 0x1d4ed8;
      const fabric = std(baseColor, 0.08, 0.75);
      const visorMat = std(modelId === "military_hat" ? 0x1a2e05 : 0x1e3a8a, 0.2, 0.5);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.34, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.52),
        fabric
      );
      const visor = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.35, 0.03, 20, 1, false, -Math.PI * 0.45, Math.PI * 0.9), visorMat);
      visor.position.set(0, 0.01, 0.22);
      visor.rotation.x = 0.12;
      group.add(dome, visor);
      if (modelId === "military_hat") {
        const badge = new THREE.Mesh(new THREE.OctahedronGeometry(0.055), std(0xfbbf24, 0.85, 0.2));
        badge.position.set(0, 0.16, 0.33);
        group.add(badge);
      }
      break;
    }

    case "kings_crown": {
      const gold = std(0xfbbf24, 0.85, 0.2);
      const ruby = std(0xe11d48, 0.4, 0.15);
      const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.32, 0.14, 24, 1, true), gold);
      group.add(ring);
      const points = 6;
      for (let i = 0; i < points; i++) {
        const ang = (i / points) * Math.PI * 2;
        const spike = new THREE.Mesh(new THREE.ConeGeometry(0.075, 0.22, 6), gold);
        spike.position.set(Math.cos(ang) * 0.31, 0.16, Math.sin(ang) * 0.31);
        const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.035), ruby);
        gem.position.set(Math.cos(ang) * 0.34, 0.04, Math.sin(ang) * 0.34);
        group.add(spike, gem);
      }
      break;
    }

    case "free_sunglasses":
    case "animatronic_eyes": {
      const isGlow = modelId === "animatronic_eyes";
      const frame = std(isGlow ? 0x334155 : 0x0f172a, 0.65, 0.25);
      const lens = isGlow
        ? new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 1.2 })
        : std(0x020617, 0.4, 0.1, 0.85);
      const leftLens = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.18, 0.04), lens);
      leftLens.position.set(-0.22, 0, 0);
      const rightLens = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.18, 0.04), lens);
      rightLens.position.set(0.22, 0, 0);
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.04, 0.04), frame);
      bridge.position.set(0, 0.03, 0);
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.03, 0.04), frame);
      topBar.position.set(0, 0.09, 0);
      group.add(leftLens, rightLens, bridge, topBar);
      break;
    }

    case "face_mask":
    case "churs_mask":
    case "shemagh_helmet":
    case "grotesque_helmet":
    case "skynd_mask": {
      const colorMap: Record<string, number> = {
        face_mask: 0x1e293b,
        churs_mask: 0xdc2626,
        shemagh_helmet: 0x475569,
        grotesque_helmet: 0x7c3aed,
        skynd_mask: 0xe2e8f0,
      };
      const shellMat = std(colorMap[modelId] ?? 0x334155, 0.45, 0.35);
      const shield = new THREE.Mesh(
        new THREE.CylinderGeometry(0.36, 0.28, 0.46, 18, 1, false, -Math.PI * 0.42, Math.PI * 0.84),
        shellMat
      );
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.09, 0.06), std(0x38bdf8, 0.7, 0.2));
      visor.position.set(0, 0.1, 0.32);
      group.add(shield, visor);
      break;
    }

    case "mustache_3d":
    case "bubble_mustache":
    case "full_beard":
    case "pubg_beard": {
      const isBeard = modelId === "full_beard" || modelId === "pubg_beard";
      const hair = std(modelId === "bubble_mustache" ? 0xf472b6 : 0x292524, 0.05, 0.82);
      const leftCurl = new THREE.Mesh(new THREE.CapsuleGeometry(0.06, 0.22, 6, 12), hair);
      leftCurl.position.set(-0.15, 0.02, 0);
      leftCurl.rotation.z = 1.25;
      const rightCurl = new THREE.Mesh(new THREE.CapsuleGeometry(0.06, 0.22, 6, 12), hair);
      rightCurl.position.set(0.15, 0.02, 0);
      rightCurl.rotation.z = -1.25;
      group.add(leftCurl, rightCurl);
      if (isBeard) {
        const chinGuard = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 12), hair);
        chinGuard.scale.set(1.0, 1.15, 0.65);
        chinGuard.position.set(0, -0.22, -0.02);
        group.add(chinGuard);
      }
      break;
    }

    case "bunny_ears":
    case "werewolf_ears": {
      const isBunny = modelId === "bunny_ears";
      const outer = std(isBunny ? 0xf8fafc : 0x57534e, 0.05, 0.7);
      const inner = std(0xf472b6, 0.05, 0.6);
      const earH = isBunny ? 0.56 : 0.32;
      const leftEar = new THREE.Mesh(new THREE.ConeGeometry(0.11, earH, 12), outer);
      leftEar.position.set(-0.22, earH * 0.45, 0);
      leftEar.rotation.z = isBunny ? 0.14 : 0.38;
      const rightEar = new THREE.Mesh(new THREE.ConeGeometry(0.11, earH, 12), outer);
      rightEar.position.set(0.22, earH * 0.45, 0);
      rightEar.rotation.z = isBunny ? -0.14 : -0.38;
      const leftIn = new THREE.Mesh(new THREE.ConeGeometry(0.06, earH * 0.75, 10), inner);
      leftIn.position.set(-0.22, earH * 0.42, 0.03);
      leftIn.rotation.z = leftEar.rotation.z;
      const rightIn = new THREE.Mesh(new THREE.ConeGeometry(0.06, earH * 0.75, 10), inner);
      rightIn.position.set(0.22, earH * 0.42, 0.03);
      rightIn.rotation.z = rightEar.rotation.z;
      const band = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.025, 10, 24, Math.PI), std(0xa78bfa, 0.4, 0.3));
      group.add(band, leftEar, rightEar, leftIn, rightIn);
      break;
    }

    case "unicorn_horn": {
      const hornMat = new THREE.MeshStandardMaterial({
        color: 0xfde047,
        emissive: 0xa855f7,
        emissiveIntensity: 0.35,
        metalness: 0.75,
        roughness: 0.2,
      });
      const horn = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.62, 16), hornMat);
      horn.position.set(0, 0.26, 0.06);
      horn.rotation.x = 0.2;
      group.add(horn);
      break;
    }

    case "headphone": {
      const shell = std(0x1e293b, 0.55, 0.3);
      const neon = new THREE.MeshStandardMaterial({ color: 0xa78bfa, emissive: 0x7c3aed, emissiveIntensity: 0.8 });
      const arc = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.038, 12, 28, Math.PI), shell);
      arc.position.y = 0.05;
      const cupL = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.1, 20), shell);
      cupL.rotation.z = Math.PI / 2;
      cupL.position.set(-0.44, -0.02, 0);
      const cupR = cupL.clone();
      cupR.position.x = 0.44;
      const ringL = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.015, 8, 20), neon);
      ringL.rotation.y = Math.PI / 2;
      ringL.position.set(-0.495, -0.02, 0);
      const ringR = ringL.clone();
      ringR.position.x = 0.495;
      group.add(arc, cupL, cupR, ringL, ringR);
      break;
    }

    default: {
      const visor = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.04, 12, 28), std(0xa78bfa, 0.6, 0.25));
      group.add(visor);
      break;
    }
  }

  return group;
}

export function createProceduralBodyAccessory(type: string): THREE.Group {
  const group = new THREE.Group();
  if (type === "military_armor") {
    const armorMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      metalness: 0.72,
      roughness: 0.32,
      side: THREE.DoubleSide,
    });
    const chest = new THREE.Mesh(new THREE.BoxGeometry(0.74, 0.62, 0.28), armorMat);
    const core = new THREE.Mesh(
      new THREE.CylinderGeometry(0.09, 0.09, 0.05, 20),
      new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 1.4 })
    );
    core.rotation.x = Math.PI / 2;
    core.position.set(0, 0.08, 0.15);
    const padL = new THREE.Mesh(new THREE.SphereGeometry(0.18, 14, 10), armorMat);
    padL.position.set(-0.44, 0.24, 0);
    const padR = padL.clone();
    padR.position.x = 0.44;
    group.add(chest, core, padL, padR);
  } else {
    // Stylized holographic cyber-wings
    const wingMat = new THREE.MeshStandardMaterial({
      color: 0xc084fc,
      emissive: 0x7c3aed,
      emissiveIntensity: 0.55,
      metalness: 0.4,
      roughness: 0.3,
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
    });
    for (const side of [-1, 1]) {
      for (let i = 0; i < 4; i++) {
        const feather = new THREE.Mesh(new THREE.BoxGeometry(0.48 - i * 0.06, 0.09, 0.025), wingMat);
        feather.position.set(side * (0.28 + i * 0.03), 0.16 - i * 0.11, -0.05);
        feather.rotation.z = side * (0.38 - i * 0.14);
        group.add(feather);
      }
    }
  }
  return group;
}
