/* RoomTwin Agent — Three.js r128 3D Digital Twin + Automatic 2D Tactical Map Fallback */
(function (global) {
  'use strict';

  const STATE_COLORS = {
    idle: 0x00f0ff,
    thinking: 0x8b5cf6,
    planning_path: 0x38bdf8,
    walking: 0x10b981,
    inspecting: 0xffb020,
    opening_laptop: 0x38bdf8,
    typing: 0x00f0ff,
    browsing: 0x38bdf8,
    talking: 0xf472b6
  };

  function hexToCss(hex) {
    return '#' + (Number(hex) & 0xffffff).toString(16).padStart(6, '0');
  }

  function hexToRgba(hex, alpha) {
    const n = Number(hex) & 0xffffff;
    const r = (n >> 16) & 255;
    const g = (n >> 8) & 255;
    const b = n & 255;
    return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
  }

  function parseColorHex(hexStr, fallback) {
    const fb = fallback !== undefined ? (Number(fallback) & 0xffffff) : 0x00f0ff;
    if (typeof hexStr === 'number' && Number.isFinite(hexStr)) {
      return hexStr & 0xffffff;
    }
    if (typeof hexStr === 'string') {
      let clean = hexStr.trim().replace(/^#/, '').replace(/^0x/i, '');
      if (clean.length === 3 && /^[0-9a-fA-F]{3}$/.test(clean)) {
        clean = clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2];
      }
      if (/^[0-9a-fA-F]{6}$/.test(clean)) {
        return parseInt(clean, 16) & 0xffffff;
      }
    }
    return fb;
  }

  function hexToRgbObj(hex) {
    const n = Number(hex) & 0xffffff;
    return {
      r: (n >> 16) & 255,
      g: (n >> 8) & 255,
      b: n & 255
    };
  }

  function rgbObjToHex(rgb) {
    const r = clamp(Math.round(rgb.r), 0, 255);
    const g = clamp(Math.round(rgb.g), 0, 255);
    const b = clamp(Math.round(rgb.b), 0, 255);
    return (r << 16) | (g << 8) | b;
  }

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function lerpAngle(a, b, t) {
    let diff = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
    if (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
  }

  function makeVec3(x, y, z) {
    if (typeof THREE !== 'undefined' && typeof THREE.Vector3 === 'function') {
      return new THREE.Vector3(x || 0, y || 0, z || 0);
    }
    return {
      x: Number(x) || 0,
      y: Number(y) || 0,
      z: Number(z) || 0,
      set: function (nx, ny, nz) {
        this.x = nx;
        this.y = ny;
        this.z = nz;
        return this;
      },
      copy: function (v) {
        this.x = v.x;
        this.y = v.y;
        this.z = v.z;
        return this;
      },
      clone: function () {
        return makeVec3(this.x, this.y, this.z);
      },
      distanceTo: function (v) {
        return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z);
      }
    };
  }

  function disposeObject3D(root) {
    if (!root) return;
    root.traverse((obj) => {
      if (!obj.isSprite && obj.geometry && typeof obj.geometry.dispose === 'function') {
        obj.geometry.dispose();
      }
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          if (m.map && typeof m.map.dispose === 'function') m.map.dispose();
          if (typeof m.dispose === 'function') m.dispose();
        });
      }
    });
  }

  function wrapTextLines(ctx, text, maxWidth, maxLines) {
    const words = String(text || '').replace(/\s+/g, ' ').trim().split(' ');
    const lines = [];
    let current = '';
    for (let i = 0; i < words.length; i++) {
      const test = current ? current + ' ' + words[i] : words[i];
      if (ctx.measureText(test).width > maxWidth && current) {
        lines.push(current);
        current = words[i];
        if (lines.length >= maxLines) break;
      } else {
        current = test;
      }
    }
    if (current && lines.length < maxLines) {
      lines.push(current);
    }
    return lines;
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }

  class RoomTwinScene {
    constructor(canvas, options) {
      this.canvas = canvas;
      this.options = options || {};
      this.onCameraModeChange = this.options.onCameraModeChange || function () {};
      this.onPlaceLaptop = this.options.onPlaceLaptop || function () {};
      this.onAvatarPoseChange = this.options.onAvatarPoseChange || function () {};
      this.onObjectClick = this.options.onObjectClick || function () {};

      this.webglAvailable = false;
      this._contextLost = false;
      this.floorY = 0;
      this.agentState = 'idle';
      this.renderMode = 'architectural';
      this.personaLabel = 'ROOMTWIN SWARM';
      this._personaColorHex = 0x00f0ff;
      this._personaColorCurrent = null;
      this._personaColorTarget = null;
      this._avatarColorCurrent = null;
      this._avatarColorTarget = null;
      this._avatarRgb2D = hexToRgbObj(0x00f0ff);
      this._personaRgb2D = hexToRgbObj(0x00f0ff);
      this._lastDt2D = 0.016;
      this.mouthAmplitude = 0;
      this.cameraMode = 'free';
      this.placementMode = false;
      this.gridVisible = false;

      // Architectural room shell & point cloud material refs
      this._roomWallMats = [];
      this._roomTrimMats = [];
      this._roomFloorSlab = null;
      this._roomFloorGrid = null;
      this._pointCloudMat = null;
      this._walls2D = [];

      // Room spatial metadata
      this._roomBounds = {
        minX: -3.2,
        maxX: 3.2,
        minZ: -2.8,
        maxZ: 2.8,
        maxY: 2.6,
        centerX: 0,
        centerZ: 0
      };

      // Avatar kinematic state
      this._avatarPos = makeVec3(0, 0, 1.35);
      this._avatarTargetPos = makeVec3(0, 0, 1.35);
      this._avatarYaw = Math.PI;
      this._avatarTargetYaw = Math.PI;
      this._walkQueue = [];
      this._walkSpeed = 1.45; // m/s
      this._walkPhase = 0;
      this._isMovingAlongPath = false;
      this._inspectTargetPos = null;
      this._lastPoseBroadcast = 0;

      // Laptop state
      this._laptopPose = { position: [0.0, 0.76, -1.6], yaw: 0 };
      this._laptopOpenTarget = 0; // 0 = closed, 1 = open (108 deg)
      this._laptopOpenCurrent = 0;
      this._laptopScreenData = null;

      // Object registry for highlighting and raycasting
      this._objectEntries = new Map();
      this._objectHitMeshes = [];
      this._highlightedId = null;

      // Path visualization state
      this._pathPulseBeads = [];
      this._pathCurve = null;
      this._pathGoalRing = null;

      // Custom OrbitControls state (3D mode)
      this._orbit = {
        target: makeVec3(0, 0.85, 0),
        desiredTarget: makeVec3(0, 0.85, 0),
        theta: 0.62,
        desiredTheta: 0.62,
        phi: 1.05,
        desiredPhi: 1.05,
        radius: 6.4,
        desiredRadius: 6.4,
        dragging: false,
        dragButton: 0,
        lastX: 0,
        lastY: 0,
        downX: 0,
        downY: 0,
        pinchDist: 0
      };

      // 2D Tactical Map fallback state
      this._ctx2d = null;
      this._width2D = 800;
      this._height2D = 600;
      this._dpr2D = 1;
      this._points2D = null;
      this._objects2D = [];
      this._occ2D = null;
      this._path2D = [];
      this._highlightPos2D = null;
      this._hoverWorld2D = null;
      this._view2D = {
        centerX: 0,
        centerZ: 0,
        targetCenterX: 0,
        targetCenterZ: 0,
        zoom: 85,
        targetZoom: 85,
        dragging: false,
        lastX: 0,
        lastY: 0,
        downX: 0,
        downY: 0,
        pointers: new Map(),
        pinchStartDist: 0,
        pinchStartZoom: 85
      };

      this._elapsed = 0;
      this._rafId = null;
      this._onResize = null;
      this._onContextLost = null;
      this._onContextRestored = null;

      const webglReady = this._initThree();
      if (webglReady) {
        this.webglAvailable = true;
        this._raycaster = new THREE.Raycaster();
        this._pointerNDC = new THREE.Vector2();
        this._floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
        this._clock = new THREE.Clock();

        this._buildEnvironment();
        this._buildAvatar();
        this._personaColorCurrent = new THREE.Color(this._personaColorHex);
        this._personaColorTarget = new THREE.Color(this._personaColorHex);
        this._avatarColorCurrent = new THREE.Color(this._personaColorHex);
        this._avatarColorTarget = new THREE.Color(this._personaColorHex);
        this._buildVirtualLaptop();
        this._buildPlacementGhost();
        this._bindControls();
        this._startLoop();
      } else {
        this.webglAvailable = false;
        this._initFallback2D();
      }
    }

    _initThree() {
      if (typeof THREE === 'undefined' || !this.canvas) {
        return false;
      }

      const w = this.canvas.clientWidth || window.innerWidth || 800;
      const h = this.canvas.clientHeight || window.innerHeight || 600;

      let renderer = null;

      // Attempt (a): standard antialiased context with default power preference
      try {
        renderer = new THREE.WebGLRenderer({
          canvas: this.canvas,
          antialias: true,
          powerPreference: 'default'
        });
        if (!renderer || typeof renderer.getContext !== 'function' || !renderer.getContext()) {
          renderer = null;
        }
      } catch (_errA) {
        renderer = null;
      }

      // Attempt (b): low-overhead WebGL without antialias/alpha and allowing software/caveat GPUs
      if (!renderer) {
        try {
          renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: false,
            alpha: false,
            failIfMajorPerformanceCaveat: false
          });
          if (!renderer || typeof renderer.getContext !== 'function' || !renderer.getContext()) {
            renderer = null;
          }
        } catch (_errB) {
          renderer = null;
        }
      }

      // Attempt (c): explicit webgl2 / webgl / experimental-webgl context lookup
      if (!renderer) {
        try {
          const gl =
            this.canvas.getContext('webgl2', { antialias: false }) ||
            this.canvas.getContext('webgl', { antialias: false }) ||
            this.canvas.getContext('experimental-webgl');
          if (gl) {
            renderer = new THREE.WebGLRenderer({
              canvas: this.canvas,
              context: gl
            });
            if (!renderer || typeof renderer.getContext !== 'function' || !renderer.getContext()) {
              renderer = null;
            }
          }
        } catch (_errC) {
          renderer = null;
        }
      }

      if (!renderer) {
        return false;
      }

      try {
        this.renderer = renderer;
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(w, h, false);
        if (typeof THREE.sRGBEncoding !== 'undefined') {
          this.renderer.outputEncoding = THREE.sRGBEncoding;
        }
        if (typeof THREE.ACESFilmicToneMapping !== 'undefined') {
          this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
          this.renderer.toneMappingExposure = 1.15;
        }

        // Handle WebGL context loss gracefully without crashing
        this._onContextLost = (e) => {
          if (e && typeof e.preventDefault === 'function') {
            e.preventDefault();
          }
          this._contextLost = true;
        };
        this._onContextRestored = () => {
          this._contextLost = false;
        };
        this.canvas.addEventListener('webglcontextlost', this._onContextLost, false);
        this.canvas.addEventListener('webglcontextrestored', this._onContextRestored, false);

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x040814);
        this.scene.fog = new THREE.FogExp2(0x040814, 0.022);

        this.camera = new THREE.PerspectiveCamera(50, w / Math.max(1, h), 0.05, 80);

        // Lighting
        const hemi = new THREE.HemisphereLight(0xa6e1ff, 0x0e1a30, 1.12);
        this.scene.add(hemi);

        const dir = new THREE.DirectionalLight(0xf0f9ff, 0.95);
        dir.position.set(4.5, 8.5, 5.0);
        this.scene.add(dir);

        const cyanRim = new THREE.PointLight(0x00f0ff, 1.1, 16);
        cyanRim.position.set(-3.5, 2.8, 3.0);
        this.scene.add(cyanRim);

        const violetRim = new THREE.PointLight(0x8b5cf6, 0.9, 16);
        violetRim.position.set(3.5, 2.4, -3.2);
        this.scene.add(violetRim);

        // Dynamic groups
        this.roomShellGroup = new THREE.Group();
        this.pointCloudGroup = new THREE.Group();
        this.objectsGroup = new THREE.Group();
        this.gridOverlayGroup = new THREE.Group();
        this.gridOverlayGroup.visible = false;
        this.pathGroup = new THREE.Group();
        this.highlightRingGroup = new THREE.Group();

        this.scene.add(this.roomShellGroup);
        this.scene.add(this.pointCloudGroup);
        this.scene.add(this.objectsGroup);
        this.scene.add(this.gridOverlayGroup);
        this.scene.add(this.pathGroup);
        this.scene.add(this.highlightRingGroup);

        this._onResize = () => {
          if (!this.renderer || !this.camera) return;
          const nw = this.canvas.clientWidth || window.innerWidth || 800;
          const nh = this.canvas.clientHeight || window.innerHeight || 600;
          this.camera.aspect = nw / Math.max(1, nh);
          this.camera.updateProjectionMatrix();
          this.renderer.setSize(nw, nh, false);
        };
        window.addEventListener('resize', this._onResize);

        return true;
      } catch (_errSetup) {
        try {
          if (this.renderer && typeof this.renderer.dispose === 'function') {
            this.renderer.dispose();
          }
        } catch (_ignore) {}
        this.renderer = null;
        return false;
      }
    }

    // ---- 3D WebGL Scene Builders ----

    _buildEnvironment() {
      // Subtle sci-fi base floor plane
      const floorGeo = new THREE.PlaneGeometry(24, 24);
      const floorMat = new THREE.MeshStandardMaterial({
        color: 0x060d1e,
        roughness: 0.82,
        metalness: 0.2
      });
      this._baseFloorMesh = new THREE.Mesh(floorGeo, floorMat);
      this._baseFloorMesh.rotation.x = -Math.PI / 2;
      this._baseFloorMesh.position.y = -0.008;
      this.scene.add(this._baseFloorMesh);

      // Subtle reference grid
      this._refGrid = new THREE.GridHelper(16, 32, 0x00a8c6, 0x0e2040);
      this._refGrid.position.y = -0.002;
      if (this._refGrid.material) {
        this._refGrid.material.transparent = true;
        this._refGrid.material.opacity = 0.32;
      }
      this.scene.add(this._refGrid);

      // Highlight pulsing floor ring for inspected object
      const ringGeo = new THREE.TorusGeometry(0.55, 0.022, 12, 48);
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0xffb020,
        transparent: true,
        opacity: 0.85
      });
      this._highlightRing = new THREE.Mesh(ringGeo, ringMat);
      this._highlightRing.rotation.x = Math.PI / 2;
      this._highlightRing.visible = false;
      this.highlightRingGroup.add(this._highlightRing);
    }

    _buildAvatar() {
      const root = new THREE.Group();
      root.position.copy(this._avatarPos);
      root.rotation.y = this._avatarYaw;

      const armorMat = new THREE.MeshStandardMaterial({
        color: 0x162b4f,
        emissive: 0x0a2448,
        emissiveIntensity: 0.65,
        metalness: 0.48,
        roughness: 0.30,
        transparent: true,
        opacity: 0.90
      });
      const cyanGlowMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.96
      });
      const innerCoreMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.56
      });
      const wireMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        wireframe: true,
        transparent: true,
        opacity: 0.48
      });

      this._avatarArmorMat = armorMat;
      this._avatarAccentMat = cyanGlowMat;
      this._avatarInnerCoreMat = innerCoreMat;
      this._avatarWireMat = wireMat;

      // Subtle luminous floor glow disc underneath avatar
      const floorGlowDisc = new THREE.Mesh(
        new THREE.CircleGeometry(0.46, 36),
        new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.16,
          depthWrite: false,
          side: THREE.DoubleSide
        })
      );
      floorGlowDisc.rotation.x = -Math.PI / 2;
      floorGlowDisc.position.y = 0.008;
      root.add(floorGlowDisc);
      this._avatarFloorGlow = floorGlowDisc;

      // Ground telemetry ring (crisp inner ring)
      const groundRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.34, 0.018, 10, 44),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.90 })
      );
      groundRing.rotation.x = Math.PI / 2;
      groundRing.position.y = 0.016;
      root.add(groundRing);
      this._avatarGroundRing = groundRing;

      // Pulsing outer floor beacon ring so agent stands out unmistakably anywhere in the room
      const beaconRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.48, 0.014, 10, 48),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.58 })
      );
      beaconRing.rotation.x = Math.PI / 2;
      beaconRing.position.y = 0.014;
      root.add(beaconRing);
      this._avatarBeaconRing = beaconRing;

      // Radar pulse ring for planning_path
      const radarRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.35, 0.014, 8, 40),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.0 })
      );
      radarRing.rotation.x = Math.PI / 2;
      radarRing.position.y = 0.022;
      root.add(radarRing);
      this._avatarRadarRing = radarRing;

      // Body group (allows subtle vertical bobbing during stride/idle; ~1.72m tall grounded at y=0)
      const bodyGroup = new THREE.Group();
      root.add(bodyGroup);
      this._avatarBody = bodyGroup;

      // Helper to build articulated leg
      const buildLeg = (xOffset) => {
        const hip = new THREE.Group();
        hip.position.set(xOffset, 0.84, 0);

        const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.056, 0.42, 10), armorMat);
        thigh.position.y = -0.21;
        hip.add(thigh);

        const knee = new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 8), cyanGlowMat);
        knee.position.y = -0.42;
        hip.add(knee);

        const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.054, 0.046, 0.36, 10), armorMat);
        shin.position.y = -0.60;
        hip.add(shin);

        const boot = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.19), armorMat);
        boot.position.set(0, -0.80, 0.035);
        hip.add(boot);

        const bootSole = new THREE.Mesh(new THREE.BoxGeometry(0.118, 0.018, 0.198), cyanGlowMat);
        bootSole.position.set(0, -0.831, 0.035);
        hip.add(bootSole);

        return hip;
      };

      this._leftLeg = buildLeg(-0.11);
      this._rightLeg = buildLeg(0.11);
      bodyGroup.add(this._leftLeg, this._rightLeg);

      // Pelvis
      const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.12, 0.18), armorMat);
      pelvis.position.y = 0.88;
      bodyGroup.add(pelvis);

      // Upper torso group
      const torsoGroup = new THREE.Group();
      torsoGroup.position.y = 0.94;
      bodyGroup.add(torsoGroup);
      this._avatarTorso = torsoGroup;

      const chest = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.46, 0.21), armorMat);
      chest.position.y = 0.24;
      torsoGroup.add(chest);

      // Luminous inner torso core for unmistakable holographic presence
      const innerTorsoCore = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.34, 0.14), innerCoreMat);
      innerTorsoCore.position.y = 0.24;
      torsoGroup.add(innerTorsoCore);

      const chestWire = new THREE.Mesh(new THREE.BoxGeometry(0.395, 0.495, 0.245), wireMat);
      chestWire.position.y = 0.24;
      torsoGroup.add(chestWire);

      // Glowing chest emblem core
      const core = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.028, 18), cyanGlowMat);
      core.rotation.x = Math.PI / 2;
      core.position.set(0, 0.28, 0.114);
      torsoGroup.add(core);
      this._avatarCore = core;

      // Helper to build articulated arm with elbow pivot
      const buildArm = (xOffset) => {
        const shoulder = new THREE.Group();
        shoulder.position.set(xOffset, 0.42, 0);

        const joint = new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 8), cyanGlowMat);
        shoulder.add(joint);

        const upper = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.044, 0.28, 10), armorMat);
        upper.position.y = -0.15;
        shoulder.add(upper);

        const elbow = new THREE.Group();
        elbow.position.y = -0.29;
        shoulder.add(elbow);

        const fore = new THREE.Mesh(new THREE.CylinderGeometry(0.043, 0.036, 0.26, 10), armorMat);
        fore.position.y = -0.13;
        elbow.add(fore);

        const wrist = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.009, 8, 16), cyanGlowMat);
        wrist.rotation.x = Math.PI / 2;
        wrist.position.y = -0.25;
        elbow.add(wrist);

        const hand = new THREE.Mesh(new THREE.BoxGeometry(0.065, 0.08, 0.055), armorMat);
        hand.position.y = -0.30;
        elbow.add(hand);

        return { shoulder, elbow };
      };

      const leftArm = buildArm(-0.24);
      const rightArm = buildArm(0.24);
      this._leftArm = leftArm;
      this._rightArm = rightArm;
      torsoGroup.add(leftArm.shoulder, rightArm.shoulder);

      // Head group (~1.72m top of crown)
      const headGroup = new THREE.Group();
      headGroup.position.set(0, 0.54, 0);
      torsoGroup.add(headGroup);
      this._avatarHead = headGroup;

      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.09, 10), armorMat);
      neck.position.y = -0.02;
      headGroup.add(neck);

      const skull = new THREE.Mesh(new THREE.SphereGeometry(0.132, 16, 14), armorMat);
      skull.scale.set(0.95, 1.06, 1.02);
      skull.position.y = 0.105;
      headGroup.add(skull);

      // Luminous inner head core
      const headCore = new THREE.Mesh(new THREE.SphereGeometry(0.095, 12, 10), innerCoreMat);
      headCore.position.y = 0.105;
      headGroup.add(headCore);

      const skullWire = new THREE.Mesh(new THREE.SphereGeometry(0.148, 12, 10), wireMat);
      skullWire.scale.set(0.95, 1.06, 1.02);
      skullWire.position.y = 0.105;
      headGroup.add(skullWire);

      // Crisp animated glowing visor
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.20, 0.056, 0.064), cyanGlowMat);
      visor.position.set(0, 0.132, 0.108);
      headGroup.add(visor);
      this._avatarVisor = visor;

      // Animated mouth / vocal equalizer bars driven by setMouthAmplitude(0..1)
      this._mouthBars = [];
      const mouthGroup = new THREE.Group();
      mouthGroup.position.set(0, 0.052, 0.125);
      headGroup.add(mouthGroup);

      for (let i = -2; i <= 2; i++) {
        const barMat = new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.92
        });
        const bar = new THREE.Mesh(new THREE.BoxGeometry(0.017, 0.013, 0.013), barMat);
        bar.position.x = i * 0.024;
        mouthGroup.add(bar);
        this._mouthBars.push(bar);
      }

      // Rotating Thinking Halo Rings
      const haloGroup = new THREE.Group();
      haloGroup.position.set(0, 0.29, 0);
      headGroup.add(haloGroup);
      this._haloGroup = haloGroup;

      const haloOuter = new THREE.Mesh(
        new THREE.TorusGeometry(0.21, 0.01, 8, 36),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.85 })
      );
      haloOuter.rotation.x = Math.PI / 2;
      haloGroup.add(haloOuter);
      this._haloOuter = haloOuter;

      const haloInner = new THREE.Mesh(
        new THREE.TorusGeometry(0.145, 0.008, 8, 28),
        new THREE.MeshBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.75 })
      );
      haloInner.rotation.x = Math.PI / 2.6;
      haloGroup.add(haloInner);
      this._haloInner = haloInner;

      // Holographic Inspection Scan Beam Cone (visible when inspecting)
      const beamGeo = new THREE.ConeGeometry(0.32, 1.35, 18, 1, true);
      beamGeo.translate(0, -0.675, 0);
      beamGeo.rotateX(-Math.PI / 2);
      const beamMat = new THREE.MeshBasicMaterial({
        color: 0xffb020,
        transparent: true,
        opacity: 0.28,
        side: THREE.DoubleSide,
        wireframe: true
      });
      this._inspectBeam = new THREE.Mesh(beamGeo, beamMat);
      this._inspectBeam.position.set(0, 0.132, 0.14);
      this._inspectBeam.visible = false;
      headGroup.add(this._inspectBeam);

      // Floating Persona Nameplate Badge above the avatar's head
      this._nameplateCanvas = document.createElement('canvas');
      this._nameplateCanvas.width = 512;
      this._nameplateCanvas.height = 128;
      this._nameplateTexture = new THREE.CanvasTexture(this._nameplateCanvas);
      this._nameplateTexture.minFilter = THREE.LinearFilter;
      const nameplateMat = new THREE.SpriteMaterial({
        map: this._nameplateTexture,
        transparent: true,
        depthTest: false
      });
      this._avatarNameplate = new THREE.Sprite(nameplateMat);
      this._avatarNameplate.position.set(0, 2.06, 0);
      this._avatarNameplate.scale.set(1.12, 0.28, 1);
      this._avatarNameplate.renderOrder = 30;
      root.add(this._avatarNameplate);
      this._redrawAvatarNameplate();

      // Avatar holographic aura light
      this._avatarLight = new THREE.PointLight(0x00f0ff, 1.15, 4.6);
      this._avatarLight.position.set(0, 1.35, 0.25);
      root.add(this._avatarLight);

      this.avatarGroup = root;
      this.scene.add(this.avatarGroup);
    }

    _redrawAvatarNameplate() {
      if (!this._nameplateCanvas || !this._nameplateTexture) return;
      const canvas = this._nameplateCanvas;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const accent = hexToCss(this._personaColorHex);
      const text = String(this.personaLabel || 'ROOMTWIN SWARM').toUpperCase().slice(0, 26);

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Pill backdrop with glowing persona accent border
      ctx.fillStyle = 'rgba(5, 13, 30, 0.90)';
      ctx.strokeStyle = accent;
      ctx.lineWidth = 5;
      drawRoundedRect(ctx, 18, 22, 476, 84, 42);
      ctx.fill();
      ctx.stroke();

      // Inner accent dot on left
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(62, 64, 12, 0, Math.PI * 2);
      ctx.fill();

      // Persona label text
      ctx.fillStyle = '#f0faff';
      ctx.font = 'bold 34px "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, 272, 65);

      this._nameplateTexture.needsUpdate = true;
    }

    _buildVirtualLaptop() {
      const laptopGroup = new THREE.Group();
      const pos = this._laptopPose.position;
      laptopGroup.position.set(pos[0], pos[1], pos[2]);
      laptopGroup.rotation.y = this._laptopPose.yaw || 0;

      const chassisMat = new THREE.MeshStandardMaterial({
        color: 0x151e30,
        metalness: 0.72,
        roughness: 0.28
      });

      // Base deck (0.38m x 0.018m x 0.26m)
      const base = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.018, 0.26), chassisMat);
      base.position.y = 0.009;
      laptopGroup.add(base);

      // Glowing cyan perimeter trim on base
      const baseEdges = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.384, 0.02, 0.264)),
        new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.7 })
      );
      baseEdges.position.y = 0.009;
      laptopGroup.add(baseEdges);

      // Backlit keyboard texture on top of base
      const kbCanvas = document.createElement('canvas');
      kbCanvas.width = 512;
      kbCanvas.height = 320;
      const kbCtx = kbCanvas.getContext('2d');
      kbCtx.fillStyle = '#0c1426';
      kbCtx.fillRect(0, 0, 512, 320);
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 13; c++) {
          kbCtx.fillStyle = '#182744';
          kbCtx.fillRect(28 + c * 35, 24 + r * 36, 30, 28);
          kbCtx.strokeStyle = 'rgba(0, 240, 255, 0.55)';
          kbCtx.lineWidth = 1.5;
          kbCtx.strokeRect(28 + c * 35, 24 + r * 36, 30, 28);
        }
      }
      kbCtx.fillStyle = '#121f38';
      kbCtx.fillRect(190, 218, 132, 78);
      kbCtx.strokeStyle = 'rgba(139, 92, 246, 0.65)';
      kbCtx.strokeRect(190, 218, 132, 78);

      const kbTex = new THREE.CanvasTexture(kbCanvas);
      const kbPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(0.35, 0.23),
        new THREE.MeshBasicMaterial({ map: kbTex })
      );
      kbPlane.rotation.x = -Math.PI / 2;
      kbPlane.position.y = 0.019;
      laptopGroup.add(kbPlane);

      // Rear hinge pivot (at z = -0.125 so lid opens backward, screen faces +Z)
      const lidPivot = new THREE.Group();
      lidPivot.position.set(0, 0.018, -0.125);
      laptopGroup.add(lidPivot);
      this._laptopLidPivot = lidPivot;

      const lidShell = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.24, 0.011), chassisMat);
      lidShell.position.set(0, 0.12, 0);
      lidPivot.add(lidShell);

      const lidEdge = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.383, 0.243, 0.013)),
        new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.75 })
      );
      lidEdge.position.set(0, 0.12, 0);
      lidPivot.add(lidEdge);

      // Dynamic CanvasTexture display on inner face (+Z side of lidShell)
      this._laptopCanvas = document.createElement('canvas');
      this._laptopCanvas.width = 1024;
      this._laptopCanvas.height = 640;
      this._laptopTexture = new THREE.CanvasTexture(this._laptopCanvas);
      this._laptopTexture.anisotropy = 4;

      const screenMesh = new THREE.Mesh(
        new THREE.PlaneGeometry(0.352, 0.214),
        new THREE.MeshBasicMaterial({ map: this._laptopTexture })
      );
      screenMesh.position.set(0, 0.122, 0.007);
      lidPivot.add(screenMesh);
      this._laptopScreenMesh = screenMesh;

      // Subtle screen glow light
      this._laptopScreenLight = new THREE.PointLight(0x00f0ff, 0.0, 1.8);
      this._laptopScreenLight.position.set(0, 0.14, 0.18);
      laptopGroup.add(this._laptopScreenLight);

      // Floating subtle label sprite
      const labelSprite = this._createLabelSprite('Virtual Laptop', '#00f0ff');
      labelSprite.position.set(0, 0.36, 0);
      labelSprite.scale.set(0.7, 0.175, 1);
      laptopGroup.add(labelSprite);

      // Start closed
      lidPivot.rotation.x = Math.PI / 2;

      this.laptopGroup = laptopGroup;
      this.scene.add(this.laptopGroup);
      this._renderLaptopCanvas(null);
    }

    _buildPlacementGhost() {
      const ghost = new THREE.Group();
      const box = new THREE.Mesh(
        new THREE.BoxGeometry(0.38, 0.04, 0.26),
        new THREE.MeshBasicMaterial({
          color: 0x00f0ff,
          transparent: true,
          opacity: 0.35
        })
      );
      box.position.y = 0.02;
      ghost.add(box);

      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.4, 0.05, 0.28)),
        new THREE.LineBasicMaterial({ color: 0x00f0ff })
      );
      edges.position.y = 0.025;
      ghost.add(edges);

      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.28, 0.012, 8, 32),
        new THREE.MeshBasicMaterial({ color: 0xffb020 })
      );
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 0.01;
      ghost.add(ring);

      ghost.visible = false;
      this._placementGhost = ghost;
      this.scene.add(ghost);
    }

    _createLabelSprite(text, borderHex) {
      const canvas = document.createElement('canvas');
      canvas.width = 512;
      canvas.height = 128;
      const ctx = canvas.getContext('2d');

      ctx.clearRect(0, 0, 512, 128);
      ctx.fillStyle = 'rgba(6, 13, 28, 0.84)';
      ctx.strokeStyle = borderHex || '#00f0ff';
      ctx.lineWidth = 4;

      drawRoundedRect(ctx, 14, 18, 484, 92, 18);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#eaf6ff';
      ctx.font = 'bold 34px "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const labelStr = String(text || '').slice(0, 28);
      ctx.fillText(labelStr, 256, 65);

      const tex = new THREE.CanvasTexture(canvas);
      tex.minFilter = THREE.LinearFilter;
      const mat = new THREE.SpriteMaterial({
        map: tex,
        transparent: true,
        depthTest: false
      });
      const sprite = new THREE.Sprite(mat);
      sprite.renderOrder = 20;
      return sprite;
    }

    _renderLaptopCanvas(data) {
      if (!this._laptopCanvas || !this._laptopTexture) return;
      const canvas = this._laptopCanvas;
      const ctx = canvas.getContext('2d');
      const W = canvas.width;
      const H = canvas.height;

      const grad = ctx.createLinearGradient(0, 0, W, H);
      grad.addColorStop(0, '#050c1e');
      grad.addColorStop(1, '#0b1836');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      ctx.fillStyle = '#0c1a38';
      ctx.fillRect(0, 0, W, 72);
      ctx.strokeStyle = '#00f0ff';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(0, 72);
      ctx.lineTo(W, 72);
      ctx.stroke();

      ['#ff3b6b', '#ffb020', '#10b981'].forEach((col, idx) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(34 + idx * 28, 36, 8, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = '#050b18';
      ctx.fillRect(130, 16, W - 160, 40);
      ctx.strokeStyle = 'rgba(0, 240, 255, 0.5)';
      ctx.lineWidth = 2;
      ctx.strokeRect(130, 16, W - 160, 40);

      const addr = (data && (data.url || data.query)) || 'roomtwin://virtual-laptop/ready';
      ctx.fillStyle = '#7deeff';
      ctx.font = '24px monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(addr).slice(0, 56), 148, 36);

      if (!data || data.action === 'open') {
        ctx.fillStyle = '#00f0ff';
        ctx.font = 'bold 46px "Segoe UI", sans-serif';
        ctx.fillText('ROOMTWIN VIRTUAL TERMINAL', 64, 175);

        ctx.fillStyle = '#9bb5d6';
        ctx.font = '28px "Segoe UI", sans-serif';
        ctx.fillText('Embodied AI Web & Spatial Research Station', 64, 232);

        ctx.fillStyle = '#8b5cf6';
        ctx.font = '24px monospace';
        ctx.fillText('> Waiting for search query or webpage URL...', 64, 315);

        ctx.strokeStyle = 'rgba(0, 240, 255, 0.12)';
        ctx.lineWidth = 1;
        for (let gx = 60; gx < W; gx += 60) {
          ctx.beginPath();
          ctx.moveTo(gx, 360);
          ctx.lineTo(gx, H - 30);
          ctx.stroke();
        }
        for (let gy = 380; gy < H; gy += 48) {
          ctx.beginPath();
          ctx.moveTo(40, gy);
          ctx.lineTo(W - 40, gy);
          ctx.stroke();
        }
      } else {
        const title = data.title || data.query || data.url || 'Search Results';
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 34px "Segoe UI", sans-serif';
        const titleLines = wrapTextLines(ctx, title, W - 96, 2);
        let yCursor = 122;
        titleLines.forEach((ln) => {
          ctx.fillText(ln, 48, yCursor);
          yCursor += 42;
        });

        const results = Array.isArray(data.results) ? data.results : [];
        if (results.length > 0 && !data.url) {
          yCursor += 10;
          const maxCards = Math.min(4, results.length);
          for (let i = 0; i < maxCards; i++) {
            const item = results[i] || {};
            ctx.fillStyle = 'rgba(18, 34, 68, 0.85)';
            ctx.fillRect(44, yCursor, W - 88, 102);
            ctx.strokeStyle = 'rgba(0, 240, 255, 0.35)';
            ctx.lineWidth = 1.5;
            ctx.strokeRect(44, yCursor, W - 88, 102);

            ctx.fillStyle = '#67e8f9';
            ctx.font = 'bold 24px "Segoe UI", sans-serif';
            ctx.fillText(String(item.title || item.url || 'Result').slice(0, 56), 62, yCursor + 28);

            ctx.fillStyle = '#34d399';
            ctx.font = '18px monospace';
            ctx.fillText(String(item.url || '').slice(0, 72), 62, yCursor + 56);

            ctx.fillStyle = '#b4c8e2';
            ctx.font = '19px "Segoe UI", sans-serif';
            ctx.fillText(String(item.snippet || '').slice(0, 78), 62, yCursor + 82);

            yCursor += 114;
            if (yCursor > H - 90) break;
          }
        } else {
          const summary = data.summary || (results[0] && results[0].snippet) || 'Content loaded. Expand overlay for interactive view.';
          ctx.fillStyle = '#cbd5e1';
          ctx.font = '24px "Segoe UI", sans-serif';
          const lines = wrapTextLines(ctx, summary, W - 96, 11);
          yCursor += 16;
          lines.forEach((ln) => {
            ctx.fillText(ln, 48, yCursor);
            yCursor += 36;
          });
        }
      }

      ctx.fillStyle = 'rgba(0, 240, 255, 0.025)';
      for (let sy = 0; sy < H; sy += 6) {
        ctx.fillRect(0, sy, W, 2);
      }

      this._laptopTexture.needsUpdate = true;
    }

    _bindControls() {
      const dom = this.canvas;

      dom.addEventListener('contextmenu', (e) => e.preventDefault());

      dom.addEventListener('pointerdown', (e) => {
        if (this.placementMode && e.button === 0) {
          this._handlePlacementClick(e);
          return;
        }
        this._orbit.dragging = true;
        this._orbit.dragButton = e.button;
        this._orbit.lastX = e.clientX;
        this._orbit.lastY = e.clientY;
        this._orbit.downX = e.clientX;
        this._orbit.downY = e.clientY;
        if (dom.setPointerCapture) {
          try { dom.setPointerCapture(e.pointerId); } catch (_e) {}
        }
      });

      dom.addEventListener('pointermove', (e) => {
        if (this.placementMode) {
          this._updatePlacementPreview(e);
          return;
        }
        if (!this._orbit.dragging) return;
        const dx = e.clientX - this._orbit.lastX;
        const dy = e.clientY - this._orbit.lastY;
        this._orbit.lastX = e.clientX;
        this._orbit.lastY = e.clientY;

        if (Math.abs(dx) + Math.abs(dy) > 0 && this.cameraMode !== 'free') {
          this.cameraMode = 'free';
          this.onCameraModeChange('free');
        }

        const isPan = this._orbit.dragButton === 2 || e.shiftKey;
        if (isPan) {
          const panScale = this._orbit.desiredRadius * 0.0014;
          const forward = new THREE.Vector3();
          this.camera.getWorldDirection(forward);
          forward.y = 0;
          forward.normalize();
          const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
          this._orbit.desiredTarget.addScaledVector(right, -dx * panScale);
          this._orbit.desiredTarget.addScaledVector(forward, dy * panScale);
        } else {
          this._orbit.desiredTheta -= dx * 0.0065;
          this._orbit.desiredPhi = clamp(this._orbit.desiredPhi - dy * 0.0065, 0.16, Math.PI * 0.485);
        }
      });

      const endDrag = (e) => {
        if (!this._orbit.dragging) return;
        this._orbit.dragging = false;
        const moveDist = Math.hypot((e.clientX || 0) - this._orbit.downX, (e.clientY || 0) - this._orbit.downY);
        if (moveDist < 5 && e.button === 0 && !this.placementMode) {
          this._handleObjectPick(e);
        }
      };

      dom.addEventListener('pointerup', endDrag);
      dom.addEventListener('pointercancel', () => { this._orbit.dragging = false; });

      dom.addEventListener('wheel', (e) => {
        e.preventDefault();
        if (this.cameraMode !== 'free') {
          this.cameraMode = 'free';
          this.onCameraModeChange('free');
        }
        const factor = e.deltaY > 0 ? 1.1 : 0.91;
        this._orbit.desiredRadius = clamp(this._orbit.desiredRadius * factor, 0.55, 20.0);
      }, { passive: false });
    }

    _raycastPlacement(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      this._pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      this._pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      this._raycaster.setFromCamera(this._pointerNDC, this.camera);

      if (this._objectHitMeshes.length > 0) {
        const hits = this._raycaster.intersectObjects(this._objectHitMeshes, false);
        if (hits.length > 0) {
          const hit = hits[0];
          const info = hit.object.userData.objectInfo || {};
          const topY = hit.object.userData.topY !== undefined ? hit.object.userData.topY : hit.point.y;
          return {
            position: [
              Number(hit.point.x.toFixed(3)),
              Number(topY.toFixed(3)),
              Number(hit.point.z.toFixed(3))
            ],
            placed_on: info.name || info.label || 'surface'
          };
        }
      }

      const floorHit = new THREE.Vector3();
      if (this._raycaster.ray.intersectPlane(this._floorPlane, floorHit)) {
        return {
          position: [
            Number(clamp(floorHit.x, -8, 8).toFixed(3)),
            Number(this.floorY.toFixed(3)),
            Number(clamp(floorHit.z, -8, 8).toFixed(3))
          ],
          placed_on: 'floor'
        };
      }
      return null;
    }

    _updatePlacementPreview(e) {
      const hit = this._raycastPlacement(e.clientX, e.clientY);
      if (!hit) {
        this._placementGhost.visible = false;
        return;
      }
      this._placementGhost.visible = true;
      this._placementGhost.position.set(hit.position[0], hit.position[1], hit.position[2]);
      const yaw = Math.atan2(this._roomBounds.centerX - hit.position[0], this._roomBounds.centerZ - hit.position[2]);
      this._placementGhost.rotation.y = yaw;
    }

    _handlePlacementClick(e) {
      const hit = this._raycastPlacement(e.clientX, e.clientY);
      if (!hit) return;
      const yaw = Number(
        Math.atan2(this._roomBounds.centerX - hit.position[0], this._roomBounds.centerZ - hit.position[2]).toFixed(3)
      );
      this.setLaptopPose(hit.position, yaw);
      this.setPlacementMode(false);
      this.onPlaceLaptop({
        position: hit.position,
        yaw: yaw,
        placed_on: hit.placed_on
      });
    }

    _handleObjectPick(e) {
      if (this._objectHitMeshes.length === 0) return;
      const rect = this.canvas.getBoundingClientRect();
      this._pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this._pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this._raycaster.setFromCamera(this._pointerNDC, this.camera);
      const hits = this._raycaster.intersectObjects(this._objectHitMeshes, false);
      if (hits.length > 0 && hits[0].object.userData.objectInfo) {
        this.onObjectClick(hits[0].object.userData.objectInfo);
      }
    }

    // ---- 2D HTML5 Canvas Top-Down Tactical Map Fallback ----

    _initFallback2D() {
      let ctx = null;
      if (this.canvas) {
        try {
          ctx = this.canvas.getContext('2d');
        } catch (_e) {
          ctx = null;
        }
        // If a prior failed WebGL init locked the canvas element, replace with a clean clone
        if (!ctx && this.canvas.parentNode) {
          const fresh = document.createElement('canvas');
          fresh.id = this.canvas.id;
          fresh.className = this.canvas.className;
          this.canvas.parentNode.replaceChild(fresh, this.canvas);
          this.canvas = fresh;
          try {
            ctx = this.canvas.getContext('2d');
          } catch (_e2) {
            ctx = null;
          }
        }
      }

      this._ctx2d = ctx;
      if (!this._ctx2d) {
        return;
      }

      this._resize2D();
      this._onResize = () => this._resize2D();
      window.addEventListener('resize', this._onResize);

      this._fitView2D(true);
      this._bindControls2D();
      this._startLoop2D();
    }

    _resize2D() {
      if (!this.canvas || !this._ctx2d) return;
      const w = this.canvas.clientWidth || window.innerWidth || 800;
      const h = this.canvas.clientHeight || window.innerHeight || 600;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this._width2D = w;
      this._height2D = h;
      this._dpr2D = dpr;
      this.canvas.width = Math.max(1, Math.round(w * dpr));
      this.canvas.height = Math.max(1, Math.round(h * dpr));
      this._ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    _worldToScreen2D(wx, wz) {
      const v = this._view2D;
      return {
        x: this._width2D * 0.5 + (wx - v.centerX) * v.zoom,
        y: this._height2D * 0.5 + (wz - v.centerZ) * v.zoom
      };
    }

    _screenToWorld2D(clientX, clientY) {
      const v = this._view2D;
      const rect = this.canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return {
        x: v.centerX + (sx - this._width2D * 0.5) / Math.max(1, v.zoom),
        z: v.centerZ + (sy - this._height2D * 0.5) / Math.max(1, v.zoom)
      };
    }

    _fitView2D(instant) {
      const b = this._roomBounds;
      const spanX = Math.max(2.6, (b.maxX - b.minX) + 1.4);
      const spanZ = Math.max(2.6, (b.maxZ - b.minZ) + 1.4);
      const availW = Math.max(220, this._width2D * 0.78);
      const availH = Math.max(200, this._height2D * 0.64);
      const zoom = clamp(Math.min(availW / spanX, availH / spanZ), 22, 220);

      const v = this._view2D;
      v.targetCenterX = b.centerX;
      v.targetCenterZ = b.centerZ;
      v.targetZoom = zoom;
      if (instant) {
        v.centerX = b.centerX;
        v.centerZ = b.centerZ;
        v.zoom = zoom;
      }
    }

    _pickObject2D(wx, wz, includeLaptop) {
      for (let i = this._objects2D.length - 1; i >= 0; i--) {
        const o = this._objects2D[i];
        if (!includeLaptop && o.isLaptop) continue;
        const halfW = Math.max(0.18, o.w * 0.5);
        const halfD = Math.max(0.18, o.d * 0.5);
        if (Math.abs(wx - o.cx) <= halfW && Math.abs(wz - o.cz) <= halfD) {
          return o;
        }
      }
      return null;
    }

    _resolvePlacement2D(clientX, clientY) {
      const world = this._screenToWorld2D(clientX, clientY);
      const wx = clamp(world.x, -10, 10);
      const wz = clamp(world.z, -10, 10);
      const hitObj = this._pickObject2D(wx, wz, false);
      if (hitObj) {
        return {
          position: [
            Number(wx.toFixed(3)),
            Number(hitObj.topY.toFixed(3)),
            Number(wz.toFixed(3))
          ],
          placed_on: hitObj.name || 'surface'
        };
      }
      return {
        position: [
          Number(wx.toFixed(3)),
          Number(this.floorY.toFixed(3)),
          Number(wz.toFixed(3))
        ],
        placed_on: 'floor'
      };
    }

    _bindControls2D() {
      const dom = this.canvas;
      if (!dom) return;

      dom.addEventListener('contextmenu', (e) => e.preventDefault());

      dom.addEventListener('pointerdown', (e) => {
        const v = this._view2D;
        if (this.placementMode && e.button === 0) {
          const hit = this._resolvePlacement2D(e.clientX, e.clientY);
          const yaw = Number(
            Math.atan2(this._roomBounds.centerX - hit.position[0], this._roomBounds.centerZ - hit.position[2]).toFixed(3)
          );
          this.setLaptopPose(hit.position, yaw);
          this.setPlacementMode(false);
          this.onPlaceLaptop({
            position: hit.position,
            yaw: yaw,
            placed_on: hit.placed_on
          });
          return;
        }

        v.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

        if (v.pointers.size === 2) {
          const pts = Array.from(v.pointers.values());
          v.pinchStartDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          v.pinchStartZoom = v.targetZoom;
          v.dragging = false;
        } else if (v.pointers.size === 1) {
          v.dragging = true;
          v.lastX = e.clientX;
          v.lastY = e.clientY;
          v.downX = e.clientX;
          v.downY = e.clientY;
        }

        if (dom.setPointerCapture) {
          try { dom.setPointerCapture(e.pointerId); } catch (_e) {}
        }
      });

      dom.addEventListener('pointermove', (e) => {
        const v = this._view2D;

        if (this.placementMode) {
          const hit = this._resolvePlacement2D(e.clientX, e.clientY);
          this._hoverWorld2D = {
            x: hit.position[0],
            z: hit.position[2],
            topY: hit.position[1],
            placed_on: hit.placed_on
          };
          return;
        }

        if (v.pointers.has(e.pointerId)) {
          v.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }

        if (v.pointers.size === 2 && v.pinchStartDist > 4) {
          const pts = Array.from(v.pointers.values());
          const curDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          const scale = curDist / v.pinchStartDist;
          if (this.cameraMode !== 'free') {
            this.cameraMode = 'free';
            this.onCameraModeChange('free');
          }
          v.targetZoom = clamp(v.pinchStartZoom * scale, 18, 360);
          return;
        }

        if (!v.dragging) return;
        const dx = e.clientX - v.lastX;
        const dy = e.clientY - v.lastY;
        v.lastX = e.clientX;
        v.lastY = e.clientY;

        if (Math.abs(dx) + Math.abs(dy) > 0 && this.cameraMode !== 'free') {
          this.cameraMode = 'free';
          this.onCameraModeChange('free');
        }

        v.targetCenterX -= dx / Math.max(1, v.zoom);
        v.targetCenterZ -= dy / Math.max(1, v.zoom);
      });

      const endPointer = (e) => {
        const v = this._view2D;
        const wasDragging = v.dragging;
        v.pointers.delete(e.pointerId);
        if (v.pointers.size < 2) {
          v.pinchStartDist = 0;
        }
        if (v.pointers.size === 0) {
          v.dragging = false;
        }
        if (wasDragging && v.pointers.size === 0 && e.button === 0 && !this.placementMode) {
          const moveDist = Math.hypot((e.clientX || 0) - v.downX, (e.clientY || 0) - v.downY);
          if (moveDist < 6) {
            const w = this._screenToWorld2D(e.clientX, e.clientY);
            const hit = this._pickObject2D(w.x, w.z, false);
            if (hit && hit.raw) {
              this.onObjectClick(hit.raw);
            }
          }
        }
      };

      dom.addEventListener('pointerup', endPointer);
      dom.addEventListener('pointercancel', endPointer);

      dom.addEventListener('wheel', (e) => {
        e.preventDefault();
        const v = this._view2D;
        if (this.cameraMode !== 'free') {
          this.cameraMode = 'free';
          this.onCameraModeChange('free');
        }
        const before = this._screenToWorld2D(e.clientX, e.clientY);
        const factor = e.deltaY > 0 ? 0.88 : 1.14;
        const nextZoom = clamp(v.targetZoom * factor, 18, 360);
        v.targetZoom = nextZoom;
        v.zoom = v.zoom + (nextZoom - v.zoom) * 0.55;
        const after = this._screenToWorld2D(e.clientX, e.clientY);
        v.targetCenterX += before.x - after.x;
        v.targetCenterZ += before.z - after.z;
      }, { passive: false });
    }

    _startLoop2D() {
      let lastNow = performance.now();
      const tick = (now) => {
        this._rafId = requestAnimationFrame(tick);
        const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
        lastNow = now;
        this._lastDt2D = dt;
        this._elapsed += dt;

        this._updateAvatarKinematics(dt);
        this._laptopOpenCurrent += (this._laptopOpenTarget - this._laptopOpenCurrent) * Math.min(1, dt * 6.5);
        this._updateCamera2D(dt);
        this._renderFallback2D();
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _updateCamera2D(dt) {
      const v = this._view2D;
      if (this.cameraMode === 'follow') {
        v.targetCenterX = this._avatarPos.x;
        v.targetCenterZ = this._avatarPos.z;
        v.targetZoom = clamp(Math.min(this._width2D, this._height2D) * 0.22, 85, 165);
      } else if (this.cameraMode === 'laptop') {
        v.targetCenterX = this._laptopPose.position[0];
        v.targetCenterZ = this._laptopPose.position[2];
        v.targetZoom = clamp(Math.min(this._width2D, this._height2D) * 0.34, 130, 240);
      }

      const smooth = Math.min(1, dt * 8.5);
      v.centerX += (v.targetCenterX - v.centerX) * smooth;
      v.centerZ += (v.targetCenterZ - v.centerZ) * smooth;
      v.zoom += (v.targetZoom - v.zoom) * smooth;
    }

    _renderFallback2D() {
      const ctx = this._ctx2d;
      if (!ctx) return;

      const W = this._width2D;
      const H = this._height2D;
      const v = this._view2D;
      const t = this._elapsed;

      // 1. Deep sci-fi radial background
      const bg = ctx.createRadialGradient(W * 0.5, H * 0.45, 20, W * 0.5, H * 0.5, Math.max(W, H) * 0.72);
      bg.addColorStop(0, '#0a1630');
      bg.addColorStop(1, '#040814');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      // 2. World-aligned 1m tactical coordinate grid
      const minWX = Math.floor(v.centerX - (W * 0.5) / v.zoom) - 1;
      const maxWX = Math.ceil(v.centerX + (W * 0.5) / v.zoom) + 1;
      const minWZ = Math.floor(v.centerZ - (H * 0.5) / v.zoom) - 1;
      const maxWZ = Math.ceil(v.centerZ + (H * 0.5) / v.zoom) + 1;

      ctx.lineWidth = 1;
      for (let gx = minWX; gx <= maxWX; gx++) {
        const sx = W * 0.5 + (gx - v.centerX) * v.zoom;
        ctx.strokeStyle = gx === 0 ? 'rgba(0, 240, 255, 0.22)' : 'rgba(0, 240, 255, 0.075)';
        ctx.beginPath();
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, H);
        ctx.stroke();
      }
      for (let gz = minWZ; gz <= maxWZ; gz++) {
        const sy = H * 0.5 + (gz - v.centerZ) * v.zoom;
        ctx.strokeStyle = gz === 0 ? 'rgba(0, 240, 255, 0.22)' : 'rgba(0, 240, 255, 0.075)';
        ctx.beginPath();
        ctx.moveTo(0, sy);
        ctx.lineTo(W, sy);
        ctx.stroke();
      }

      // 2b. Architectural Room Footprint & Walls (2D Tactical Map)
      const mode2D = this.renderMode || 'architectural';
      const b2d = this._roomBounds;
      if (mode2D !== 'points') {
        const tlRoom = this._worldToScreen2D(b2d.minX, b2d.minZ);
        const brRoom = this._worldToScreen2D(b2d.maxX, b2d.maxZ);
        const rw = Math.max(8, brRoom.x - tlRoom.x);
        const rh = Math.max(8, brRoom.y - tlRoom.y);
        ctx.save();
        ctx.fillStyle = mode2D === 'architectural'
          ? 'rgba(13, 27, 52, 0.78)'
          : 'rgba(13, 27, 52, 0.50)';
        ctx.fillRect(tlRoom.x, tlRoom.y, rw, rh);
        ctx.restore();
      }

      if (Array.isArray(this._walls2D) && this._walls2D.length > 0) {
        ctx.save();
        ctx.lineCap = 'round';
        // Outer cyan wall glow
        ctx.strokeStyle = mode2D === 'points'
          ? 'rgba(0, 240, 255, 0.25)'
          : 'rgba(0, 240, 255, 0.34)';
        ctx.lineWidth = mode2D === 'points' ? 2 : 7;
        for (let i = 0; i < this._walls2D.length; i++) {
          const wl = this._walls2D[i];
          const p1 = this._worldToScreen2D(wl.x1, wl.z1);
          const p2 = this._worldToScreen2D(wl.x2, wl.z2);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
        }
        // Crisp architectural wall core stroke
        ctx.strokeStyle = mode2D === 'points'
          ? 'rgba(56, 189, 248, 0.45)'
          : '#00f0ff';
        ctx.lineWidth = mode2D === 'points' ? 1.2 : 2.6;
        for (let i = 0; i < this._walls2D.length; i++) {
          const wl = this._walls2D[i];
          const p1 = this._worldToScreen2D(wl.x1, wl.z1);
          const p2 = this._worldToScreen2D(wl.x2, wl.z2);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3. 2D Occupancy Grid overlay when toggled
      if (this.gridVisible && this._occ2D && this._occ2D.canvas) {
        const o = this._occ2D;
        const tl = this._worldToScreen2D(o.originX, o.originZ);
        const drawW = o.worldW * v.zoom;
        const drawH = o.worldH * v.zoom;
        ctx.save();
        ctx.imageSmoothingEnabled = false;
        ctx.globalAlpha = 0.88;
        ctx.drawImage(o.canvas, tl.x, tl.y, drawW, drawH);
        ctx.restore();
      }

      // 4. Colored 3D Room Point Cloud (top-down X/Z projection, scaled by renderMode)
      if (this._points2D && this._points2D.count > 0) {
        const pts = this._points2D;
        const ptAlpha = mode2D === 'architectural' ? 0.16 : (mode2D === 'hybrid' ? 0.55 : 0.95);
        const ptFactor = mode2D === 'architectural' ? 0.024 : (mode2D === 'hybrid' ? 0.034 : 0.044);
        const ptSize = clamp(v.zoom * ptFactor, 1.3, 5.5);
        const halfPt = ptSize * 0.5;
        const xs = pts.x;
        const zs = pts.z;
        const cols = pts.colors;
        const n = pts.count;

        ctx.save();
        ctx.globalAlpha = ptAlpha;
        for (let i = 0; i < n; i++) {
          const sx = W * 0.5 + (xs[i] - v.centerX) * v.zoom;
          const sy = H * 0.5 + (zs[i] - v.centerZ) * v.zoom;
          if (sx < -6 || sx > W + 6 || sy < -6 || sy > H + 6) continue;
          ctx.fillStyle = cols[i];
          ctx.fillRect(sx - halfPt, sy - halfPt, ptSize, ptSize);
        }
        ctx.restore();
      }

      // 5. Labeled Semantic Object Bounding Boxes + Stylized Top-Down Architectural Furniture
      const showFurniture2D = mode2D !== 'points';
      for (let i = 0; i < this._objects2D.length; i++) {
        const obj = this._objects2D[i];
        const isHighlighted = Boolean(this._highlightedId && obj.idLower === this._highlightedId);
        const center = this._worldToScreen2D(obj.cx, obj.cz);
        const bw = Math.max(14, obj.w * v.zoom);
        const bh = Math.max(14, obj.d * v.zoom);
        const x0 = center.x - bw * 0.5;
        const y0 = center.y - bh * 0.5;
        const strokeHex = isHighlighted ? 0xffb020 : obj.colorHex;

        ctx.save();
        if (showFurniture2D && !obj.isLaptop) {
          this._drawFurniture2D(ctx, obj, x0, y0, bw, bh, center, strokeHex, isHighlighted);
        } else {
          ctx.fillStyle = hexToRgba(strokeHex, isHighlighted ? 0.24 : 0.09);
          ctx.strokeStyle = hexToRgba(strokeHex, isHighlighted ? 1.0 : 0.78);
          ctx.lineWidth = isHighlighted ? 2.6 : 1.5;
          drawRoundedRect(ctx, x0, y0, bw, bh, 4);
          ctx.fill();
          ctx.stroke();
        }

        // Pulsing highlight ring on selected object
        if (isHighlighted) {
          const ringR = Math.max(bw, bh) * 0.58 + Math.sin(t * 5) * 4;
          ctx.strokeStyle = 'rgba(255, 176, 32, ' + (0.55 + 0.35 * Math.sin(t * 5)).toFixed(2) + ')';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(center.x, center.y, ringR, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Pill label
        const label = obj.name.slice(0, 22);
        ctx.font = '600 11px "Segoe UI", system-ui, sans-serif';
        const tw = ctx.measureText(label).width;
        const pillW = tw + 12;
        const pillH = 18;
        const px = center.x - pillW * 0.5;
        const py = center.y - bh * 0.5 - pillH - 4;
        ctx.fillStyle = 'rgba(5, 12, 26, 0.88)';
        ctx.strokeStyle = hexToRgba(strokeHex, 0.85);
        ctx.lineWidth = 1;
        drawRoundedRect(ctx, px, py, pillW, pillH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isHighlighted ? '#fef3c7' : '#e8f4ff';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, center.x, py + pillH * 0.5);
        ctx.restore();
      }

      // Highlight ring fallback when highlighted position isn't in _objects2D
      if (this._highlightPos2D && !this._highlightedId) {
        const hp = this._worldToScreen2D(this._highlightPos2D.x, this._highlightPos2D.z);
        const rad = Math.max(18, (this._highlightPos2D.radius || 0.5) * v.zoom) + Math.sin(t * 5) * 3;
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 176, 32, 0.85)';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(hp.x, hp.y, rad, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // 6. Glowing Cyan A* Path + Animated Energy Beads
      if (this._path2D && this._path2D.length >= 2) {
        const screenPts = this._path2D.map((p) => this._worldToScreen2D(p.x, p.z));
        ctx.save();
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        // Outer cyan glow
        ctx.strokeStyle = 'rgba(0, 240, 255, 0.32)';
        ctx.lineWidth = 9;
        ctx.beginPath();
        ctx.moveTo(screenPts[0].x, screenPts[0].y);
        for (let i = 1; i < screenPts.length; i++) ctx.lineTo(screenPts[i].x, screenPts[i].y);
        ctx.stroke();

        // Bright core line
        ctx.strokeStyle = '#00f0ff';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(screenPts[0].x, screenPts[0].y);
        for (let i = 1; i < screenPts.length; i++) ctx.lineTo(screenPts[i].x, screenPts[i].y);
        ctx.stroke();

        // Animated beads along path
        const segLens = [];
        let totalLen = 0;
        for (let i = 1; i < screenPts.length; i++) {
          const l = Math.hypot(screenPts[i].x - screenPts[i - 1].x, screenPts[i].y - screenPts[i - 1].y);
          segLens.push(l);
          totalLen += l;
        }
        if (totalLen > 4) {
          for (let bIdx = 0; bIdx < 5; bIdx++) {
            const frac = ((t * 0.42) + bIdx / 5) % 1;
            let dist = frac * totalLen;
            let bx = screenPts[0].x;
            let by = screenPts[0].y;
            for (let s = 0; s < segLens.length; s++) {
              if (dist <= segLens[s] || s === segLens.length - 1) {
                const segF = segLens[s] > 0 ? clamp(dist / segLens[s], 0, 1) : 0;
                bx = screenPts[s].x + (screenPts[s + 1].x - screenPts[s].x) * segF;
                by = screenPts[s].y + (screenPts[s + 1].y - screenPts[s].y) * segF;
                break;
              }
              dist -= segLens[s];
            }
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(bx, by, 3.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }

        // Goal ring
        const goal = screenPts[screenPts.length - 1];
        const goalR = 11 + 3 * Math.sin(t * 4.5);
        ctx.strokeStyle = '#00f0ff';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(goal.x, goal.y, goalR, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // 7. Virtual Laptop Icon
      if (this._laptopPose && Array.isArray(this._laptopPose.position)) {
        const lp = this._worldToScreen2D(this._laptopPose.position[0], this._laptopPose.position[2]);
        const yaw = this._laptopPose.yaw || 0;
        const lw = clamp(0.42 * v.zoom, 20, 46);
        const lh = clamp(0.28 * v.zoom, 14, 32);
        const isOpen = this._laptopOpenCurrent > 0.15;

        ctx.save();
        ctx.translate(lp.x, lp.y);
        // Align top-down icon rotation with 3D yaw (screen faces local +Z)
        ctx.rotate(-yaw);

        if (isOpen) {
          // Subtle screen glow cone toward +Z
          const glow = ctx.createRadialGradient(0, lh * 0.25, 2, 0, lh * 0.4, lw * 0.95);
          glow.addColorStop(0, 'rgba(0, 240, 255, 0.36)');
          glow.addColorStop(1, 'rgba(0, 240, 255, 0)');
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(0, lh * 0.35, lw * 0.95, 0, Math.PI * 2);
          ctx.fill();
        }

        // Laptop chassis
        ctx.fillStyle = '#142038';
        ctx.strokeStyle = isOpen ? '#00f0ff' : '#8b5cf6';
        ctx.lineWidth = 2;
        drawRoundedRect(ctx, -lw * 0.5, -lh * 0.5, lw, lh, 3);
        ctx.fill();
        ctx.stroke();

        // Screen bezel strip along rear (-Z) edge
        ctx.fillStyle = isOpen ? '#38bdf8' : '#6366f1';
        ctx.fillRect(-lw * 0.42, -lh * 0.46, lw * 0.84, Math.max(3, lh * 0.22));
        ctx.restore();

        // Laptop label
        ctx.save();
        ctx.font = '700 10px "Segoe UI", system-ui, sans-serif';
        const lapLbl = isOpen ? 'Laptop (Active)' : 'Laptop';
        const ltw = ctx.measureText(lapLbl).width;
        drawRoundedRect(ctx, lp.x - ltw * 0.5 - 6, lp.y + lh * 0.5 + 4, ltw + 12, 16, 5);
        ctx.fillStyle = 'rgba(6, 13, 28, 0.88)';
        ctx.fill();
        ctx.strokeStyle = isOpen ? 'rgba(0, 240, 255, 0.85)' : 'rgba(139, 92, 246, 0.75)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = isOpen ? '#7deeff' : '#c4b5fd';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(lapLbl, lp.x, lp.y + lh * 0.5 + 12);
        ctx.restore();
      }

      // 8. Animated Avatar Dot + Facing Wedge
      {
        const ap = this._worldToScreen2D(this._avatarPos.x, this._avatarPos.z);
        const st = this._isMovingAlongPath ? 'walking' : this.agentState;
        const targetStateHex = this._resolveAvatarColorHex(st);
        const targetStateRgb = hexToRgbObj(targetStateHex);
        const targetPersonaRgb = hexToRgbObj(this._personaColorHex);
        const colorStep = Math.min(1, (this._lastDt2D || 0.016) * 7.5);

        this._avatarRgb2D.r += (targetStateRgb.r - this._avatarRgb2D.r) * colorStep;
        this._avatarRgb2D.g += (targetStateRgb.g - this._avatarRgb2D.g) * colorStep;
        this._avatarRgb2D.b += (targetStateRgb.b - this._avatarRgb2D.b) * colorStep;
        this._personaRgb2D.r += (targetPersonaRgb.r - this._personaRgb2D.r) * colorStep;
        this._personaRgb2D.g += (targetPersonaRgb.g - this._personaRgb2D.g) * colorStep;
        this._personaRgb2D.b += (targetPersonaRgb.b - this._personaRgb2D.b) * colorStep;

        const stHex = rgbObjToHex(this._avatarRgb2D);
        const personaHex = rgbObjToHex(this._personaRgb2D);
        const stCss = hexToCss(stHex);
        // Forward direction in XZ plane is (sin(yaw), cos(yaw))
        const facingAngle = Math.atan2(Math.cos(this._avatarYaw), Math.sin(this._avatarYaw));
        const avatarR = clamp(v.zoom * 0.17, 9, 18);

        ctx.save();

        // Planning radar pulse ring
        if (st === 'planning_path') {
          const rPhase = (t * 1.6) % 1;
          ctx.strokeStyle = hexToRgba(0x38bdf8, (1 - rPhase) * 0.8);
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(ap.x, ap.y, avatarR + rPhase * avatarR * 3.4, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Inspecting amber scan cone
        if (st === 'inspecting') {
          const scanLen = avatarR * 4.2;
          const wobble = Math.sin(t * 3.5) * 0.14;
          ctx.fillStyle = 'rgba(255, 176, 32, 0.22)';
          ctx.strokeStyle = 'rgba(255, 176, 32, 0.65)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(ap.x, ap.y);
          ctx.arc(ap.x, ap.y, scanLen, facingAngle - 0.36 + wobble, facingAngle + 0.36 + wobble);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }

        // Facing directional wedge
        const wedgeLen = avatarR * 2.5;
        const wedgeGrad = ctx.createRadialGradient(ap.x, ap.y, avatarR * 0.4, ap.x, ap.y, wedgeLen);
        wedgeGrad.addColorStop(0, hexToRgba(stHex, 0.55));
        wedgeGrad.addColorStop(1, hexToRgba(stHex, 0.0));
        ctx.fillStyle = wedgeGrad;
        ctx.beginPath();
        ctx.moveTo(ap.x, ap.y);
        ctx.arc(ap.x, ap.y, wedgeLen, facingAngle - 0.5, facingAngle + 0.5);
        ctx.closePath();
        ctx.fill();

        // Vocal pulse ring while talking
        if (this.mouthAmplitude > 0.05 || st === 'talking') {
          const boost = Math.max(this.mouthAmplitude, 0.2);
          ctx.strokeStyle = hexToRgba(0xf472b6, 0.65);
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(ap.x, ap.y, avatarR + 5 + boost * 10, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Ground telemetry halo ring (tinted by active persona color)
        ctx.strokeStyle = hexToRgba(personaHex, 0.78);
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.arc(ap.x, ap.y, avatarR + 4 + Math.sin(t * 3) * 1.4, 0, Math.PI * 2);
        ctx.stroke();

        // Core avatar dot
        ctx.fillStyle = '#09152a';
        ctx.strokeStyle = stCss;
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.arc(ap.x, ap.y, avatarR, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Glowing inner core
        ctx.fillStyle = stCss;
        ctx.beginPath();
        ctx.arc(ap.x, ap.y, avatarR * 0.46, 0, Math.PI * 2);
        ctx.fill();

        // Crisp nose pip showing exact facing direction
        const noseX = ap.x + Math.cos(facingAngle) * (avatarR * 0.92);
        const noseY = ap.y + Math.sin(facingAngle) * (avatarR * 0.92);
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(noseX, noseY, 3, 0, Math.PI * 2);
        ctx.fill();

        // Persona Nameplate Pill above avatar in 2D Tactical Map
        const personaName = String(this.personaLabel || 'ROOMTWIN SWARM').toUpperCase().slice(0, 22);
        ctx.font = '700 10px "Segoe UI", system-ui, sans-serif';
        const ptw = ctx.measureText(personaName).width;
        const ppW = ptw + 20;
        const ppH = 18;
        const ppx = ap.x - ppW * 0.5;
        const ppy = ap.y - avatarR - ppH - 9;
        drawRoundedRect(ctx, ppx, ppy, ppW, ppH, 9);
        ctx.fillStyle = 'rgba(5, 13, 30, 0.90)';
        ctx.fill();
        ctx.strokeStyle = hexToCss(personaHex);
        ctx.lineWidth = 1.4;
        ctx.stroke();

        ctx.fillStyle = hexToCss(personaHex);
        ctx.beginPath();
        ctx.arc(ppx + 8, ppy + ppH * 0.5, 3, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#f0faff';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(personaName, ap.x + 4, ppy + ppH * 0.5);

        ctx.restore();
      }

      // 9. Placement Mode Ghost Preview
      if (this.placementMode && this._hoverWorld2D) {
        const hp = this._worldToScreen2D(this._hoverWorld2D.x, this._hoverWorld2D.z);
        ctx.save();
        ctx.strokeStyle = '#00f0ff';
        ctx.fillStyle = 'rgba(0, 240, 255, 0.18)';
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 2;
        ctx.strokeRect(hp.x - 16, hp.y - 11, 32, 22);
        ctx.fillRect(hp.x - 16, hp.y - 11, 32, 22);
        ctx.setLineDash([]);

        ctx.font = '600 11px monospace';
        ctx.fillStyle = '#cffafe';
        ctx.textAlign = 'center';
        ctx.fillText('Place on ' + this._hoverWorld2D.placed_on, hp.x, hp.y - 18);
        ctx.restore();
      }

      // 10. Subtle Corner Tactical Badge & 1m Scale Bar
      ctx.save();
      const scalePx = clamp(v.zoom, 24, 180);
      const scaleMeters = scalePx >= v.zoom ? 1 : (scalePx / v.zoom);
      const sx = 14;
      const sy = H - 18;
      ctx.strokeStyle = 'rgba(0, 240, 255, 0.65)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sx, sy - 4);
      ctx.lineTo(sx, sy);
      ctx.lineTo(sx + scalePx, sy);
      ctx.lineTo(sx + scalePx, sy - 4);
      ctx.stroke();

      ctx.font = '600 10px monospace';
      ctx.fillStyle = 'rgba(146, 171, 200, 0.85)';
      ctx.textAlign = 'left';
      const modeTag = (this.renderMode || 'architectural').toUpperCase();
      ctx.fillText(scaleMeters.toFixed(scaleMeters === 1 ? 0 : 1) + 'm  •  2D ' + modeTag, sx, sy - 9);
      ctx.restore();
    }

    _drawFurniture2D(ctx, obj, x0, y0, bw, bh, center, strokeHex, isHighlighted) {
      const cat = obj.category || 'room_object';
      const bodyFill = isHighlighted ? 'rgba(255, 176, 32, 0.28)' : 'rgba(22, 38, 66, 0.88)';
      const edgeStroke = hexToRgba(strokeHex, isHighlighted ? 1.0 : 0.88);
      ctx.lineWidth = isHighlighted ? 2.4 : 1.6;

      if (cat === 'plant') {
        const rad = Math.max(8, Math.min(bw, bh) * 0.46);
        ctx.fillStyle = isHighlighted ? 'rgba(255, 176, 32, 0.28)' : 'rgba(16, 128, 86, 0.72)';
        ctx.strokeStyle = isHighlighted ? '#ffb020' : '#34d399';
        ctx.beginPath();
        ctx.arc(center.x, center.y, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = 'rgba(52, 211, 153, 0.55)';
        ctx.beginPath();
        ctx.arc(center.x, center.y, rad * 0.48, 0, Math.PI * 2);
        ctx.fill();
        return;
      }

      if (cat === 'lamp') {
        const rad = Math.max(7, Math.min(bw, bh) * 0.42);
        const halo = ctx.createRadialGradient(center.x, center.y, 1, center.x, center.y, rad * 2.1);
        halo.addColorStop(0, 'rgba(255, 196, 80, 0.55)');
        halo.addColorStop(1, 'rgba(255, 196, 80, 0)');
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(center.x, center.y, rad * 2.1, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#fbbf24';
        ctx.strokeStyle = edgeStroke;
        ctx.beginPath();
        ctx.arc(center.x, center.y, rad * 0.65, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        return;
      }

      if (cat === 'chair') {
        const rad = Math.max(8, Math.min(bw, bh) * 0.44);
        ctx.fillStyle = bodyFill;
        ctx.strokeStyle = edgeStroke;
        drawRoundedRect(ctx, center.x - rad, center.y - rad, rad * 2, rad * 2, rad * 0.45);
        ctx.fill();
        ctx.stroke();
        ctx.strokeStyle = hexToRgba(strokeHex, 0.55);
        ctx.beginPath();
        ctx.arc(center.x, center.y, rad * 0.55, 0, Math.PI * 2);
        ctx.stroke();
        return;
      }

      // Solid architectural footprint for desk, couch, bed, tv, shelf, room_object
      ctx.fillStyle = bodyFill;
      ctx.strokeStyle = edgeStroke;
      drawRoundedRect(ctx, x0, y0, bw, bh, 4);
      ctx.fill();
      ctx.stroke();

      if (cat === 'couch') {
        const div = bw >= bh ? 3 : 2;
        ctx.strokeStyle = hexToRgba(strokeHex, 0.5);
        ctx.lineWidth = 1;
        if (bw >= bh) {
          for (let c = 1; c < div; c++) {
            const lx = x0 + (bw * c) / div;
            ctx.beginPath();
            ctx.moveTo(lx, y0 + 3);
            ctx.lineTo(lx, y0 + bh - 3);
            ctx.stroke();
          }
        } else {
          for (let c = 1; c < div; c++) {
            const ly = y0 + (bh * c) / div;
            ctx.beginPath();
            ctx.moveTo(x0 + 3, ly);
            ctx.lineTo(x0 + bw - 3, ly);
            ctx.stroke();
          }
        }
      } else if (cat === 'bed') {
        ctx.fillStyle = 'rgba(148, 197, 255, 0.25)';
        ctx.strokeStyle = hexToRgba(strokeHex, 0.55);
        ctx.lineWidth = 1;
        const pw = bw * 0.36;
        const ph = Math.max(6, bh * 0.22);
        ctx.fillRect(x0 + bw * 0.1, y0 + 4, pw, ph);
        ctx.strokeRect(x0 + bw * 0.1, y0 + 4, pw, ph);
        ctx.fillRect(x0 + bw * 0.54, y0 + 4, pw, ph);
        ctx.strokeRect(x0 + bw * 0.54, y0 + 4, pw, ph);
      } else if (cat === 'tv') {
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        if (bw >= bh) {
          ctx.moveTo(x0 + bw * 0.1, center.y);
          ctx.lineTo(x0 + bw * 0.9, center.y);
        } else {
          ctx.moveTo(center.x, y0 + bh * 0.1);
          ctx.lineTo(center.x, y0 + bh * 0.9);
        }
        ctx.stroke();
      } else if (cat === 'shelf') {
        ctx.strokeStyle = hexToRgba(strokeHex, 0.45);
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 3, y0 + 3, Math.max(2, bw - 6), Math.max(2, bh - 6));
      }
    }

    // ---- Shared Scene Data Parsers ----

    _parsePointCloudPayload(payload) {
      if (!payload) return null;

      let flatPos = null;
      let flatCol = null;

      if (Array.isArray(payload.positions) && payload.positions.length > 0) {
        if (Array.isArray(payload.positions[0])) {
          const n = payload.positions.length;
          flatPos = new Float32Array(n * 3);
          for (let i = 0; i < n; i++) {
            const p = payload.positions[i];
            flatPos[i * 3] = Number(p[0]) || 0;
            flatPos[i * 3 + 1] = Number(p[1]) || 0;
            flatPos[i * 3 + 2] = Number(p[2]) || 0;
          }
        } else {
          flatPos = Float32Array.from(payload.positions);
        }

        if (Array.isArray(payload.colors) && payload.colors.length > 0) {
          if (Array.isArray(payload.colors[0])) {
            const n = payload.colors.length;
            flatCol = new Float32Array(n * 3);
            for (let i = 0; i < n; i++) {
              const c = payload.colors[i];
              flatCol[i * 3] = Number(c[0]) || 0;
              flatCol[i * 3 + 1] = Number(c[1]) || 0;
              flatCol[i * 3 + 2] = Number(c[2]) || 0;
            }
          } else {
            flatCol = Float32Array.from(payload.colors);
          }
        }
      } else if (Array.isArray(payload.points) && payload.points.length > 0) {
        const n = payload.points.length;
        flatPos = new Float32Array(n * 3);
        flatCol = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) {
          const pt = payload.points[i];
          flatPos[i * 3] = Number(pt[0]) || 0;
          flatPos[i * 3 + 1] = Number(pt[1]) || 0;
          flatPos[i * 3 + 2] = Number(pt[2]) || 0;
          flatCol[i * 3] = pt.length >= 6 ? Number(pt[3]) : 0.4;
          flatCol[i * 3 + 1] = pt.length >= 6 ? Number(pt[4]) : 0.78;
          flatCol[i * 3 + 2] = pt.length >= 6 ? Number(pt[5]) : 0.95;
        }
      }

      if (!flatPos || flatPos.length < 3) return null;

      const count = Math.floor(flatPos.length / 3);
      if (!flatCol || flatCol.length < count * 3) {
        flatCol = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) {
          flatCol[i * 3] = 0.25;
          flatCol[i * 3 + 1] = 0.8;
          flatCol[i * 3 + 2] = 0.95;
        }
      } else {
        let maxC = 0;
        for (let i = 0; i < Math.min(flatCol.length, 600); i++) {
          if (flatCol[i] > maxC) maxC = flatCol[i];
        }
        if (maxC > 1.5) {
          for (let i = 0; i < flatCol.length; i++) {
            flatCol[i] = flatCol[i] / 255.0;
          }
        }
      }

      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity, maxY = -Infinity;
      for (let i = 0; i < count; i++) {
        const x = flatPos[i * 3];
        const y = flatPos[i * 3 + 1];
        const z = flatPos[i * 3 + 2];
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
        if (y > maxY) maxY = y;
      }
      if (Number.isFinite(minX)) {
        this._roomBounds = {
          minX,
          maxX,
          minZ,
          maxZ,
          maxY: Number.isFinite(maxY) ? maxY : 2.6,
          centerX: (minX + maxX) * 0.5,
          centerZ: (minZ + maxZ) * 0.5
        };
      }

      return { count, flatPos, flatCol };
    }

    _resolveFurnitureCategory(obj) {
      const raw = [
        obj && obj.furniture_type,
        obj && obj.label,
        obj && obj.name,
        obj && obj.id
      ]
        .filter(Boolean)
        .map((s) => String(s).toLowerCase().replace(/[\s-]+/g, '_'))
        .join(' ');

      if (/\b(coffee_table|side_table|desk_or_table|desk|table|workstation)\b/.test(raw) || raw.includes('desk') || raw.includes('table')) {
        return 'desk';
      }
      if (/\b(gaming_chair|office_chair|chair|stool|armchair)\b/.test(raw) || raw.includes('chair')) {
        return 'chair';
      }
      if (/\b(couch|sofa|seating|loveseat|sectional)\b/.test(raw) || raw.includes('couch') || raw.includes('sofa') || raw.includes('seating')) {
        return 'couch';
      }
      if (/\b(bed|mattress)\b/.test(raw) || raw.includes('bed')) {
        return 'bed';
      }
      if (/\b(tv_console|television|tv|monitor|screen|display|media_console)\b/.test(raw) || raw.includes('tv_console') || raw.includes('monitor')) {
        return 'tv';
      }
      if (/\b(bookshelf|tall_shelf|shelf|bookcase|cabinet|dresser|wardrobe|storage)\b/.test(raw) || raw.includes('shelf') || raw.includes('cabinet') || raw.includes('dresser')) {
        return 'shelf';
      }
      if (/\b(potted_plant|plant|fern|tree)\b/.test(raw) || raw.includes('plant')) {
        return 'plant';
      }
      if (/\b(floor_lamp|lamp|light_stand)\b/.test(raw) || raw.includes('lamp')) {
        return 'lamp';
      }
      return 'room_object';
    }

    _applyBoundsFromSceneData(bounds) {
      if (!bounds || typeof bounds !== 'object') return false;
      let minX, maxX, minZ, maxZ, maxY;
      if (Array.isArray(bounds.min) && bounds.min.length >= 3 && Array.isArray(bounds.max) && bounds.max.length >= 3) {
        minX = Number(bounds.min[0]);
        minZ = Number(bounds.min[2]);
        maxX = Number(bounds.max[0]);
        maxY = Number(bounds.max[1]);
        maxZ = Number(bounds.max[2]);
      } else {
        minX = Number(bounds.minX !== undefined ? bounds.minX : bounds.min_x);
        maxX = Number(bounds.maxX !== undefined ? bounds.maxX : bounds.max_x);
        minZ = Number(bounds.minZ !== undefined ? bounds.minZ : bounds.min_z);
        maxZ = Number(bounds.maxZ !== undefined ? bounds.maxZ : bounds.max_z);
        maxY = Number(bounds.maxY !== undefined ? bounds.maxY : (bounds.max_y !== undefined ? bounds.max_y : this.floorY + 2.5));
      }
      if (!Number.isFinite(minX) || !Number.isFinite(maxX) || !Number.isFinite(minZ) || !Number.isFinite(maxZ)) {
        return false;
      }
      if (maxX - minX < 1.2) {
        const cx = (minX + maxX) * 0.5;
        minX = cx - 1.5;
        maxX = cx + 1.5;
      }
      if (maxZ - minZ < 1.2) {
        const cz = (minZ + maxZ) * 0.5;
        minZ = cz - 1.5;
        maxZ = cz + 1.5;
      }
      this._roomBounds = {
        minX,
        maxX,
        minZ,
        maxZ,
        maxY: Number.isFinite(maxY) ? maxY : (this.floorY + 2.5),
        centerX: (minX + maxX) * 0.5,
        centerZ: (minZ + maxZ) * 0.5
      };
      return true;
    }

    _parseWalls(sceneData) {
      const rawWalls =
        (Array.isArray(sceneData && sceneData.walls) && sceneData.walls) ||
        (sceneData && sceneData.scene && Array.isArray(sceneData.scene.walls) && sceneData.scene.walls) ||
        (sceneData && sceneData.objects && Array.isArray(sceneData.objects.walls) && sceneData.objects.walls) ||
        [];

      const defaultH = clamp((this._roomBounds.maxY - this.floorY) || 2.45, 2.2, 3.0);
      const parsed = [];

      for (let i = 0; i < rawWalls.length; i++) {
        const w = rawWalls[i];
        if (!w || !Array.isArray(w.start) || !Array.isArray(w.end)) continue;
        if (w.start.length < 2 || w.end.length < 2) continue;
        const x1 = Number(w.start[0]);
        const z1 = Number(w.start[w.start.length === 3 ? 2 : 1]);
        const x2 = Number(w.end[0]);
        const z2 = Number(w.end[w.end.length === 3 ? 2 : 1]);
        if (!Number.isFinite(x1) || !Number.isFinite(z1) || !Number.isFinite(x2) || !Number.isFinite(z2)) continue;
        if (Math.hypot(x2 - x1, z2 - z1) < 0.15) continue;
        const h = Number.isFinite(Number(w.height)) ? clamp(Number(w.height), 1.2, 4.2) : defaultH;
        parsed.push({
          id: String(w.id || ('wall_' + i)),
          x1,
          z1,
          x2,
          z2,
          height: h
        });
      }

      if (parsed.length > 0) {
        if (!sceneData || !sceneData.bounds) {
          let wMinX = Infinity, wMaxX = -Infinity, wMinZ = Infinity, wMaxZ = -Infinity, wMaxH = 2.45;
          for (let i = 0; i < parsed.length; i++) {
            const p = parsed[i];
            wMinX = Math.min(wMinX, p.x1, p.x2);
            wMaxX = Math.max(wMaxX, p.x1, p.x2);
            wMinZ = Math.min(wMinZ, p.z1, p.z2);
            wMaxZ = Math.max(wMaxZ, p.z1, p.z2);
            wMaxH = Math.max(wMaxH, p.height);
          }
          if (Number.isFinite(wMinX) && (wMaxX - wMinX) >= 1.0 && (wMaxZ - wMinZ) >= 1.0) {
            this._roomBounds = {
              minX: wMinX,
              maxX: wMaxX,
              minZ: wMinZ,
              maxZ: wMaxZ,
              maxY: this.floorY + wMaxH,
              centerX: (wMinX + wMaxX) * 0.5,
              centerZ: (wMinZ + wMaxZ) * 0.5
            };
          }
        }
        return parsed;
      }

      // Infer clean subtle 4-wall perimeter from room bounds
      const b = this._roomBounds;
      return [
        { id: 'wall_north', x1: b.minX, z1: b.minZ, x2: b.maxX, z2: b.minZ, height: defaultH },
        { id: 'wall_east', x1: b.maxX, z1: b.minZ, x2: b.maxX, z2: b.maxZ, height: defaultH },
        { id: 'wall_south', x1: b.maxX, z1: b.maxZ, x2: b.minX, z2: b.maxZ, height: defaultH },
        { id: 'wall_west', x1: b.minX, z1: b.maxZ, x2: b.minX, z2: b.minZ, height: defaultH }
      ];
    }

    _parseObjectDescriptor(obj, idx) {
      const palette = [0x00f0ff, 0x8b5cf6, 0x38bdf8, 0x10b981, 0x60a5fa];
      const name = obj.name || obj.label || obj.id || ('object_' + idx);
      const id = String(obj.id || name);

      let w = 0.6, h = 0.6, d = 0.6;
      if (Array.isArray(obj.dimensions) && obj.dimensions.length >= 3) {
        w = Math.max(0.12, Number(obj.dimensions[0]) || 0.6);
        h = Math.max(0.08, Number(obj.dimensions[1]) || 0.6);
        d = Math.max(0.12, Number(obj.dimensions[2]) || 0.6);
      } else if (obj.dimensions && typeof obj.dimensions === 'object') {
        w = Math.max(0.12, Number(obj.dimensions.width || obj.dimensions.w || obj.dimensions.x) || 0.6);
        h = Math.max(0.08, Number(obj.dimensions.height || obj.dimensions.h || obj.dimensions.y) || 0.6);
        d = Math.max(0.12, Number(obj.dimensions.depth || obj.dimensions.d || obj.dimensions.z) || 0.6);
      } else if (Array.isArray(obj.bbox_min) && Array.isArray(obj.bbox_max)) {
        w = Math.max(0.12, Math.abs(obj.bbox_max[0] - obj.bbox_min[0]));
        h = Math.max(0.08, Math.abs(obj.bbox_max[1] - obj.bbox_min[1]));
        d = Math.max(0.12, Math.abs(obj.bbox_max[2] - obj.bbox_min[2]));
      }

      let cx = 0, cy = this.floorY + h * 0.5, cz = 0;
      if (Array.isArray(obj.position) && obj.position.length >= 3) {
        cx = Number(obj.position[0]) || 0;
        cy = Number(obj.position[1]);
        cz = Number(obj.position[2]) || 0;
        if (!Number.isFinite(cy) || (cy <= this.floorY + 0.02 && h > 0.25)) {
          cy = this.floorY + h * 0.5;
        }
      } else if (Array.isArray(obj.bbox_min) && Array.isArray(obj.bbox_max)) {
        cx = (obj.bbox_min[0] + obj.bbox_max[0]) * 0.5;
        cy = (obj.bbox_min[1] + obj.bbox_max[1]) * 0.5;
        cz = (obj.bbox_min[2] + obj.bbox_max[2]) * 0.5;
      }

      const baseY = (Array.isArray(obj.bbox_min) && obj.bbox_min.length >= 2 && Number.isFinite(Number(obj.bbox_min[1])))
        ? Number(obj.bbox_min[1])
        : (cy - h * 0.5);

      const idLow = id.toLowerCase();
      const nameLow = String(name).toLowerCase();
      const labelLow = String(obj.label || name).toLowerCase();
      const isLaptop =
        idLow === 'obj_virtual_laptop' ||
        idLow === 'obj_laptop' ||
        nameLow.includes('laptop') ||
        labelLow.includes('laptop');

      const category = isLaptop ? 'laptop' : this._resolveFurnitureCategory(obj);
      const fallbackColor = palette[idx % palette.length];
      const defaultColor = isLaptop
        ? 0x8b5cf6
        : parseColorHex(obj.color, fallbackColor);

      return {
        id,
        idLower: idLow,
        name: String(name),
        nameLower: nameLow,
        labelLower: labelLow,
        furnitureType: String(obj.furniture_type || obj.label || name).toLowerCase(),
        category,
        w,
        h,
        d,
        cx,
        cy,
        cz,
        baseY,
        topY: Math.max(cy + h * 0.5, baseY + h),
        isLaptop,
        colorHex: defaultColor,
        raw: obj
      };
    }

    _createOccupancyCanvas(occ) {
      const grid = occ && occ.grid;
      if (!Array.isArray(grid) || grid.length === 0 || !Array.isArray(grid[0])) return null;

      const rows = grid.length;
      const cols = grid[0].length;
      const res = Number(occ.resolution) || 0.1;
      const originX = Number(occ.origin_x) || -(cols * res * 0.5);
      const originZ = Number(occ.origin_z) || -(rows * res * 0.5);

      const cellPx = 8;
      const canvas = document.createElement('canvas');
      canvas.width = cols * cellPx;
      canvas.height = rows * cellPx;
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      for (let r = 0; r < rows; r++) {
        const rowArr = grid[r];
        for (let c = 0; c < cols; c++) {
          const val = rowArr[c];
          ctx.fillStyle = (val === 1 || val === true)
            ? 'rgba(255, 59, 107, 0.50)'
            : 'rgba(16, 185, 129, 0.18)';
          ctx.fillRect(c * cellPx, r * cellPx, cellPx - 1, cellPx - 1);
        }
      }

      return {
        canvas,
        originX,
        originZ,
        worldW: cols * res,
        worldH: rows * res
      };
    }

    // ---- Public Scene API (Identical for 3D WebGL and 2D Tactical Map) ----

    setPlacementMode(enabled) {
      this.placementMode = Boolean(enabled);
      this._hoverWorld2D = null;
      if (this.webglAvailable && this._placementGhost) {
        this._placementGhost.visible = false;
      }
      if (document.body) {
        document.body.classList.toggle('placing-laptop', this.placementMode);
      }
    }

    setGridOverlayVisible(visible) {
      this.gridVisible = Boolean(visible);
      if (this.webglAvailable && this.gridOverlayGroup) {
        this.gridOverlayGroup.visible = this.gridVisible;
      }
    }

    setCameraMode(mode) {
      const valid = ['free', 'follow', 'overview', 'laptop'];
      if (valid.indexOf(mode) === -1) return;
      this.cameraMode = mode;
      this.onCameraModeChange(mode);

      if (!this.webglAvailable) {
        if (mode === 'overview') {
          this._fitView2D(false);
        } else if (mode === 'laptop') {
          this._view2D.targetCenterX = this._laptopPose.position[0];
          this._view2D.targetCenterZ = this._laptopPose.position[2];
          this._view2D.targetZoom = clamp(Math.min(this._width2D, this._height2D) * 0.34, 130, 240);
        } else if (mode === 'follow') {
          this._view2D.targetCenterX = this._avatarPos.x;
          this._view2D.targetCenterZ = this._avatarPos.z;
          this._view2D.targetZoom = clamp(Math.min(this._width2D, this._height2D) * 0.22, 85, 165);
        }
        return;
      }

      if (mode === 'overview') {
        const b = this._roomBounds;
        const span = Math.max(b.maxX - b.minX, b.maxZ - b.minZ, 4.5);
        this._orbit.desiredTarget.set(b.centerX, this.floorY + 0.4, b.centerZ);
        this._orbit.desiredTheta = 0.65;
        this._orbit.desiredPhi = 0.68;
        this._orbit.desiredRadius = clamp(span * 1.18, 5.2, 12.0);
      } else if (mode === 'laptop') {
        this._aimCameraAtLaptop();
      }
    }

    _aimCameraAtLaptop() {
      if (!this.webglAvailable || !this.laptopGroup) return;
      const lp = this.laptopGroup.position;
      const yaw = this.laptopGroup.rotation.y;
      this._orbit.desiredTarget.set(lp.x, lp.y + 0.14, lp.z);
      this._orbit.desiredTheta = yaw;
      this._orbit.desiredPhi = 1.32;
      this._orbit.desiredRadius = 0.66;
    }

    _resolveAvatarColorHex(state) {
      const norm = String(state || this.agentState || 'idle').toLowerCase();
      if (norm === 'idle') {
        return this._personaColorHex;
      }
      return STATE_COLORS[norm] !== undefined ? STATE_COLORS[norm] : this._personaColorHex;
    }

    setRenderMode(mode) {
      const norm = String(mode || '').toLowerCase().trim();
      const valid = ['architectural', 'hybrid', 'points'];
      if (valid.indexOf(norm) === -1) return this.renderMode;
      this.renderMode = norm;
      this._applyRenderMode();
      return this.renderMode;
    }

    _applyRenderMode() {
      if (!this.webglAvailable) return;
      const mode = this.renderMode || 'architectural';

      // 1. Point cloud density & visibility
      if (this._pointCloudMat) {
        if (mode === 'architectural') {
          this._pointCloudMat.opacity = 0.16;
          this._pointCloudMat.size = 0.022;
          this._pointCloudMat.depthWrite = false;
        } else if (mode === 'hybrid') {
          this._pointCloudMat.opacity = 0.55;
          this._pointCloudMat.size = 0.032;
          this._pointCloudMat.depthWrite = true;
        } else {
          this._pointCloudMat.opacity = 0.95;
          this._pointCloudMat.size = 0.042;
          this._pointCloudMat.depthWrite = true;
        }
        this._pointCloudMat.needsUpdate = true;
      }

      // 2. Architectural room shell visibility
      if (this.roomShellGroup) {
        this.roomShellGroup.visible = true;
      }
      if (this._roomFloorSlab) {
        this._roomFloorSlab.visible = mode !== 'points';
      }
      if (this._roomFloorGrid) {
        this._roomFloorGrid.visible = mode !== 'points';
      }
      if (this._refGrid) {
        this._refGrid.visible = mode === 'points';
      }
      for (let i = 0; i < this._roomWallMats.length; i++) {
        const wm = this._roomWallMats[i];
        if (!wm) continue;
        wm.opacity = mode === 'architectural' ? 0.20 : (mode === 'hybrid' ? 0.18 : 0.04);
        wm.needsUpdate = true;
      }
      for (let i = 0; i < this._roomTrimMats.length; i++) {
        const tm = this._roomTrimMats[i];
        if (!tm) continue;
        tm.opacity = mode === 'points' ? 0.28 : (tm.userData && tm.userData.baseOpacity ? tm.userData.baseOpacity : 0.85);
        tm.needsUpdate = true;
      }

      // 3. Furniture meshes & wireframe bounding boxes
      const showFurniture = mode !== 'points';
      this._objectEntries.forEach((entry) => {
        const isHighlighted = Boolean(this._highlightedId && entry.idLower === this._highlightedId);
        if (entry.furnitureGroup) {
          entry.furnitureGroup.visible = showFurniture;
        }
        if (entry.lineMat) {
          if (isHighlighted) {
            entry.lineMat.color.setHex(0xffb020);
            entry.lineMat.opacity = 1.0;
          } else {
            entry.lineMat.color.setHex(entry.defaultColor);
            if (showFurniture && entry.furnitureGroup) {
              entry.lineMat.opacity = mode === 'architectural' ? 0.14 : 0.24;
            } else {
              entry.lineMat.opacity = entry.isLaptop ? 0.45 : 0.72;
            }
          }
        }
        if (entry.fillMat) {
          entry.fillMat.opacity = isHighlighted ? 0.16 : (showFurniture && entry.furnitureGroup ? 0.0 : 0.05);
        }
      });
    }

    setPersonaLabel(label) {
      const clean = String(label || 'ROOMTWIN SWARM').trim();
      this.personaLabel = (clean || 'ROOMTWIN SWARM').toUpperCase();
      if (this.webglAvailable) {
        this._redrawAvatarNameplate();
      }
    }

    setPersonaColor(hexStr) {
      const parsed = parseColorHex(hexStr, 0x00f0ff);
      this._personaColorHex = parsed;

      if (this.webglAvailable) {
        if (this._personaColorTarget) {
          this._personaColorTarget.setHex(parsed);
        }
        if (this._avatarColorTarget) {
          this._avatarColorTarget.setHex(this._resolveAvatarColorHex(this.agentState));
        }
        this._redrawAvatarNameplate();
      }
    }

    setAgentState(state) {
      const norm = String(state || 'idle').toLowerCase();
      this.agentState = norm;

      if (norm === 'opening_laptop' || norm === 'typing' || norm === 'browsing') {
        this._laptopOpenTarget = 1;
      }

      if (!this.webglAvailable) return;

      const hex = this._resolveAvatarColorHex(norm);
      if (this._avatarColorTarget) {
        this._avatarColorTarget.setHex(hex);
      } else {
        if (this._avatarAccentMat) this._avatarAccentMat.color.setHex(hex);
        if (this._avatarGroundRing) this._avatarGroundRing.material.color.setHex(hex);
        if (this._avatarLight) this._avatarLight.color.setHex(hex);
      }
      if (norm !== 'inspecting' && this._inspectBeam) {
        this._inspectBeam.visible = false;
      }
    }

    setMouthAmplitude(amp) {
      this.mouthAmplitude = clamp(Number(amp) || 0, 0, 1);
    }

    setAvatarPose(position, yaw, instant) {
      if (!Array.isArray(position) || position.length < 3) return;
      const x = Number(position[0]) || 0;
      const y = Number(position[1]);
      const z = Number(position[2]) || 0;
      const resolvedY = Number.isFinite(y) ? y : this.floorY;

      this._avatarTargetPos.set(x, resolvedY, z);
      if (typeof yaw === 'number' && Number.isFinite(yaw)) {
        this._avatarTargetYaw = yaw;
      }
      if (instant) {
        this._walkQueue = [];
        this._isMovingAlongPath = false;
        this._avatarPos.copy(this._avatarTargetPos);
        this._avatarYaw = this._avatarTargetYaw;
        if (this.webglAvailable && this.avatarGroup) {
          this.avatarGroup.position.copy(this._avatarPos);
          this.avatarGroup.rotation.y = this._avatarYaw;
        }
      } else if (!this._isMovingAlongPath) {
        const dist = this._avatarPos.distanceTo(this._avatarTargetPos);
        if (dist > 0.08) {
          this._walkQueue = [this._avatarTargetPos.clone()];
          this._isMovingAlongPath = true;
        }
      }
    }

    walkAlongPath(waypoints, finalYaw) {
      if (!Array.isArray(waypoints) || waypoints.length === 0) return;
      const pts = waypoints
        .filter((p) => Array.isArray(p) && p.length >= 2)
        .map((p) => makeVec3(
          Number(p[0]) || 0,
          p.length >= 3 && Number.isFinite(Number(p[1])) ? Number(p[1]) : this.floorY,
          Number(p.length >= 3 ? p[2] : p[1]) || 0
        ));

      if (pts.length === 0) return;

      this.setPlannedPath(pts);

      if (pts.length > 1 && pts[0].distanceTo(this._avatarPos) < 0.2) {
        this._walkQueue = pts.slice(1);
      } else {
        this._walkQueue = pts.slice();
      }
      this._isMovingAlongPath = this._walkQueue.length > 0;
      if (typeof finalYaw === 'number' && Number.isFinite(finalYaw)) {
        this._avatarTargetYaw = finalYaw;
      }
    }

    setPlannedPath(waypoints) {
      if (!this.webglAvailable) {
        this._path2D = [];
        if (!Array.isArray(waypoints) || waypoints.length < 2) return;
        const pts2d = waypoints.map((p) => {
          if (p && typeof p.x === 'number' && typeof p.z === 'number') {
            return { x: p.x, z: p.z };
          }
          return {
            x: Number(p[0]) || 0,
            z: Number(p.length >= 3 ? p[2] : p[1]) || 0
          };
        });
        const clean2d = [pts2d[0]];
        for (let i = 1; i < pts2d.length; i++) {
          const prev = clean2d[clean2d.length - 1];
          if (Math.hypot(pts2d[i].x - prev.x, pts2d[i].z - prev.z) > 0.03) {
            clean2d.push(pts2d[i]);
          }
        }
        if (clean2d.length >= 2) {
          this._path2D = clean2d;
        }
        return;
      }

      while (this.pathGroup.children.length > 0) {
        const child = this.pathGroup.children[0];
        this.pathGroup.remove(child);
        disposeObject3D(child);
      }
      this._pathPulseBeads = [];
      this._pathCurve = null;
      this._pathGoalRing = null;

      if (!Array.isArray(waypoints) || waypoints.length < 2) return;

      const vectors = waypoints.map((p) => {
        if (p instanceof THREE.Vector3 || (p && typeof p.x === 'number' && typeof p.z === 'number')) {
          return new THREE.Vector3(p.x, this.floorY + 0.045, p.z);
        }
        return new THREE.Vector3(
          Number(p[0]) || 0,
          this.floorY + 0.045,
          Number(p.length >= 3 ? p[2] : p[1]) || 0
        );
      });

      const clean = [vectors[0]];
      for (let i = 1; i < vectors.length; i++) {
        if (vectors[i].distanceTo(clean[clean.length - 1]) > 0.03) {
          clean.push(vectors[i]);
        }
      }
      if (clean.length < 2) return;

      const curve = new THREE.CatmullRomCurve3(clean, false, 'centripetal', 0.25);
      this._pathCurve = curve;

      const tubeGeo = new THREE.TubeGeometry(curve, Math.max(24, clean.length * 10), 0.024, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.85
      });
      this.pathGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

      const linePts = curve.getPoints(Math.max(32, clean.length * 12));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(linePts);
      const lineMat = new THREE.LineBasicMaterial({ color: 0xa5f3fc, transparent: true, opacity: 0.95 });
      this.pathGroup.add(new THREE.Line(lineGeo, lineMat));

      const beadGeo = new THREE.SphereGeometry(0.042, 10, 8);
      const beadMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      for (let i = 0; i < 5; i++) {
        const bead = new THREE.Mesh(beadGeo, beadMat);
        bead.userData.phase = i / 5;
        this.pathGroup.add(bead);
        this._pathPulseBeads.push(bead);
      }

      const goal = clean[clean.length - 1];
      const goalRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.24, 0.018, 10, 32),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.88 })
      );
      goalRing.rotation.x = Math.PI / 2;
      goalRing.position.set(goal.x, this.floorY + 0.025, goal.z);
      this.pathGroup.add(goalRing);
      this._pathGoalRing = goalRing;
    }

    setLaptopPose(position, yaw) {
      if (!Array.isArray(position) || position.length < 3) return;
      this._laptopPose = {
        position: [Number(position[0]) || 0, Number(position[1]) || 0, Number(position[2]) || 0],
        yaw: typeof yaw === 'number' && Number.isFinite(yaw) ? yaw : this._laptopPose.yaw
      };
      if (this.webglAvailable && this.laptopGroup) {
        this.laptopGroup.position.set(
          this._laptopPose.position[0],
          this._laptopPose.position[1],
          this._laptopPose.position[2]
        );
        this.laptopGroup.rotation.y = this._laptopPose.yaw;
      }
      if (this.cameraMode === 'laptop') {
        if (this.webglAvailable) {
          this._aimCameraAtLaptop();
        } else {
          this._view2D.targetCenterX = this._laptopPose.position[0];
          this._view2D.targetCenterZ = this._laptopPose.position[2];
        }
      }
    }

    openLaptop(open) {
      this._laptopOpenTarget = open === false ? 0 : 1;
    }

    updateLaptopScreen(payload) {
      this._laptopScreenData = payload || null;
      this._laptopOpenTarget = 1;
      if (this.webglAvailable) {
        this._renderLaptopCanvas(payload);
      }
    }

    highlightObject(idOrName, info) {
      const key = String(idOrName || '').toLowerCase();

      if (!this.webglAvailable) {
        this._highlightedId = null;
        this._highlightPos2D = null;
        let matched2d = null;
        for (let i = 0; i < this._objects2D.length; i++) {
          const o = this._objects2D[i];
          if (
            o.idLower === key ||
            o.nameLower === key ||
            o.labelLower === key ||
            (key && o.nameLower.includes(key))
          ) {
            matched2d = o;
            break;
          }
        }
        if (matched2d) {
          this._highlightedId = matched2d.idLower;
          this._highlightPos2D = { x: matched2d.cx, z: matched2d.cz, radius: Math.max(matched2d.w, matched2d.d) * 0.65 };
          this._inspectTargetPos = makeVec3(matched2d.cx, matched2d.cy, matched2d.cz);
        } else if (info && Array.isArray(info.position) && info.position.length >= 3) {
          this._highlightPos2D = { x: Number(info.position[0]) || 0, z: Number(info.position[2]) || 0, radius: 0.55 };
          this._inspectTargetPos = makeVec3(info.position[0], info.position[1], info.position[2]);
        }
        return;
      }

      const showFurniture = (this.renderMode || 'architectural') !== 'points';
      this._objectEntries.forEach((entry) => {
        entry.lineMat.color.setHex(entry.defaultColor);
        entry.lineMat.opacity = (showFurniture && entry.furnitureGroup)
          ? (this.renderMode === 'architectural' ? 0.14 : 0.24)
          : (entry.isLaptop ? 0.45 : 0.72);
        entry.fillMat.opacity = (showFurniture && entry.furnitureGroup) ? 0.0 : 0.05;
        if (Array.isArray(entry.furnitureEdgeMats)) {
          entry.furnitureEdgeMats.forEach((m) => {
            if (m && m.color) {
              m.color.setHex(m.userData && m.userData.defaultHex !== undefined ? m.userData.defaultHex : entry.defaultColor);
            }
          });
        }
      });

      let matched = null;
      this._objectEntries.forEach((entry) => {
        if (
          entry.idLower === key ||
          entry.nameLower === key ||
          entry.labelLower === key ||
          (key && entry.nameLower.includes(key))
        ) {
          matched = entry;
        }
      });

      if (matched) {
        this._highlightedId = matched.idLower;
        matched.lineMat.color.setHex(0xffb020);
        matched.lineMat.opacity = 1.0;
        matched.fillMat.opacity = 0.16;
        if (Array.isArray(matched.furnitureEdgeMats)) {
          matched.furnitureEdgeMats.forEach((m) => {
            if (m && m.color) m.color.setHex(0xffb020);
          });
        }

        this._highlightRing.visible = true;
        this._highlightRing.position.set(matched.center.x, this.floorY + 0.025, matched.center.z);
        const radius = Math.max(0.45, Math.max(matched.size.x, matched.size.z) * 0.65);
        this._highlightRing.scale.set(radius / 0.55, radius / 0.55, 1);
        this._inspectTargetPos = matched.center.clone();
      } else if (info && Array.isArray(info.position) && info.position.length >= 3) {
        this._highlightRing.visible = true;
        this._highlightRing.position.set(info.position[0], this.floorY + 0.025, info.position[2]);
        this._highlightRing.scale.set(1, 1, 1);
        this._inspectTargetPos = new THREE.Vector3(info.position[0], info.position[1], info.position[2]);
      }
    }

    loadScene(sceneData) {
      if (!sceneData) return;

      const occ = sceneData.occupancy_grid || sceneData.occupancy || null;
      this.floorY = typeof sceneData.floor_y === 'number'
        ? sceneData.floor_y
        : (occ && typeof occ.floor_y === 'number' ? occ.floor_y : 0);

      const pointsPayload = sceneData.points || sceneData.scene_points || null;
      const objectsList =
        (sceneData.objects && Array.isArray(sceneData.objects.objects) && sceneData.objects.objects) ||
        (Array.isArray(sceneData.objects) ? sceneData.objects : []) ||
        (sceneData.scene_objects && Array.isArray(sceneData.scene_objects.objects) ? sceneData.scene_objects.objects : []);

      const laptopPose =
        sceneData.laptop_pose ||
        (sceneData.objects && sceneData.objects.laptop_pose) ||
        (sceneData.scene_objects && sceneData.scene_objects.laptop_pose) ||
        null;

      const initPose = sceneData.avatar_pose || sceneData.agent_pose || sceneData.default_avatar_pose || null;
      const explicitBounds = sceneData.bounds || (sceneData.scene && sceneData.scene.bounds) || null;

      if (!this.webglAvailable) {
        this.setPlannedPath([]);
        this._highlightedId = null;
        this._highlightPos2D = null;
        this._inspectTargetPos = null;
        this._points2D = null;
        this._objects2D = [];
        this._occ2D = null;
        this._walls2D = [];

        // 1. Parse point cloud into fast 2D projection buffers
        const parsedCloud = this._parsePointCloudPayload(pointsPayload);
        if (parsedCloud && parsedCloud.count > 0) {
          const maxPts = 14000;
          const step = Math.max(1, Math.ceil(parsedCloud.count / maxPts));
          const outCount = Math.ceil(parsedCloud.count / step);
          const xs = new Float32Array(outCount);
          const zs = new Float32Array(outCount);
          const colors = new Array(outCount);
          let k = 0;
          for (let i = 0; i < parsedCloud.count && k < outCount; i += step) {
            xs[k] = parsedCloud.flatPos[i * 3];
            zs[k] = parsedCloud.flatPos[i * 3 + 2];
            const r = clamp(Math.round(parsedCloud.flatCol[i * 3] * 255), 0, 255);
            const g = clamp(Math.round(parsedCloud.flatCol[i * 3 + 1] * 255), 0, 255);
            const b = clamp(Math.round(parsedCloud.flatCol[i * 3 + 2] * 255), 0, 255);
            colors[k] = 'rgb(' + r + ',' + g + ',' + b + ')';
            k++;
          }
          this._points2D = { count: k, x: xs, z: zs, colors };
        }

        // Apply explicit bounds if provided and extract walls
        this._applyBoundsFromSceneData(explicitBounds);
        this._walls2D = this._parseWalls(sceneData);

        // 2. Parse objects for 2D bounding boxes & furniture silhouettes
        if (Array.isArray(objectsList)) {
          this._objects2D = objectsList
            .filter(Boolean)
            .map((obj, idx) => this._parseObjectDescriptor(obj, idx));
        }

        // 3. Pre-render 2D occupancy grid canvas
        if (occ) {
          this._occ2D = this._createOccupancyCanvas(occ);
        }

        // 4. Laptop & avatar poses
        if (laptopPose && Array.isArray(laptopPose.position)) {
          this.setLaptopPose(laptopPose.position, laptopPose.yaw || 0);
        }
        if (initPose && Array.isArray(initPose.position)) {
          this.setAvatarPose(initPose.position, initPose.yaw || 0, true);
        } else {
          this._avatarPos.y = this.floorY;
        }

        this._fitView2D(true);
        return;
      }

      // ---- 3D WebGL Scene Load ----
      [this.roomShellGroup, this.pointCloudGroup, this.objectsGroup, this.gridOverlayGroup].forEach((grp) => {
        if (!grp) return;
        while (grp.children.length > 0) {
          const child = grp.children[0];
          grp.remove(child);
          disposeObject3D(child);
        }
      });
      this.setPlannedPath([]);
      this._objectEntries.clear();
      this._objectHitMeshes = [];
      this._roomWallMats = [];
      this._roomTrimMats = [];
      this._roomFloorSlab = null;
      this._roomFloorGrid = null;
      this._pointCloudMat = null;
      this._walls2D = [];
      this._highlightedId = null;
      this._inspectTargetPos = null;
      this._highlightRing.visible = false;

      this._floorPlane.constant = -this.floorY;
      this._baseFloorMesh.position.y = this.floorY - 0.036;
      this._refGrid.position.y = this.floorY - 0.002;

      this._buildPointCloud(pointsPayload);
      this._applyBoundsFromSceneData(explicitBounds);
      this._buildRoomShell(sceneData);
      this._buildObjectBoxes(objectsList);

      if (occ) {
        this._buildOccupancyOverlay(occ);
      }

      if (laptopPose && Array.isArray(laptopPose.position)) {
        this.setLaptopPose(laptopPose.position, laptopPose.yaw || 0);
      }

      if (initPose && Array.isArray(initPose.position)) {
        this.setAvatarPose(initPose.position, initPose.yaw || 0, true);
      } else {
        this._avatarPos.y = this.floorY;
        this.avatarGroup.position.y = this.floorY;
      }

      // Apply current render mode (defaults to 'architectural')
      this._applyRenderMode();

      // Smart initial camera framing: flattering 3/4 view looking directly at midpoint between avatar & room center
      if (this.cameraMode === 'overview') {
        this.setCameraMode('overview');
      } else if (this.cameraMode !== 'laptop') {
        this._frameInitialCamera();
      }
    }

    _frameInitialCamera() {
      if (!this.webglAvailable) return;
      const b = this._roomBounds;
      const midX = (this._avatarPos.x + b.centerX) * 0.5;
      const midZ = (this._avatarPos.z + b.centerZ) * 0.5;
      const midY = this.floorY + 0.94;
      const span = Math.max(b.maxX - b.minX, b.maxZ - b.minZ, 3.2);
      const radius = clamp(span * 0.88, 3.2, 7.5);
      const theta = 0.62;
      const phi = 1.06;

      this._orbit.desiredTarget.set(midX, midY, midZ);
      this._orbit.target.set(midX, midY, midZ);
      this._orbit.desiredTheta = theta;
      this._orbit.theta = theta;
      this._orbit.desiredPhi = phi;
      this._orbit.phi = phi;
      this._orbit.desiredRadius = radius;
      this._orbit.radius = radius;
    }

    _buildRoomShell(sceneData) {
      if (!this.roomShellGroup) return;
      const walls = this._parseWalls(sceneData);
      this._walls2D = walls;

      const b = this._roomBounds;
      const spanX = Math.max(1.6, b.maxX - b.minX);
      const spanZ = Math.max(1.6, b.maxZ - b.minZ);

      // 1. Sleek dark architectural floor slab matching room footprint
      const slabGeo = new THREE.BoxGeometry(spanX, 0.04, spanZ);
      const slabMat = new THREE.MeshStandardMaterial({
        color: 0x0b1529,
        roughness: 0.72,
        metalness: 0.28
      });
      const floorSlab = new THREE.Mesh(slabGeo, slabMat);
      floorSlab.position.set(b.centerX, this.floorY - 0.02, b.centerZ);
      this.roomShellGroup.add(floorSlab);
      this._roomFloorSlab = floorSlab;

      // Subtle architectural floor grid strictly inside room bounds (0.5m spacing)
      const gridVerts = [];
      const yGrid = this.floorY + 0.003;
      const step = 0.5;
      const startX = Math.ceil(b.minX / step) * step;
      for (let gx = startX; gx <= b.maxX + 1e-4; gx += step) {
        gridVerts.push(gx, yGrid, b.minZ, gx, yGrid, b.maxZ);
      }
      const startZ = Math.ceil(b.minZ / step) * step;
      for (let gz = startZ; gz <= b.maxZ + 1e-4; gz += step) {
        gridVerts.push(b.minX, yGrid, gz, b.maxX, yGrid, gz);
      }
      if (gridVerts.length >= 6) {
        const gridGeo = new THREE.BufferGeometry();
        gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridVerts, 3));
        const gridMat = new THREE.LineBasicMaterial({
          color: 0x183c66,
          transparent: true,
          opacity: 0.52
        });
        const gridLines = new THREE.LineSegments(gridGeo, gridMat);
        this.roomShellGroup.add(gridLines);
        this._roomFloorGrid = gridLines;
      }

      // 2. Semi-transparent glass architectural walls + glowing cyan baseboard & top-edge neon trim
      const wallGlassMat = new THREE.MeshStandardMaterial({
        color: 0x102a4e,
        emissive: 0x061a36,
        emissiveIntensity: 0.45,
        roughness: 0.24,
        metalness: 0.35,
        opacity: 0.20,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide
      });
      this._roomWallMats.push(wallGlassMat);

      const baseTrimMat = new THREE.LineBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.92
      });
      baseTrimMat.userData = { baseOpacity: 0.92 };
      const topTrimMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.78
      });
      topTrimMat.userData = { baseOpacity: 0.78 };
      const cornerMat = new THREE.LineBasicMaterial({
        color: 0x00d8ff,
        transparent: true,
        opacity: 0.44
      });
      cornerMat.userData = { baseOpacity: 0.44 };
      this._roomTrimMats.push(baseTrimMat, topTrimMat, cornerMat);

      const kickMat = new THREE.MeshStandardMaterial({
        color: 0x0e2240,
        emissive: 0x03223a,
        emissiveIntensity: 0.35,
        roughness: 0.4,
        metalness: 0.5,
        transparent: true,
        opacity: 0.65
      });

      const baseLinePts = [];
      const topLinePts = [];
      const cornerLinePts = [];

      for (let i = 0; i < walls.length; i++) {
        const wl = walls[i];
        const dx = wl.x2 - wl.x1;
        const dz = wl.z2 - wl.z1;
        const len = Math.hypot(dx, dz);
        if (len < 0.15) continue;
        const midX = (wl.x1 + wl.x2) * 0.5;
        const midZ = (wl.z1 + wl.z2) * 0.5;
        const angle = Math.atan2(dz, dx);
        const h = wl.height;

        // Semi-transparent glass panel
        const panel = new THREE.Mesh(new THREE.PlaneGeometry(len, h), wallGlassMat);
        panel.position.set(midX, this.floorY + h * 0.5, midZ);
        panel.rotation.y = -angle;
        this.roomShellGroup.add(panel);

        // Sleek architectural baseboard strip
        const kick = new THREE.Mesh(new THREE.BoxGeometry(len, 0.05, 0.026), kickMat);
        kick.position.set(midX, this.floorY + 0.025, midZ);
        kick.rotation.y = -angle;
        this.roomShellGroup.add(kick);

        // Glowing neon baseboard + top trim + vertical corner edge lines
        baseLinePts.push(wl.x1, this.floorY + 0.015, wl.z1, wl.x2, this.floorY + 0.015, wl.z2);
        topLinePts.push(wl.x1, this.floorY + h, wl.z1, wl.x2, this.floorY + h, wl.z2);
        cornerLinePts.push(
          wl.x1, this.floorY, wl.z1, wl.x1, this.floorY + h, wl.z1,
          wl.x2, this.floorY, wl.z2, wl.x2, this.floorY + h, wl.z2
        );
      }

      if (baseLinePts.length >= 6) {
        const gBase = new THREE.BufferGeometry();
        gBase.setAttribute('position', new THREE.Float32BufferAttribute(baseLinePts, 3));
        this.roomShellGroup.add(new THREE.LineSegments(gBase, baseTrimMat));
      }
      if (topLinePts.length >= 6) {
        const gTop = new THREE.BufferGeometry();
        gTop.setAttribute('position', new THREE.Float32BufferAttribute(topLinePts, 3));
        this.roomShellGroup.add(new THREE.LineSegments(gTop, topTrimMat));
      }
      if (cornerLinePts.length >= 6) {
        const gCorner = new THREE.BufferGeometry();
        gCorner.setAttribute('position', new THREE.Float32BufferAttribute(cornerLinePts, 3));
        this.roomShellGroup.add(new THREE.LineSegments(gCorner, cornerMat));
      }
    }

    _buildFurnitureMesh(obj) {
      // Accept either a raw object descriptor or an already-parsed descriptor
      const d = (obj && typeof obj.category === 'string' && typeof obj.w === 'number')
        ? obj
        : this._parseObjectDescriptor(obj || {}, 0);

      if (d.isLaptop) return null;

      const group = new THREE.Group();
      const baseY = Number.isFinite(d.baseY) ? d.baseY : this.floorY;
      group.position.set(d.cx, baseY, d.cz);

      const edgeMats = [];
      const makeEdgeMat = (hex, opacity) => {
        const m = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: opacity !== undefined ? opacity : 0.78
        });
        m.userData = { defaultHex: hex };
        edgeMats.push(m);
        return m;
      };

      const accentHex = d.colorHex || 0x00f0ff;
      const edgeMat = makeEdgeMat(accentHex, 0.78);
      const subtleEdgeMat = makeEdgeMat(accentHex, 0.48);

      const bodyMat = new THREE.MeshStandardMaterial({
        color: 0x15243d,
        emissive: 0x061224,
        emissiveIntensity: 0.3,
        metalness: 0.45,
        roughness: 0.42
      });
      const cushionMat = new THREE.MeshStandardMaterial({
        color: 0x1e3152,
        emissive: 0x08162c,
        emissiveIntensity: 0.25,
        metalness: 0.22,
        roughness: 0.68
      });
      const topSurfaceMat = new THREE.MeshStandardMaterial({
        color: 0x0d1a30,
        emissive: 0x05152a,
        emissiveIntensity: 0.35,
        metalness: 0.65,
        roughness: 0.24
      });
      const metalMat = new THREE.MeshStandardMaterial({
        color: 0x263954,
        metalness: 0.78,
        roughness: 0.28
      });

      const addBox = (parent, bw, bh, bd, px, py, pz, mat, eMat) => {
        const geo = new THREE.BoxGeometry(Math.max(0.015, bw), Math.max(0.015, bh), Math.max(0.015, bd));
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(px, py, pz);
        parent.add(mesh);
        if (eMat) {
          const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), eMat);
          edges.position.set(px, py, pz);
          parent.add(edges);
        }
        return mesh;
      };

      // Orientation helper: align asymmetric furniture's long axis along local X and face inward toward room center
      const orientInward = () => {
        const sub = new THREE.Group();
        group.add(sub);
        const b = this._roomBounds;
        let span = d.w;
        let depth = d.d;
        if (d.d > d.w * 1.12) {
          span = d.d;
          depth = d.w;
          sub.rotation.y = (d.cx <= b.centerX) ? (Math.PI * 0.5) : (-Math.PI * 0.5);
        } else {
          sub.rotation.y = (d.cz <= b.centerZ) ? 0 : Math.PI;
        }
        return { sub, span, depth };
      };

      const w = d.w;
      const h = d.h;
      const depth = d.d;
      const cat = d.category;

      if (cat === 'desk') {
        const topT = clamp(h * 0.085, 0.036, 0.068);
        const legS = clamp(Math.min(w, depth) * 0.065, 0.032, 0.065);
        const legH = Math.max(0.06, h - topT);
        // Tabletop slab
        addBox(group, w, topT, depth, 0, h - topT * 0.5, 0, topSurfaceMat, edgeMat);
        // Subtle under-apron frame
        if (h > 0.35) {
          addBox(group, w * 0.9, topT * 0.75, depth * 0.86, 0, h - topT * 1.35, 0, bodyMat, subtleEdgeMat);
        }
        // 4 corner legs
        const lx = Math.max(0.04, w * 0.5 - legS * 1.1);
        const lz = Math.max(0.04, depth * 0.5 - legS * 1.1);
        const corners = [[-lx, -lz], [lx, -lz], [-lx, lz], [lx, lz]];
        for (let i = 0; i < corners.length; i++) {
          addBox(group, legS, legH, legS, corners[i][0], legH * 0.5, corners[i][1], metalMat, subtleEdgeMat);
        }
      } else if (cat === 'chair') {
        const oriented = orientInward();
        const sub = oriented.sub;
        const sw = oriented.span;
        const sd = oriented.depth;
        const seatY = h * 0.46;
        const seatT = clamp(h * 0.085, 0.05, 0.09);
        const isGaming = d.furnitureType.includes('gaming');

        // 5-spoke base star on floor
        const spokeR = Math.min(sw, sd) * 0.44;
        for (let s = 0; s < 5; s++) {
          const ang = (s * Math.PI * 2) / 5;
          const spoke = new THREE.Mesh(new THREE.BoxGeometry(spokeR, 0.03, 0.038), metalMat);
          spoke.position.set(Math.cos(ang) * spokeR * 0.48, 0.035, Math.sin(ang) * spokeR * 0.48);
          spoke.rotation.y = -ang;
          sub.add(spoke);
        }
        const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.07, 0.05, 12), metalMat);
        hub.position.y = 0.04;
        sub.add(hub);

        // Central pneumatic pedestal
        const pedH = Math.max(0.08, seatY - seatT * 0.5 - 0.04);
        const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.038, pedH, 12), metalMat);
        ped.position.y = 0.04 + pedH * 0.5;
        sub.add(ped);

        // Seat cushion
        addBox(sub, sw * 0.86, seatT, sd * 0.82, 0, seatY, 0.02, cushionMat, edgeMat);

        // Contoured backrest along rear (-Z)
        const backH = Math.max(0.2, h - seatY);
        const backT = clamp(sd * 0.14, 0.055, 0.11);
        const backMesh = addBox(sub, sw * 0.80, backH, backT, 0, seatY + backH * 0.5, -sd * 0.36, cushionMat, edgeMat);
        backMesh.rotation.x = -0.08;

        // Side bolsters / armrests
        const armH = seatY + Math.min(0.22, backH * 0.42);
        addBox(sub, 0.045, 0.035, sd * 0.55, -sw * 0.44, armH, 0.0, metalMat, subtleEdgeMat);
        addBox(sub, 0.045, 0.035, sd * 0.55, sw * 0.44, armH, 0.0, metalMat, subtleEdgeMat);
        addBox(sub, 0.032, armH - seatY, 0.035, -sw * 0.44, (armH + seatY) * 0.5, -0.02, metalMat, null);
        addBox(sub, 0.032, armH - seatY, 0.035, sw * 0.44, (armH + seatY) * 0.5, -0.02, metalMat, null);

        if (isGaming) {
          addBox(sub, sw * 0.42, 0.08, 0.06, 0, h - 0.1, -sd * 0.33, topSurfaceMat, edgeMat);
        }
      } else if (cat === 'couch') {
        const oriented = orientInward();
        const sub = oriented.sub;
        const sw = oriented.span;
        const sd = oriented.depth;

        const baseH = h * 0.24;
        const armW = clamp(sw * 0.11, 0.10, 0.22);
        const armH = h * 0.66;
        const backD = clamp(sd * 0.24, 0.14, 0.28);
        const innerW = Math.max(0.3, sw - armW * 2);

        // Base plinth
        addBox(sub, sw, baseH, sd, 0, baseH * 0.5, 0, bodyMat, subtleEdgeMat);
        // Left & right armrests
        addBox(sub, armW, armH, sd * 0.96, -(sw * 0.5 - armW * 0.5), armH * 0.5, 0, cushionMat, edgeMat);
        addBox(sub, armW, armH, sd * 0.96, (sw * 0.5 - armW * 0.5), armH * 0.5, 0, cushionMat, edgeMat);
        // Backrest frame
        addBox(sub, innerW, h * 0.95, backD, 0, h * 0.475, -(sd * 0.5 - backD * 0.5), cushionMat, edgeMat);

        // 2-3 seat cushions + back cushions
        const numCushions = sw >= 1.55 ? 3 : 2;
        const gap = 0.024;
        const cw = (innerW - gap * (numCushions + 1)) / numCushions;
        const seatD = Math.max(0.2, sd - backD - 0.04);
        const seatH = h * 0.24;
        const seatZ = backD * 0.5;
        for (let i = 0; i < numCushions; i++) {
          const cxLocal = -innerW * 0.5 + gap + cw * 0.5 + i * (cw + gap);
          addBox(sub, cw, seatH, seatD, cxLocal, baseH + seatH * 0.5, seatZ, cushionMat, edgeMat);
          addBox(sub, cw * 0.95, h * 0.42, backD * 0.65, cxLocal, baseH + seatH + h * 0.20, -(sd * 0.5 - backD * 1.15), cushionMat, subtleEdgeMat);
        }
      } else if (cat === 'bed') {
        const oriented = orientInward();
        const sub = oriented.sub;
        const sw = oriented.span;
        const sd = oriented.depth;

        const frameH = h * 0.32;
        const mattH = h * 0.28;
        const headT = clamp(sd * 0.075, 0.08, 0.14);

        // Bed frame
        addBox(sub, sw, frameH, sd, 0, frameH * 0.5, 0, bodyMat, edgeMat);
        // Headboard at rear (-Z)
        addBox(sub, sw, h, headT, 0, h * 0.5, -(sd * 0.5 - headT * 0.5), topSurfaceMat, edgeMat);
        // Mattress
        const mattD = Math.max(0.4, sd - headT - 0.06);
        addBox(sub, sw * 0.94, mattH, mattD, 0, frameH + mattH * 0.5, headT * 0.5, cushionMat, subtleEdgeMat);
        // Folded blanket across foot half
        const blanketMat = new THREE.MeshStandardMaterial({
          color: 0x163258,
          emissive: 0x071d3a,
          emissiveIntensity: 0.35,
          roughness: 0.7
        });
        addBox(sub, sw * 0.96, 0.05, mattD * 0.52, 0, frameH + mattH + 0.025, sd * 0.22, blanketMat, subtleEdgeMat);
        // Two pillows near headboard
        const pillowMat = new THREE.MeshStandardMaterial({
          color: 0x2b4670,
          emissive: 0x0b2242,
          emissiveIntensity: 0.35,
          roughness: 0.65
        });
        const pw = sw * 0.38;
        const pd = clamp(sd * 0.20, 0.22, 0.42);
        const py = frameH + mattH + 0.06;
        const pz = -(sd * 0.5 - headT - pd * 0.62);
        addBox(sub, pw, 0.12, pd, -sw * 0.23, py, pz, pillowMat, edgeMat);
        addBox(sub, pw, 0.12, pd, sw * 0.23, py, pz, pillowMat, edgeMat);
      } else if (cat === 'tv') {
        const oriented = orientInward();
        const sub = oriented.sub;
        const sw = oriented.span;
        const sd = oriented.depth;

        const hasConsole = d.furnitureType.includes('console') || h >= 0.75 || sd >= 0.28;
        const consoleH = hasConsole ? clamp(h * 0.38, 0.28, 0.52) : 0.04;

        if (hasConsole) {
          addBox(sub, sw, consoleH, sd, 0, consoleH * 0.5, 0, bodyMat, edgeMat);
          // Shelf divider accent on front of media console
          addBox(sub, sw * 0.92, 0.02, 0.02, 0, consoleH * 0.55, sd * 0.5, topSurfaceMat, subtleEdgeMat);
        } else {
          addBox(sub, sw * 0.45, consoleH, sd * 0.85, 0, consoleH * 0.5, 0, metalMat, edgeMat);
        }

        // Display stand neck
        const neckH = Math.max(0.06, Math.min(0.16, h * 0.12));
        addBox(sub, clamp(sw * 0.12, 0.06, 0.18), neckH, 0.06, 0, consoleH + neckH * 0.5, -sd * 0.08, metalMat, subtleEdgeMat);

        // Sleek dark display chassis + glowing cyan screen face
        const screenH = Math.max(0.24, h - consoleH - neckH * 0.6);
        const screenW = sw * 0.90;
        const screenY = consoleH + neckH * 0.6 + screenH * 0.5;
        addBox(sub, screenW, screenH, 0.048, 0, screenY, -sd * 0.08, topSurfaceMat, edgeMat);

        const screenGlowMat = new THREE.MeshBasicMaterial({
          color: 0x164e63,
          transparent: true,
          opacity: 0.92
        });
        const screenFace = new THREE.Mesh(
          new THREE.PlaneGeometry(screenW * 0.93, screenH * 0.88),
          screenGlowMat
        );
        screenFace.position.set(0, screenY, -sd * 0.08 + 0.026);
        sub.add(screenFace);

        // Subtle cyan UI scanline highlight across screen
        const scanBar = new THREE.Mesh(
          new THREE.PlaneGeometry(screenW * 0.86, Math.max(0.014, screenH * 0.04)),
          new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.55 })
        );
        scanBar.position.set(0, screenY + screenH * 0.28, -sd * 0.08 + 0.028);
        sub.add(scanBar);
      } else if (cat === 'shelf') {
        const oriented = orientInward();
        const sub = oriented.sub;
        const sw = oriented.span;
        const sd = oriented.depth;
        const wallT = clamp(Math.min(sw, sd) * 0.07, 0.026, 0.05);
        const isEnclosed = d.furnitureType.includes('cabinet') || d.furnitureType.includes('dresser');

        if (isEnclosed) {
          addBox(sub, sw, h, sd, 0, h * 0.5, 0, bodyMat, edgeMat);
          const drawers = clamp(Math.round(h / 0.28), 2, 5);
          for (let i = 1; i < drawers; i++) {
            const dy = (h * i) / drawers;
            addBox(sub, sw * 0.92, 0.016, 0.018, 0, dy, sd * 0.5 + 0.004, topSurfaceMat, subtleEdgeMat);
          }
          for (let i = 0; i < drawers; i++) {
            const hy = (h * (i + 0.5)) / drawers;
            addBox(sub, sw * 0.26, 0.022, 0.024, 0, hy, sd * 0.5 + 0.012, metalMat, edgeMat);
          }
        } else {
          // Open vertical bookshelf carcass: left, right, back, top, bottom
          addBox(sub, wallT, h, sd, -(sw * 0.5 - wallT * 0.5), h * 0.5, 0, bodyMat, edgeMat);
          addBox(sub, wallT, h, sd, (sw * 0.5 - wallT * 0.5), h * 0.5, 0, bodyMat, edgeMat);
          addBox(sub, sw, h, wallT, 0, h * 0.5, -(sd * 0.5 - wallT * 0.5), bodyMat, subtleEdgeMat);
          addBox(sub, sw, wallT, sd, 0, h - wallT * 0.5, 0, topSurfaceMat, edgeMat);
          addBox(sub, sw, wallT * 1.4, sd, 0, wallT * 0.7, 0, bodyMat, edgeMat);

          // Evenly spaced interior shelves
          const shelfCount = clamp(Math.round(h / 0.38), 2, 5);
          const innerW = Math.max(0.15, sw - wallT * 2);
          for (let s = 1; s < shelfCount; s++) {
            const sy = (h * s) / shelfCount;
            addBox(sub, innerW, wallT * 0.85, sd * 0.92, 0, sy, 0.01, topSurfaceMat, subtleEdgeMat);
            // Stylized book block accent on alternating shelves
            if (s % 2 === 1 && innerW > 0.28) {
              const bookH = Math.min(0.24, (h / shelfCount) * 0.62);
              addBox(sub, innerW * 0.28, bookH, sd * 0.55, -innerW * 0.24, sy + wallT * 0.45 + bookH * 0.5, 0.02, cushionMat, subtleEdgeMat);
            }
          }
        }
      } else if (cat === 'plant') {
        const radius = Math.min(w, depth) * 0.46;
        const potH = clamp(h * 0.34, 0.16, 0.48);
        const potTopR = Math.max(0.08, radius * 0.74);
        const potBotR = potTopR * 0.66;

        // Tapered ceramic planter pot
        const potGeo = new THREE.CylinderGeometry(potTopR, potBotR, potH, 14);
        const potMat = new THREE.MeshStandardMaterial({
          color: 0x1b2d48,
          roughness: 0.48,
          metalness: 0.25
        });
        const pot = new THREE.Mesh(potGeo, potMat);
        pot.position.y = potH * 0.5;
        group.add(pot);

        const potRim = new THREE.Mesh(
          new THREE.TorusGeometry(potTopR, 0.012, 8, 24),
          new THREE.MeshBasicMaterial({ color: accentHex, transparent: true, opacity: 0.85 })
        );
        potRim.rotation.x = Math.PI / 2;
        potRim.position.y = potH;
        group.add(potRim);

        // Woody central stem
        const stemH = Math.max(0.12, h - potH * 0.8);
        const stem = new THREE.Mesh(
          new THREE.CylinderGeometry(0.018, 0.028, stemH * 0.75, 8),
          new THREE.MeshStandardMaterial({ color: 0x2e4038, roughness: 0.85 })
        );
        stem.position.y = potH + stemH * 0.32;
        group.add(stem);

        // Layered emerald geometric foliage clusters
        const foliageMat = new THREE.MeshStandardMaterial({
          color: 0x0d7a56,
          emissive: 0x053a28,
          emissiveIntensity: 0.55,
          roughness: 0.55,
          metalness: 0.15
        });
        const foliageEdge = makeEdgeMat(0x34d399, 0.78);
        const crownR = Math.max(0.10, radius * 0.78);
        const clusters = [
          { y: potH + stemH * 0.38, r: crownR * 0.92, x: 0, z: 0 },
          { y: potH + stemH * 0.64, r: crownR * 0.78, x: crownR * 0.28, z: crownR * 0.18 },
          { y: potH + stemH * 0.68, r: crownR * 0.72, x: -crownR * 0.26, z: -crownR * 0.16 },
          { y: h - crownR * 0.55, r: crownR * 0.62, x: 0, z: 0 }
        ];
        for (let i = 0; i < clusters.length; i++) {
          const c = clusters[i];
          const fGeo = new THREE.IcosahedronGeometry(Math.max(0.06, c.r), 0);
          const fMesh = new THREE.Mesh(fGeo, foliageMat);
          fMesh.position.set(c.x, c.y, c.z);
          fMesh.rotation.y = i * 0.9;
          group.add(fMesh);
          const fWire = new THREE.LineSegments(new THREE.EdgesGeometry(fGeo), foliageEdge);
          fWire.position.set(c.x, c.y, c.z);
          fWire.rotation.y = i * 0.9;
          group.add(fWire);
        }
      } else if (cat === 'lamp') {
        const baseR = clamp(Math.min(w, depth) * 0.42, 0.10, 0.24);
        const shadeH = clamp(h * 0.22, 0.18, 0.40);
        const shadeBotR = clamp(Math.min(w, depth) * 0.45, 0.12, 0.26);
        const shadeTopR = shadeBotR * 0.64;

        // Weighted floor base
        const base = new THREE.Mesh(new THREE.CylinderGeometry(baseR * 0.9, baseR, 0.04, 16), metalMat);
        base.position.y = 0.02;
        group.add(base);
        const baseRing = new THREE.Mesh(
          new THREE.TorusGeometry(baseR, 0.01, 8, 24),
          new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.75 })
        );
        baseRing.rotation.x = Math.PI / 2;
        baseRing.position.y = 0.024;
        group.add(baseRing);

        // Slender vertical stem
        const stemH = Math.max(0.25, h - shadeH * 0.75 - 0.04);
        const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.022, stemH, 10), metalMat);
        stem.position.y = 0.04 + stemH * 0.5;
        group.add(stem);

        // Warm amber glowing lamp shade
        const shadeMat = new THREE.MeshStandardMaterial({
          color: 0xfde68a,
          emissive: 0xffa020,
          emissiveIntensity: 0.95,
          roughness: 0.35,
          transparent: true,
          opacity: 0.88,
          side: THREE.DoubleSide
        });
        const shadeGeo = new THREE.CylinderGeometry(shadeTopR, shadeBotR, shadeH, 16, 1, false);
        const shade = new THREE.Mesh(shadeGeo, shadeMat);
        shade.position.y = h - shadeH * 0.5;
        group.add(shade);

        const amberEdge = makeEdgeMat(0xfbbf24, 0.88);
        const shadeEdges = new THREE.LineSegments(new THREE.EdgesGeometry(shadeGeo), amberEdge);
        shadeEdges.position.y = h - shadeH * 0.5;
        group.add(shadeEdges);
      } else {
        // Generic fallback (room_object): clean solid translucent architectural CAD volume + glowing wireframe edge trim
        const volMat = new THREE.MeshStandardMaterial({
          color: 0x162b4a,
          emissive: 0x071a34,
          emissiveIntensity: 0.38,
          metalness: 0.38,
          roughness: 0.42,
          transparent: true,
          opacity: 0.58
        });
        addBox(group, w, h, depth, 0, h * 0.5, 0, volMat, edgeMat);
        // Subtle glowing base plinth frame
        addBox(group, w * 1.01, Math.min(0.04, h * 0.15), depth * 1.01, 0, Math.min(0.02, h * 0.075), 0, topSurfaceMat, subtleEdgeMat);
      }

      group.userData.furnitureEdgeMats = edgeMats;
      return group;
    }

    _buildPointCloud(payload) {
      const parsed = this._parsePointCloudPayload(payload);
      if (!parsed) return;

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(parsed.flatPos, 3));
      geo.setAttribute('color', new THREE.Float32BufferAttribute(parsed.flatCol, 3));

      const mat = new THREE.PointsMaterial({
        size: 0.022,
        vertexColors: true,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.16,
        depthWrite: false
      });

      this._pointCloudMat = mat;
      const cloud = new THREE.Points(geo, mat);
      this.pointCloudGroup.add(cloud);
    }

    _buildObjectBoxes(objects) {
      if (!Array.isArray(objects)) return;

      objects.forEach((obj, idx) => {
        if (!obj) return;
        const d = this._parseObjectDescriptor(obj, idx);

        // Stylized 3D parametric furniture mesh (skipping virtual laptop which has its own articulated model)
        let furnitureGroup = null;
        let furnitureEdgeMats = [];
        if (!d.isLaptop) {
          furnitureGroup = this._buildFurnitureMesh(d);
          if (furnitureGroup) {
            furnitureEdgeMats = furnitureGroup.userData.furnitureEdgeMats || [];
            this.objectsGroup.add(furnitureGroup);
          }
        }

        const boxGeo = new THREE.BoxGeometry(d.w, d.h, d.d);
        const edgesGeo = new THREE.EdgesGeometry(boxGeo);
        const lineMat = new THREE.LineBasicMaterial({
          color: d.colorHex,
          transparent: true,
          opacity: d.isLaptop ? 0.45 : (furnitureGroup ? 0.14 : 0.72)
        });
        const wire = new THREE.LineSegments(edgesGeo, lineMat);
        wire.position.set(d.cx, d.cy, d.cz);
        this.objectsGroup.add(wire);

        const fillMat = new THREE.MeshBasicMaterial({
          color: d.colorHex,
          transparent: true,
          opacity: furnitureGroup ? 0.0 : 0.05,
          depthWrite: false
        });
        const hitMesh = new THREE.Mesh(boxGeo, fillMat);
        hitMesh.position.set(d.cx, d.cy, d.cz);
        hitMesh.userData.objectInfo = obj;
        hitMesh.userData.topY = d.topY;
        this.objectsGroup.add(hitMesh);
        if (!d.isLaptop) {
          this._objectHitMeshes.push(hitMesh);
        }

        const dimText = d.w.toFixed(1) + 'x' + d.h.toFixed(1) + 'm';
        const label = this._createLabelSprite(d.name + ' (' + dimText + ')', hexToCss(d.colorHex));
        label.position.set(d.cx, d.topY + 0.22, d.cz);
        label.scale.set(0.86, 0.215, 1);
        this.objectsGroup.add(label);

        this._objectEntries.set(d.idLower, {
          idLower: d.idLower,
          nameLower: d.nameLower,
          labelLower: d.labelLower,
          isLaptop: d.isLaptop,
          defaultColor: d.colorHex,
          lineMat,
          fillMat,
          furnitureGroup,
          furnitureEdgeMats,
          center: new THREE.Vector3(d.cx, d.cy, d.cz),
          size: new THREE.Vector3(d.w, d.h, d.d)
        });
      });
    }

    _buildOccupancyOverlay(occ) {
      const built = this._createOccupancyCanvas(occ);
      if (!built) return;

      const tex = new THREE.CanvasTexture(built.canvas);
      tex.magFilter = THREE.NearestFilter;
      tex.minFilter = THREE.LinearFilter;

      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(built.worldW, built.worldH),
        new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.92,
          depthWrite: false,
          side: THREE.DoubleSide
        })
      );
      plane.rotation.x = -Math.PI / 2;
      plane.position.set(
        built.originX + built.worldW * 0.5,
        this.floorY + 0.016,
        built.originZ + built.worldH * 0.5
      );
      this.gridOverlayGroup.add(plane);
    }

    // ---- Shared Kinematics & 3D Animation Loop ----

    _updateAvatarKinematics(dt) {
      const t = this._elapsed;
      let moving = false;

      if (this._walkQueue.length > 0) {
        const nextWp = this._walkQueue[0];
        const dx = nextWp.x - this._avatarPos.x;
        const dz = nextWp.z - this._avatarPos.z;
        const dist = Math.hypot(dx, dz);

        if (dist > 0.03) {
          moving = true;
          const step = Math.min(dist, this._walkSpeed * dt);
          this._avatarPos.x += (dx / dist) * step;
          this._avatarPos.z += (dz / dist) * step;
          this._avatarPos.y = this.floorY;

          const moveYaw = Math.atan2(dx, dz);
          this._avatarYaw = lerpAngle(this._avatarYaw, moveYaw, Math.min(1, dt * 10));
        } else {
          this._avatarPos.x = nextWp.x;
          this._avatarPos.z = nextWp.z;
          this._walkQueue.shift();
          if (this._walkQueue.length === 0) {
            this._isMovingAlongPath = false;
          }
        }
      } else {
        this._avatarYaw = lerpAngle(this._avatarYaw, this._avatarTargetYaw, Math.min(1, dt * 7));
      }

      if (t - this._lastPoseBroadcast > 0.25) {
        this._lastPoseBroadcast = t;
        this.onAvatarPoseChange({
          position: [this._avatarPos.x, this._avatarPos.y, this._avatarPos.z],
          yaw: this._avatarYaw
        });
      }

      return moving;
    }

    _startLoop() {
      const tick = () => {
        this._rafId = requestAnimationFrame(tick);
        const dt = Math.min(0.05, this._clock.getDelta());
        this._elapsed += dt;

        this._updateAvatar(dt);
        this._updateLaptop(dt);
        this._updatePathEffects(dt);
        this._updateCamera(dt);

        if (!this._contextLost && this.renderer) {
          try {
            this.renderer.render(this.scene, this.camera);
          } catch (_renderErr) {
            this._contextLost = true;
          }
        }
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _updateAvatar(dt) {
      const t = this._elapsed;
      const moving = this._updateAvatarKinematics(dt);

      this.avatarGroup.position.copy(this._avatarPos);
      this.avatarGroup.rotation.y = this._avatarYaw;

      const st = moving ? 'walking' : this.agentState;
      const damp = Math.min(1, dt * 11);

      let targetLeftLeg = 0, targetRightLeg = 0;
      let targetLeftShoulderX = 0, targetRightShoulderX = 0;
      let targetLeftElbowX = -0.15, targetRightElbowX = -0.15;
      let targetTorsoLean = 0;
      let targetHeadPitch = 0, targetHeadYaw = 0;
      let bodyBob = Math.sin(t * 2.2) * 0.015;

      if (st === 'walking') {
        this._walkPhase += dt * 9.5;
        const swing = Math.sin(this._walkPhase) * 0.55;
        targetLeftLeg = swing;
        targetRightLeg = -swing;
        targetLeftShoulderX = -swing * 0.72;
        targetRightShoulderX = swing * 0.72;
        targetLeftElbowX = -0.35;
        targetRightElbowX = -0.35;
        targetTorsoLean = 0.08;
        bodyBob = Math.abs(Math.sin(this._walkPhase)) * 0.045;
      } else if (st === 'thinking') {
        targetHeadPitch = -0.08 + Math.sin(t * 2.5) * 0.05;
        targetHeadYaw = Math.sin(t * 1.4) * 0.22;
        targetRightShoulderX = -0.75;
        targetRightElbowX = -1.15;
        bodyBob = Math.sin(t * 3.0) * 0.022;
      } else if (st === 'planning_path') {
        targetHeadYaw = Math.sin(t * 3.2) * 0.35;
        targetLeftShoulderX = -0.35;
        targetRightShoulderX = -0.35;
        const rPhase = (t * 1.6) % 1;
        this._avatarRadarRing.scale.setScalar(1 + rPhase * 3.5);
        this._avatarRadarRing.material.opacity = (1 - rPhase) * 0.75;
      } else if (st === 'inspecting') {
        targetTorsoLean = 0.14;
        targetHeadPitch = 0.12;
        targetRightShoulderX = -0.55;
        targetRightElbowX = -0.5;
        this._inspectBeam.visible = true;
        this._inspectBeam.rotation.z = t * 1.8;
      } else if (st === 'opening_laptop') {
        targetTorsoLean = 0.12;
        targetRightShoulderX = -1.1;
        targetRightElbowX = -0.45;
        targetHeadPitch = 0.24;
      } else if (st === 'typing') {
        targetTorsoLean = 0.12;
        targetHeadPitch = 0.28;
        targetLeftShoulderX = -0.78 + Math.sin(t * 18) * 0.06;
        targetRightShoulderX = -0.78 + Math.cos(t * 19) * 0.06;
        targetLeftElbowX = -0.88 + Math.sin(t * 22) * 0.1;
        targetRightElbowX = -0.88 + Math.cos(t * 21) * 0.1;
      } else if (st === 'browsing') {
        targetTorsoLean = 0.08;
        targetHeadPitch = 0.22 + Math.sin(t * 1.6) * 0.05;
        targetHeadYaw = Math.sin(t * 1.1) * 0.12;
        targetLeftShoulderX = -0.45;
        targetRightShoulderX = -0.45;
        targetLeftElbowX = -0.75;
        targetRightElbowX = -0.75;
      } else if (st === 'talking') {
        const amp = Math.max(0.18, this.mouthAmplitude);
        targetLeftShoulderX = -0.38 - amp * 0.32 * Math.sin(t * 4.5);
        targetRightShoulderX = -0.42 - amp * 0.36 * Math.cos(t * 4.2);
        targetLeftElbowX = -0.75;
        targetRightElbowX = -0.8;
        targetHeadYaw = Math.sin(t * 2.1) * 0.14;
      } else {
        targetHeadYaw = Math.sin(t * 0.85) * 0.16;
      }

      if (st !== 'planning_path') {
        this._avatarRadarRing.material.opacity = 0;
      }
      if (st !== 'inspecting') {
        this._inspectBeam.visible = false;
      }

      this._leftLeg.rotation.x += (targetLeftLeg - this._leftLeg.rotation.x) * damp;
      this._rightLeg.rotation.x += (targetRightLeg - this._rightLeg.rotation.x) * damp;
      this._leftArm.shoulder.rotation.x += (targetLeftShoulderX - this._leftArm.shoulder.rotation.x) * damp;
      this._rightArm.shoulder.rotation.x += (targetRightShoulderX - this._rightArm.shoulder.rotation.x) * damp;
      this._leftArm.elbow.rotation.x += (targetLeftElbowX - this._leftArm.elbow.rotation.x) * damp;
      this._rightArm.elbow.rotation.x += (targetRightElbowX - this._rightArm.elbow.rotation.x) * damp;
      this._avatarTorso.rotation.x += (targetTorsoLean - this._avatarTorso.rotation.x) * damp;
      this._avatarHead.rotation.x += (targetHeadPitch - this._avatarHead.rotation.x) * damp;
      this._avatarHead.rotation.y += (targetHeadYaw - this._avatarHead.rotation.y) * damp;
      this._avatarBody.position.y = bodyBob;

      const haloSpeed = (st === 'thinking' || st === 'planning_path') ? 4.4 : 1.1;
      this._haloOuter.rotation.z += dt * haloSpeed;
      this._haloInner.rotation.z -= dt * haloSpeed * 1.4;
      this._haloInner.rotation.y += dt * haloSpeed * 0.6;

      // Smoothly tint avatar hologram accent, luminous inner core & persona halo colors
      if (this._avatarColorCurrent && this._avatarColorTarget && this._personaColorCurrent && this._personaColorTarget) {
        this._avatarColorTarget.setHex(this._resolveAvatarColorHex(st));
        const colorStep = Math.min(1, dt * 7.5);
        this._personaColorCurrent.lerp(this._personaColorTarget, colorStep);
        this._avatarColorCurrent.lerp(this._avatarColorTarget, colorStep);

        if (this._avatarAccentMat) this._avatarAccentMat.color.copy(this._avatarColorCurrent);
        if (this._avatarInnerCoreMat) {
          this._avatarInnerCoreMat.color.copy(this._avatarColorCurrent);
          this._avatarInnerCoreMat.opacity = 0.48 + 0.14 * Math.sin(t * 3.2);
        }
        if (this._avatarGroundRing) this._avatarGroundRing.material.color.copy(this._avatarColorCurrent);
        if (this._avatarBeaconRing) {
          this._avatarBeaconRing.material.color.copy(this._personaColorCurrent);
          const bPhase = (t * 0.85) % 1;
          this._avatarBeaconRing.scale.setScalar(0.92 + bPhase * 0.58);
          this._avatarBeaconRing.material.opacity = (1 - bPhase) * 0.68;
        }
        if (this._avatarFloorGlow) {
          this._avatarFloorGlow.material.color.copy(this._personaColorCurrent);
          this._avatarFloorGlow.material.opacity = 0.14 + 0.06 * Math.sin(t * 2.8);
        }
        if (this._avatarLight) this._avatarLight.color.copy(this._avatarColorCurrent);
        if (this._avatarWireMat) this._avatarWireMat.color.copy(this._personaColorCurrent);
        if (this._haloOuter && this._haloOuter.material) this._haloOuter.material.color.copy(this._personaColorCurrent);
      }

      const amp = this.mouthAmplitude;
      const talkingBoost = st === 'talking' ? Math.max(amp, 0.12) : amp;
      for (let i = 0; i < this._mouthBars.length; i++) {
        const bar = this._mouthBars[i];
        const centerWeight = 1 - Math.abs(i - 2) * 0.22;
        const dynamicWave = 0.65 + 0.35 * Math.sin(t * 24 + i * 1.3);
        const scaleY = 1 + talkingBoost * 3.8 * centerWeight * dynamicWave;
        bar.scale.y = scaleY;
        if (talkingBoost > 0.08) {
          bar.material.color.setHex(0xf472b6);
        } else if (this._avatarColorCurrent) {
          bar.material.color.copy(this._avatarColorCurrent);
        } else {
          bar.material.color.setHex(this._resolveAvatarColorHex(st));
        }
      }

      if (this._highlightRing.visible) {
        this._highlightRing.rotation.z += dt * 1.2;
        this._highlightRing.material.opacity = 0.55 + 0.35 * Math.sin(t * 5.0);
      }
    }

    _updateLaptop(dt) {
      this._laptopOpenCurrent += (this._laptopOpenTarget - this._laptopOpenCurrent) * Math.min(1, dt * 6.5);
      const closedAngle = Math.PI / 2;
      const openAngle = -0.314;
      this._laptopLidPivot.rotation.x = closedAngle + (openAngle - closedAngle) * this._laptopOpenCurrent;
      this._laptopScreenLight.intensity = this._laptopOpenCurrent * 0.7;
    }

    _updatePathEffects(dt) {
      if (this._pathCurve && this._pathPulseBeads.length > 0) {
        for (let i = 0; i < this._pathPulseBeads.length; i++) {
          const bead = this._pathPulseBeads[i];
          bead.userData.phase = (bead.userData.phase + dt * 0.42) % 1;
          const pos = this._pathCurve.getPointAt(bead.userData.phase);
          bead.position.copy(pos);
        }
      }
      if (this._pathGoalRing) {
        const s = 0.92 + 0.16 * Math.sin(this._elapsed * 4.5);
        this._pathGoalRing.scale.set(s, s, 1);
      }
    }

    _updateCamera(dt) {
      const o = this._orbit;

      if (this.cameraMode === 'follow') {
        const backDist = 2.85;
        const behindTheta = this._avatarYaw + Math.PI + 0.36;
        o.desiredTarget.set(this._avatarPos.x, this._avatarPos.y + 1.12, this._avatarPos.z);
        o.desiredTheta = lerpAngle(o.desiredTheta, behindTheta, Math.min(1, dt * 4.8));
        o.desiredPhi = 1.09;
        o.desiredRadius = backDist;
      } else if (this.cameraMode === 'laptop') {
        this._aimCameraAtLaptop();
      }

      const smooth = Math.min(1, dt * 8.5);
      o.target.lerp(o.desiredTarget, smooth);
      o.theta = lerpAngle(o.theta, o.desiredTheta, smooth);
      o.phi += (o.desiredPhi - o.phi) * smooth;
      o.radius += (o.desiredRadius - o.radius) * smooth;

      const sinPhi = Math.sin(o.phi);
      const cx = o.target.x + o.radius * sinPhi * Math.sin(o.theta);
      const cy = o.target.y + o.radius * Math.cos(o.phi);
      const cz = o.target.z + o.radius * sinPhi * Math.cos(o.theta);

      this.camera.position.set(cx, Math.max(this.floorY + 0.14, cy), cz);
      this.camera.lookAt(o.target);
    }

    dispose() {
      if (this._rafId) cancelAnimationFrame(this._rafId);
      if (this._onResize) window.removeEventListener('resize', this._onResize);
      if (this.canvas && this._onContextLost) {
        this.canvas.removeEventListener('webglcontextlost', this._onContextLost, false);
      }
      if (this.canvas && this._onContextRestored) {
        this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored, false);
      }
      if (this.renderer && typeof this.renderer.dispose === 'function') {
        this.renderer.dispose();
      }
    }
  }

  global.RoomTwinScene = RoomTwinScene;
})(typeof window !== 'undefined' ? window : globalThis);
