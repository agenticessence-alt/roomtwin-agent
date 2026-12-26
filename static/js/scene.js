/* RoomTwin Agent — Three.js r128 3D Digital Twin, Embodied Avatar & Virtual Laptop */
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

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function lerpAngle(a, b, t) {
    let diff = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
    if (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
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

  class RoomTwinScene {
    constructor(canvas, options) {
      this.canvas = canvas;
      this.options = options || {};
      this.onCameraModeChange = this.options.onCameraModeChange || function () {};
      this.onPlaceLaptop = this.options.onPlaceLaptop || function () {};
      this.onAvatarPoseChange = this.options.onAvatarPoseChange || function () {};
      this.onObjectClick = this.options.onObjectClick || function () {};

      this.floorY = 0;
      this.agentState = 'idle';
      this.mouthAmplitude = 0;
      this.cameraMode = 'free';
      this.placementMode = false;
      this.gridVisible = false;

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
      this._avatarPos = new THREE.Vector3(0, 0, 1.35);
      this._avatarTargetPos = new THREE.Vector3(0, 0, 1.35);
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

      // Custom OrbitControls state
      this._orbit = {
        target: new THREE.Vector3(0, 0.85, 0),
        desiredTarget: new THREE.Vector3(0, 0.85, 0),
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

      this._raycaster = new THREE.Raycaster();
      this._pointerNDC = new THREE.Vector2();
      this._floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

      this._clock = new THREE.Clock();
      this._elapsed = 0;
      this._rafId = null;

      this._initThree();
      this._buildEnvironment();
      this._buildAvatar();
      this._buildVirtualLaptop();
      this._buildPlacementGhost();
      this._bindControls();
      this._startLoop();
    }

    _initThree() {
      const w = this.canvas.clientWidth || window.innerWidth;
      const h = this.canvas.clientHeight || window.innerHeight;

      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        powerPreference: 'high-performance'
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setSize(w, h, false);
      this.renderer.outputEncoding = THREE.sRGBEncoding;
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.15;

      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(0x040814);
      this.scene.fog = new THREE.FogExp2(0x040814, 0.036);

      this.camera = new THREE.PerspectiveCamera(50, w / Math.max(1, h), 0.05, 80);

      // Lighting
      const hemi = new THREE.HemisphereLight(0x88d8ff, 0x0b1224, 0.95);
      this.scene.add(hemi);

      const dir = new THREE.DirectionalLight(0xeef8ff, 0.85);
      dir.position.set(4.5, 8.0, 5.0);
      this.scene.add(dir);

      const cyanRim = new THREE.PointLight(0x00f0ff, 1.0, 14);
      cyanRim.position.set(-3.5, 2.8, 3.0);
      this.scene.add(cyanRim);

      const violetRim = new THREE.PointLight(0x8b5cf6, 0.85, 14);
      violetRim.position.set(3.5, 2.4, -3.2);
      this.scene.add(violetRim);

      // Dynamic groups
      this.pointCloudGroup = new THREE.Group();
      this.objectsGroup = new THREE.Group();
      this.gridOverlayGroup = new THREE.Group();
      this.gridOverlayGroup.visible = false;
      this.pathGroup = new THREE.Group();
      this.highlightRingGroup = new THREE.Group();

      this.scene.add(this.pointCloudGroup);
      this.scene.add(this.objectsGroup);
      this.scene.add(this.gridOverlayGroup);
      this.scene.add(this.pathGroup);
      this.scene.add(this.highlightRingGroup);

      this._onResize = () => {
        const nw = this.canvas.clientWidth || window.innerWidth;
        const nh = this.canvas.clientHeight || window.innerHeight;
        this.camera.aspect = nw / Math.max(1, nh);
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(nw, nh, false);
      };
      window.addEventListener('resize', this._onResize);
    }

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
        color: 0x101e38,
        metalness: 0.55,
        roughness: 0.35
      });
      const cyanGlowMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.92
      });
      const wireMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        wireframe: true,
        transparent: true,
        opacity: 0.28
      });

      this._avatarAccentMat = cyanGlowMat;
      this._avatarWireMat = wireMat;

      // Ground telemetry ring
      const groundRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.32, 0.014, 10, 40),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.72 })
      );
      groundRing.rotation.x = Math.PI / 2;
      groundRing.position.y = 0.015;
      root.add(groundRing);
      this._avatarGroundRing = groundRing;

      // Radar pulse ring for planning_path
      const radarRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.35, 0.012, 8, 40),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.0 })
      );
      radarRing.rotation.x = Math.PI / 2;
      radarRing.position.y = 0.02;
      root.add(radarRing);
      this._avatarRadarRing = radarRing;

      // Body group (allows subtle vertical bobbing during stride/idle)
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

        const knee = new THREE.Mesh(new THREE.SphereGeometry(0.058, 10, 8), cyanGlowMat);
        knee.position.y = -0.42;
        hip.add(knee);

        const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.054, 0.046, 0.36, 10), armorMat);
        shin.position.y = -0.60;
        hip.add(shin);

        const boot = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.19), armorMat);
        boot.position.set(0, -0.80, 0.035);
        hip.add(boot);

        const bootSole = new THREE.Mesh(new THREE.BoxGeometry(0.115, 0.016, 0.195), cyanGlowMat);
        bootSole.position.set(0, -0.832, 0.035);
        hip.add(bootSole);

        return hip;
      };

      this._leftLeg = buildLeg(-0.11);
      this._rightLeg = buildLeg(0.11);
      bodyGroup.add(this._leftLeg, this._rightLeg);

      // Pelvis
      const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.12, 0.18), armorMat);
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

      const chestWire = new THREE.Mesh(new THREE.BoxGeometry(0.385, 0.485, 0.235), wireMat);
      chestWire.position.y = 0.24;
      torsoGroup.add(chestWire);

      // Glowing chest core
      const core = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.058, 0.025, 16), cyanGlowMat);
      core.rotation.x = Math.PI / 2;
      core.position.set(0, 0.28, 0.112);
      torsoGroup.add(core);
      this._avatarCore = core;

      // Helper to build articulated arm with elbow pivot
      const buildArm = (xOffset) => {
        const shoulder = new THREE.Group();
        shoulder.position.set(xOffset, 0.42, 0);

        const joint = new THREE.Mesh(new THREE.SphereGeometry(0.056, 10, 8), cyanGlowMat);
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

        const wrist = new THREE.Mesh(new THREE.TorusGeometry(0.042, 0.008, 8, 16), cyanGlowMat);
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

      // Head group
      const headGroup = new THREE.Group();
      headGroup.position.set(0, 0.56, 0);
      torsoGroup.add(headGroup);
      this._avatarHead = headGroup;

      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.09, 10), armorMat);
      neck.position.y = -0.02;
      headGroup.add(neck);

      const skull = new THREE.Mesh(new THREE.SphereGeometry(0.135, 16, 14), armorMat);
      skull.scale.set(0.95, 1.08, 1.02);
      skull.position.y = 0.11;
      headGroup.add(skull);

      const skullWire = new THREE.Mesh(new THREE.SphereGeometry(0.146, 12, 10), wireMat);
      skullWire.scale.set(0.95, 1.08, 1.02);
      skullWire.position.y = 0.11;
      headGroup.add(skullWire);

      // Glowing visor
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.19, 0.052, 0.06), cyanGlowMat);
      visor.position.set(0, 0.135, 0.11);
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
          opacity: 0.85
        });
        const bar = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.012, 0.012), barMat);
        bar.position.x = i * 0.024;
        mouthGroup.add(bar);
        this._mouthBars.push(bar);
      }

      // Rotating Thinking Halo Rings
      const haloGroup = new THREE.Group();
      haloGroup.position.set(0, 0.30, 0);
      headGroup.add(haloGroup);
      this._haloGroup = haloGroup;

      const haloOuter = new THREE.Mesh(
        new THREE.TorusGeometry(0.20, 0.008, 8, 36),
        new THREE.MeshBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.72 })
      );
      haloOuter.rotation.x = Math.PI / 2;
      haloGroup.add(haloOuter);
      this._haloOuter = haloOuter;

      const haloInner = new THREE.Mesh(
        new THREE.TorusGeometry(0.14, 0.007, 8, 28),
        new THREE.MeshBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.65 })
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
        opacity: 0.24,
        side: THREE.DoubleSide,
        wireframe: true
      });
      this._inspectBeam = new THREE.Mesh(beamGeo, beamMat);
      this._inspectBeam.position.set(0, 0.135, 0.14);
      this._inspectBeam.visible = false;
      headGroup.add(this._inspectBeam);

      // Subtle avatar point light
      this._avatarLight = new THREE.PointLight(0x00f0ff, 0.65, 3.2);
      this._avatarLight.position.set(0, 1.35, 0.25);
      root.add(this._avatarLight);

      this.avatarGroup = root;
      this.scene.add(this.avatarGroup);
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

      // Glowing cyan/ROG perimeter trim on base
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
      // Keys grid
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 13; c++) {
          kbCtx.fillStyle = '#182744';
          kbCtx.fillRect(28 + c * 35, 24 + r * 36, 30, 28);
          kbCtx.strokeStyle = 'rgba(0, 240, 255, 0.55)';
          kbCtx.lineWidth = 1.5;
          kbCtx.strokeRect(28 + c * 35, 24 + r * 36, 30, 28);
        }
      }
      // Trackpad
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

      // Lid outer shell (hinged at bottom edge y=0, extends to y=+0.24 when upright)
      // At lidPivot.rotation.x = Math.PI/2, lid lies flat closed over keyboard (+Z).
      // At lidPivot.rotation.x = -0.22 (~103-108 deg open from closed), lid leans slightly back!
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

      // Start closed (Math.PI / 2 folds lid flat over +Z base)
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

      const x = 14, y = 18, w = 484, h = 92, r = 18;
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + w - r, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + r);
      ctx.lineTo(x + w, y + h - r);
      ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      ctx.lineTo(x + r, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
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
      const canvas = this._laptopCanvas;
      const ctx = canvas.getContext('2d');
      const W = canvas.width;
      const H = canvas.height;

      // Dark holographic OS background
      const grad = ctx.createLinearGradient(0, 0, W, H);
      grad.addColorStop(0, '#050c1e');
      grad.addColorStop(1, '#0b1836');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);

      // Top browser bar
      ctx.fillStyle = '#0c1a38';
      ctx.fillRect(0, 0, W, 72);
      ctx.strokeStyle = '#00f0ff';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(0, 72);
      ctx.lineTo(W, 72);
      ctx.stroke();

      // Window status dots
      ['#ff3b6b', '#ffb020', '#10b981'].forEach((col, idx) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(34 + idx * 28, 36, 8, 0, Math.PI * 2);
        ctx.fill();
      });

      // Address bar pill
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

        // Decorative holographic grid lines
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

      // Subtle scanlines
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

      // Prefer top surfaces of detected furniture (desk/table/etc.)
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

      // Fallback to room floor plane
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
      // Face toward room center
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

    // ---- Public Scene API ----

    setPlacementMode(enabled) {
      this.placementMode = Boolean(enabled);
      this._placementGhost.visible = false;
      document.body.classList.toggle('placing-laptop', this.placementMode);
    }

    setGridOverlayVisible(visible) {
      this.gridVisible = Boolean(visible);
      this.gridOverlayGroup.visible = this.gridVisible;
    }

    setCameraMode(mode) {
      const valid = ['free', 'follow', 'overview', 'laptop'];
      if (valid.indexOf(mode) === -1) return;
      this.cameraMode = mode;
      this.onCameraModeChange(mode);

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
      const lp = this.laptopGroup.position;
      const yaw = this.laptopGroup.rotation.y;
      // Screen faces local +Z of laptopGroup -> world normal is (sin(yaw), 0, cos(yaw))
      this._orbit.desiredTarget.set(lp.x, lp.y + 0.14, lp.z);
      this._orbit.desiredTheta = yaw;
      this._orbit.desiredPhi = 1.32;
      this._orbit.desiredRadius = 0.66;
    }

    setAgentState(state) {
      const norm = String(state || 'idle').toLowerCase();
      this.agentState = norm;
      const hex = STATE_COLORS[norm] || 0x00f0ff;
      if (this._avatarAccentMat) this._avatarAccentMat.color.setHex(hex);
      if (this._avatarGroundRing) this._avatarGroundRing.material.color.setHex(hex);
      if (this._avatarLight) this._avatarLight.color.setHex(hex);

      if (norm === 'opening_laptop' || norm === 'typing' || norm === 'browsing') {
        this._laptopOpenTarget = 1;
      }
      if (norm !== 'inspecting') {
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
        this.avatarGroup.position.copy(this._avatarPos);
        this.avatarGroup.rotation.y = this._avatarYaw;
      } else if (!this._isMovingAlongPath) {
        // Gentle glide to target pose if not currently following a multi-waypoint A* path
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
        .map((p) => new THREE.Vector3(
          Number(p[0]) || 0,
          p.length >= 3 && Number.isFinite(Number(p[1])) ? Number(p[1]) : this.floorY,
          Number(p.length >= 3 ? p[2] : p[1]) || 0
        ));

      if (pts.length === 0) return;

      this.setPlannedPath(pts);

      // Start walking from second waypoint if first is very close to current pos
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
        if (p instanceof THREE.Vector3) {
          return new THREE.Vector3(p.x, this.floorY + 0.045, p.z);
        }
        return new THREE.Vector3(
          Number(p[0]) || 0,
          this.floorY + 0.045,
          Number(p.length >= 3 ? p[2] : p[1]) || 0
        );
      });

      // Deduplicate near-identical consecutive points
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

      // Glowing outer halo line
      const linePts = curve.getPoints(Math.max(32, clean.length * 12));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(linePts);
      const lineMat = new THREE.LineBasicMaterial({ color: 0xa5f3fc, transparent: true, opacity: 0.95 });
      this.pathGroup.add(new THREE.Line(lineGeo, lineMat));

      // Animated energy beads traveling along the A* path
      const beadGeo = new THREE.SphereGeometry(0.042, 10, 8);
      const beadMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
      for (let i = 0; i < 5; i++) {
        const bead = new THREE.Mesh(beadGeo, beadMat);
        bead.userData.phase = i / 5;
        this.pathGroup.add(bead);
        this._pathPulseBeads.push(bead);
      }

      // Goal marker ring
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
      this.laptopGroup.position.set(
        this._laptopPose.position[0],
        this._laptopPose.position[1],
        this._laptopPose.position[2]
      );
      this.laptopGroup.rotation.y = this._laptopPose.yaw;
      if (this.cameraMode === 'laptop') {
        this._aimCameraAtLaptop();
      }
    }

    openLaptop(open) {
      this._laptopOpenTarget = open === false ? 0 : 1;
    }

    updateLaptopScreen(payload) {
      this._laptopScreenData = payload || null;
      this._laptopOpenTarget = 1;
      this._renderLaptopCanvas(payload);
    }

    highlightObject(idOrName, info) {
      // Reset previous highlight
      this._objectEntries.forEach((entry) => {
        entry.lineMat.color.setHex(entry.defaultColor);
        entry.lineMat.opacity = 0.72;
        entry.fillMat.opacity = 0.05;
      });

      const key = String(idOrName || '').toLowerCase();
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

      // Clear previous point cloud, boxes, occupancy grid, and any planned A* path
      [this.pointCloudGroup, this.objectsGroup, this.gridOverlayGroup].forEach((grp) => {
        while (grp.children.length > 0) {
          const child = grp.children[0];
          grp.remove(child);
          disposeObject3D(child);
        }
      });
      this.setPlannedPath([]);
      this._objectEntries.clear();
      this._objectHitMeshes = [];
      this._highlightedId = null;
      this._inspectTargetPos = null;
      this._highlightRing.visible = false;

      // Determine floor Y
      const occ = sceneData.occupancy_grid || sceneData.occupancy || null;
      this.floorY = typeof sceneData.floor_y === 'number'
        ? sceneData.floor_y
        : (occ && typeof occ.floor_y === 'number' ? occ.floor_y : 0);
      this._floorPlane.constant = -this.floorY;
      this._baseFloorMesh.position.y = this.floorY - 0.008;
      this._refGrid.position.y = this.floorY - 0.002;

      // 1. Load colored 3D room point cloud
      const pointsPayload = sceneData.points || sceneData.scene_points || null;
      this._buildPointCloud(pointsPayload);

      // 2. Load detected semantic 3D bounding boxes & labels
      const objectsList =
        (sceneData.objects && Array.isArray(sceneData.objects.objects) && sceneData.objects.objects) ||
        (Array.isArray(sceneData.objects) ? sceneData.objects : []) ||
        (sceneData.scene_objects && Array.isArray(sceneData.scene_objects.objects) ? sceneData.scene_objects.objects : []);
      this._buildObjectBoxes(objectsList);

      // 3. Load 2D occupancy grid overlay
      if (occ) {
        this._buildOccupancyOverlay(occ);
      }

      // 4. Position virtual laptop
      const laptopPose =
        sceneData.laptop_pose ||
        (sceneData.objects && sceneData.objects.laptop_pose) ||
        (sceneData.scene_objects && sceneData.scene_objects.laptop_pose) ||
        null;
      if (laptopPose && Array.isArray(laptopPose.position)) {
        this.setLaptopPose(laptopPose.position, laptopPose.yaw || 0);
      }

      // 5. Sync avatar initial pose if provided
      const initPose = sceneData.avatar_pose || sceneData.agent_pose || sceneData.default_avatar_pose || null;
      if (initPose && Array.isArray(initPose.position)) {
        this.setAvatarPose(initPose.position, initPose.yaw || 0, true);
      } else {
        this._avatarPos.y = this.floorY;
        this.avatarGroup.position.y = this.floorY;
      }

      // Frame nicely if first load
      if (this.cameraMode === 'overview') {
        this.setCameraMode('overview');
      }
    }

    _buildPointCloud(payload) {
      if (!payload) return;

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

      if (!flatPos || flatPos.length < 3) return;

      const count = Math.floor(flatPos.length / 3);
      if (!flatCol || flatCol.length < count * 3) {
        flatCol = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) {
          flatCol[i * 3] = 0.25;
          flatCol[i * 3 + 1] = 0.8;
          flatCol[i * 3 + 2] = 0.95;
        }
      } else {
        // Auto-normalize if RGB values are in 0..255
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

      // Compute bounds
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

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(flatPos, 3));
      geo.setAttribute('color', new THREE.Float32BufferAttribute(flatCol, 3));

      const mat = new THREE.PointsMaterial({
        size: 0.044,
        vertexColors: true,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.94
      });

      const cloud = new THREE.Points(geo, mat);
      this.pointCloudGroup.add(cloud);
    }

    _buildObjectBoxes(objects) {
      if (!Array.isArray(objects)) return;

      const palette = [0x00f0ff, 0x8b5cf6, 0x38bdf8, 0x10b981, 0x60a5fa];

      objects.forEach((obj, idx) => {
        if (!obj) return;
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
          // If position.y looks like floor base (0) for a tall object, lift center to h/2
          if (!Number.isFinite(cy) || (cy <= this.floorY + 0.02 && h > 0.25)) {
            cy = this.floorY + h * 0.5;
          }
        } else if (Array.isArray(obj.bbox_min) && Array.isArray(obj.bbox_max)) {
          cx = (obj.bbox_min[0] + obj.bbox_max[0]) * 0.5;
          cy = (obj.bbox_min[1] + obj.bbox_max[1]) * 0.5;
          cz = (obj.bbox_min[2] + obj.bbox_max[2]) * 0.5;
        }

        const isLaptop = String(obj.label || name).toLowerCase().includes('laptop');
        const defaultColor = isLaptop ? 0x8b5cf6 : palette[idx % palette.length];

        const boxGeo = new THREE.BoxGeometry(w, h, d);
        const edgesGeo = new THREE.EdgesGeometry(boxGeo);
        const lineMat = new THREE.LineBasicMaterial({
          color: defaultColor,
          transparent: true,
          opacity: isLaptop ? 0.45 : 0.72
        });
        const wire = new THREE.LineSegments(edgesGeo, lineMat);
        wire.position.set(cx, cy, cz);
        this.objectsGroup.add(wire);

        // Faint translucent hit volume for clicking & laptop placement on desk/table
        const fillMat = new THREE.MeshBasicMaterial({
          color: defaultColor,
          transparent: true,
          opacity: 0.05,
          depthWrite: false
        });
        const hitMesh = new THREE.Mesh(boxGeo, fillMat);
        hitMesh.position.set(cx, cy, cz);
        hitMesh.userData.objectInfo = obj;
        hitMesh.userData.topY = cy + h * 0.5;
        this.objectsGroup.add(hitMesh);
        if (!isLaptop) {
          this._objectHitMeshes.push(hitMesh);
        }

        // Crisp floating label sprite
        const dimText = w.toFixed(1) + 'x' + h.toFixed(1) + 'm';
        const label = this._createLabelSprite(name + ' (' + dimText + ')', '#' + defaultColor.toString(16).padStart(6, '0'));
        label.position.set(cx, cy + h * 0.5 + 0.18, cz);
        label.scale.set(0.86, 0.215, 1);
        this.objectsGroup.add(label);

        this._objectEntries.set(id.toLowerCase(), {
          idLower: id.toLowerCase(),
          nameLower: String(name).toLowerCase(),
          labelLower: String(obj.label || name).toLowerCase(),
          defaultColor,
          lineMat,
          fillMat,
          center: new THREE.Vector3(cx, cy, cz),
          size: new THREE.Vector3(w, h, d)
        });
      });
    }

    _buildOccupancyOverlay(occ) {
      const grid = occ.grid;
      if (!Array.isArray(grid) || grid.length === 0 || !Array.isArray(grid[0])) return;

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
          if (val === 1 || val === true) {
            ctx.fillStyle = 'rgba(255, 59, 107, 0.50)';
          } else {
            ctx.fillStyle = 'rgba(16, 185, 129, 0.18)';
          }
          ctx.fillRect(c * cellPx, r * cellPx, cellPx - 1, cellPx - 1);
        }
      }

      const tex = new THREE.CanvasTexture(canvas);
      tex.magFilter = THREE.NearestFilter;
      tex.minFilter = THREE.LinearFilter;

      const worldW = cols * res;
      const worldH = rows * res;

      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(worldW, worldH),
        new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.92,
          depthWrite: false,
          side: THREE.DoubleSide
        })
      );
      plane.rotation.x = -Math.PI / 2;
      plane.position.set(originX + worldW * 0.5, this.floorY + 0.016, originZ + worldH * 0.5);
      this.gridOverlayGroup.add(plane);
    }

    // ---- Animation Loop ----

    _startLoop() {
      const tick = () => {
        this._rafId = requestAnimationFrame(tick);
        const dt = Math.min(0.05, this._clock.getDelta());
        this._elapsed += dt;

        this._updateAvatar(dt);
        this._updateLaptop(dt);
        this._updatePathEffects(dt);
        this._updateCamera(dt);

        this.renderer.render(this.scene, this.camera);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _updateAvatar(dt) {
      const t = this._elapsed;
      let moving = false;

      // 1. Follow A* waypoints smoothly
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
        // Smoothly orient toward target yaw when stationary
        this._avatarYaw = lerpAngle(this._avatarYaw, this._avatarTargetYaw, Math.min(1, dt * 7));
      }

      this.avatarGroup.position.copy(this._avatarPos);
      this.avatarGroup.rotation.y = this._avatarYaw;

      if (t - this._lastPoseBroadcast > 0.25) {
        this._lastPoseBroadcast = t;
        this.onAvatarPoseChange({
          position: [this._avatarPos.x, this._avatarPos.y, this._avatarPos.z],
          yaw: this._avatarYaw
        });
      }

      // 2. Articulated limb & state-specific animations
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
        // Expanding floor radar pulse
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
        // idle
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

      // Halo rings rotation speed scales with cognitive state
      const haloSpeed = (st === 'thinking' || st === 'planning_path') ? 4.4 : 1.1;
      this._haloOuter.rotation.z += dt * haloSpeed;
      this._haloInner.rotation.z -= dt * haloSpeed * 1.4;
      this._haloInner.rotation.y += dt * haloSpeed * 0.6;

      // Animated mouth / vocal equalizer bars
      const amp = this.mouthAmplitude;
      const talkingBoost = st === 'talking' ? Math.max(amp, 0.12) : amp;
      for (let i = 0; i < this._mouthBars.length; i++) {
        const bar = this._mouthBars[i];
        const centerWeight = 1 - Math.abs(i - 2) * 0.22;
        const dynamicWave = 0.65 + 0.35 * Math.sin(t * 24 + i * 1.3);
        const scaleY = 1 + talkingBoost * 3.8 * centerWeight * dynamicWave;
        bar.scale.y = scaleY;
        bar.material.color.setHex(talkingBoost > 0.08 ? 0xf472b6 : (STATE_COLORS[st] || 0x00f0ff));
      }

      // Highlight ring gentle pulse
      if (this._highlightRing.visible) {
        this._highlightRing.rotation.z += dt * 1.2;
        this._highlightRing.material.opacity = 0.55 + 0.35 * Math.sin(t * 5.0);
      }
    }

    _updateLaptop(dt) {
      // Smooth lid hinge: 0 => closed (Math.PI / 2), 1 => open 108 deg (-0.314 rad past vertical)
      this._laptopOpenCurrent += (this._laptopOpenTarget - this._laptopOpenCurrent) * Math.min(1, dt * 6.5);
      const closedAngle = Math.PI / 2;
      const openAngle = -0.314; // 108 degrees open from closed flat position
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
        const backDist = 2.65;
        const behindTheta = this._avatarYaw + Math.PI + 0.28;
        o.desiredTarget.set(this._avatarPos.x, this._avatarPos.y + 1.05, this._avatarPos.z);
        o.desiredTheta = lerpAngle(o.desiredTheta, behindTheta, Math.min(1, dt * 4.5));
        o.desiredPhi = 1.12;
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
      window.removeEventListener('resize', this._onResize);
      this.renderer.dispose();
    }
  }

  global.RoomTwinScene = RoomTwinScene;
})(window);
