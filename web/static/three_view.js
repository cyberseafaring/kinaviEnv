/**
 * Three.js 3D perspective navigation view for waterwayEnv.
 *
 * Provides a chase-camera behind-and-above the ego ship,
 * rendering the same WebPayload JSON that drives the MapLibre 2D view.
 *
 * Coordinate mapping:
 *   Waterway: x = east, y = north (meters)
 *   Three.js: X = east, Y = up,   Z = south  (Y-up)
 *
 * Usage:
 *   const view = new WaterwayThreeView('threeContainer');
 *   view.update(payload);   // same WebPayload from WebSocket
 */

import * as THREE from 'https://unpkg.com/three@0.168.0/build/three.module.js';

/* =========================================================
 * Helpers
 * ========================================================= */

/** Convert waterway local coords (x=east, y=north) to Three.js (X=east, Y=up, Z=south). */
function localToThree(x, y) {
    return new THREE.Vector3(x, 0, -y);
}

/** Nautical heading (0=N, CW) to Three.js Y rotation. */
function headingToRotationY(headingDeg) {
    return -headingDeg * Math.PI / 180;
}

/** Color by CPA distance. */
function targetColor(distance) {
    if (distance > 500) return 0x00ff88;   // green  – safe
    if (distance > 200) return 0xffaa00;   // orange – caution
    return 0xff4444;                        // red    – danger
}

/* =========================================================
 * WaterwayThreeView class
 * ========================================================= */

class WaterwayThreeView {
    /**
     * @param {string} containerId  DOM id of the container div
     */
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        if (!this.container) throw new Error(`Container #${containerId} not found`);

        // ── Renderer ──
        this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.setClearColor(0x0a1628);
        this.renderer.setSize(this.container.clientWidth, this.container.clientHeight);
        this.container.appendChild(this.renderer.domElement);

        // ── Scene ──
        this.scene = new THREE.Scene();
        this.scene.fog = new THREE.FogExp2(0x0a1628, 0.00008);

        // ── Camera ──
        const aspect = this.container.clientWidth / this.container.clientHeight;
        this.camera = new THREE.PerspectiveCamera(55, aspect, 1, 30000);
        this.camera.position.set(0, 90, 120);

        // ── Lights ──
        this._initLights();

        // ── Scene objects ──
        this._initWater();
        this._initEgo();
        this._initTargetPool(60);
        this._initBoundary();
        this._initRoute();
        this._initTrajectory();
        this._initForwardGuidance();
        this._initGoalMarker();

        // ── Camera chase state ──
        this._cameraTarget = new THREE.Vector3();
        this._cameraLookAt = new THREE.Vector3();
        this._egoPos = new THREE.Vector3();
        this._egoHeadingDeg = 0;
        this._egoSpeed = 0;

        // ── Resize handling ──
        this._resizeObserver = new ResizeObserver(() => this._onResize());
        this._resizeObserver.observe(this.container);

        // ── Animation ──
        this._animationId = null;
        this._startLoop();
    }

    /* =========================================================
     * Lights
     * ========================================================= */
    _initLights() {
        const ambient = new THREE.AmbientLight(0x556677, 0.8);
        this.scene.add(ambient);

        const dir = new THREE.DirectionalLight(0xddeeff, 1.2);
        dir.position.set(200, 500, 200);
        this.scene.add(dir);

        const hemi = new THREE.HemisphereLight(0x99bbff, 0x223344, 0.5);
        this.scene.add(hemi);
    }

    /* =========================================================
     * Water surface with grid shader
     * ========================================================= */
    _initWater() {
        const waterGeo = new THREE.PlaneGeometry(20000, 20000);
        const waterMat = new THREE.ShaderMaterial({
            uniforms: {
                uColor: { value: new THREE.Color(0x0c1a30) },
                uGridColor: { value: new THREE.Color(0x264060) },
                uGridSpacing: { value: 50.0 },
                uCamPos: { value: new THREE.Vector3() },
            },
            vertexShader: /* glsl */ `
                varying vec3 vWorldPos;
                void main() {
                    vec4 wp = modelMatrix * vec4(position, 1.0);
                    vWorldPos = wp.xyz;
                    gl_Position = projectionMatrix * viewMatrix * wp;
                }
            `,
            fragmentShader: /* glsl */ `
                uniform vec3 uColor;
                uniform vec3 uGridColor;
                uniform float uGridSpacing;
                uniform vec3 uCamPos;
                varying vec3 vWorldPos;
                void main() {
                    float dist = length(vWorldPos.xz - uCamPos.xz);
                    float fade = 1.0 - smoothstep(1200.0, 5000.0, dist);
                    // grid lines
                    vec2 gv = abs(fract(vWorldPos.xz / uGridSpacing) - 0.5);
                    float line = 1.0 - smoothstep(0.0, 0.04, min(gv.x, gv.y));
                    vec3 col = mix(uColor, uGridColor, line * fade * 0.7);
                    gl_FragColor = vec4(col, 1.0);
                }
            `,
        });
        const water = new THREE.Mesh(waterGeo, waterMat);
        water.rotation.x = -Math.PI / 2;
        water.name = 'water';
        this.scene.add(water);
        this._waterMat = waterMat;
    }

    /* =========================================================
     * Ego ship (extruded shape)
     * ========================================================= */
    _initEgo() {
        // Default hull shape (will be updated from payload)
        const shape = new THREE.Shape();
        shape.moveTo(0, 55);
        shape.lineTo(12, 15);
        shape.lineTo(12, -40);
        shape.lineTo(-12, -40);
        shape.lineTo(-12, 15);
        shape.closePath();

        const extrudeSettings = { depth: 8, bevelEnabled: false };
        const geo = new THREE.ExtrudeGeometry(shape, extrudeSettings);
        geo.rotateX(-Math.PI / 2); // lay flat
        geo.translate(0, 3, 0);    // lift above water

        const mat = new THREE.MeshPhongMaterial({
            color: 0x00ff88,
            emissive: 0x00aa44,
            emissiveIntensity: 0.3,
            shininess: 80,
        });
        this._egoMesh = new THREE.Mesh(geo, mat);
        this._egoMesh.name = 'ego';
        this.scene.add(this._egoMesh);
        this._egoShapeBuilt = false;
    }

    /**
     * Rebuild ego geometry from payload shape points (once).
     */
    _buildEgoShape(shapePayload) {
        if (this._egoShapeBuilt) return;
        if (!shapePayload || !shapePayload.points || shapePayload.points.length < 3) return;

        const pts = shapePayload.points;
        const shape = new THREE.Shape();
        shape.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) {
            shape.lineTo(pts[i][0], pts[i][1]);
        }
        shape.closePath();

        const geo = new THREE.ExtrudeGeometry(shape, { depth: 6, bevelEnabled: false });
        geo.rotateX(-Math.PI / 2);
        geo.translate(0, 3, 0);

        this._egoMesh.geometry.dispose();
        this._egoMesh.geometry = geo;
        this._egoShapeBuilt = true;
    }

    /* =========================================================
     * Target ship pool (reusable meshes + beacon markers)
     * ========================================================= */
    _initTargetPool(count) {
        this._targetPool = [];

        // Shared geometry: hull (larger for visibility)
        const shape = new THREE.Shape();
        shape.moveTo(0, 45);
        shape.lineTo(10, 12);
        shape.lineTo(10, -35);
        shape.lineTo(-10, -35);
        shape.lineTo(-10, 12);
        shape.closePath();

        const geo = new THREE.ExtrudeGeometry(shape, { depth: 8, bevelEnabled: false });
        geo.rotateX(-Math.PI / 2);
        geo.translate(0, 2, 0);
        this._targetGeo = geo;

        // Beacon geometry: tall vertical cylinder above each target
        const beaconGeo = new THREE.CylinderGeometry(2, 2, 60, 8);
        beaconGeo.translate(0, 35, 0); // Position above the ship

        // Ring geometry: flat ring on water around each target
        const ringGeo = new THREE.RingGeometry(20, 28, 24);
        ringGeo.rotateX(-Math.PI / 2);

        for (let i = 0; i < count; i++) {
            const group = new THREE.Group();
            group.visible = false;
            group.name = `target_${i}`;

            // Hull mesh
            const hullMat = new THREE.MeshPhongMaterial({
                color: 0x00ff88,
                emissive: 0x002200,
                emissiveIntensity: 0.4,
                shininess: 40,
            });
            const hull = new THREE.Mesh(geo, hullMat);
            hull.name = 'hull';
            group.add(hull);

            // Beacon pillar (tall vertical marker)
            const beaconMat = new THREE.MeshBasicMaterial({
                color: 0x00ff88,
                transparent: true,
                opacity: 0.7,
            });
            const beacon = new THREE.Mesh(beaconGeo, beaconMat);
            beacon.name = 'beacon';
            group.add(beacon);

            // Water ring (flat ring on surface)
            const ringMat = new THREE.MeshBasicMaterial({
                color: 0x00ff88,
                transparent: true,
                opacity: 0.4,
                side: THREE.DoubleSide,
            });
            const ring = new THREE.Mesh(ringGeo, ringMat);
            ring.position.y = 0.3;
            ring.name = 'ring';
            group.add(ring);

            this.scene.add(group);
            this._targetPool.push(group);
        }
    }

    /* =========================================================
     * Boundary (line + low wall)
     * ========================================================= */
    _initBoundary() {
        // Line
        const lineMat = new THREE.LineBasicMaterial({ color: 0x5599cc, linewidth: 2 });
        const lineGeo = new THREE.BufferGeometry();
        this._boundaryLine = new THREE.LineLoop(lineGeo, lineMat);
        this._boundaryLine.name = 'boundary_line';
        this.scene.add(this._boundaryLine);

        // Wall mesh (thin vertical extrusion along boundary)
        this._boundaryWall = null;
    }

    _updateBoundary(boundary) {
        if (!boundary || !boundary.vertices || boundary.vertices.length < 2) return;

        const verts = boundary.vertices;
        const positions = [];
        for (const v of verts) {
            const p = localToThree(v[0], v[1]);
            positions.push(p.x, 1.5, p.z);
        }
        this._boundaryLine.geometry.dispose();
        this._boundaryLine.geometry = new THREE.BufferGeometry();
        this._boundaryLine.geometry.setAttribute(
            'position',
            new THREE.Float32BufferAttribute(positions, 3)
        );

        // Build wall geometry
        if (this._boundaryWall) {
            this.scene.remove(this._boundaryWall);
            this._boundaryWall.geometry.dispose();
            this._boundaryWall.material.dispose();
        }

        const wallHeight = 3;
        const wallPositions = [];
        const wallIndices = [];
        for (let i = 0; i < verts.length; i++) {
            const p = localToThree(verts[i][0], verts[i][1]);
            wallPositions.push(p.x, 0, p.z);
            wallPositions.push(p.x, wallHeight, p.z);
        }
        for (let i = 0; i < verts.length; i++) {
            const next = (i + 1) % verts.length;
            const a = i * 2, b = i * 2 + 1, c = next * 2, d = next * 2 + 1;
            wallIndices.push(a, c, b, b, c, d);
        }
        const wallGeo = new THREE.BufferGeometry();
        wallGeo.setAttribute('position', new THREE.Float32BufferAttribute(wallPositions, 3));
        wallGeo.setIndex(wallIndices);
        wallGeo.computeVertexNormals();

        const wallMat = new THREE.MeshPhongMaterial({
            color: 0x5599cc,
            emissive: 0x224466,
            emissiveIntensity: 0.3,
            transparent: true,
            opacity: 0.35,
            side: THREE.DoubleSide,
        });
        this._boundaryWall = new THREE.Mesh(wallGeo, wallMat);
        this._boundaryWall.name = 'boundary_wall';
        this.scene.add(this._boundaryWall);
    }

    /* =========================================================
     * Route (dashed line through waypoints)
     * ========================================================= */
    _initRoute() {
        const mat = new THREE.LineDashedMaterial({
            color: 0xffe68c,
            dashSize: 12,
            gapSize: 6,
            linewidth: 1,
        });
        const geo = new THREE.BufferGeometry();
        this._routeLine = new THREE.Line(geo, mat);
        this._routeLine.name = 'route';
        this.scene.add(this._routeLine);
    }

    _updateRoute(route) {
        if (!route || !route.waypoints || route.waypoints.length < 2) {
            this._routeLine.visible = false;
            return;
        }
        const positions = [];
        for (const wp of route.waypoints) {
            const p = localToThree(wp[0], wp[1]);
            positions.push(p.x, 1.0, p.z);
        }
        this._routeLine.geometry.dispose();
        this._routeLine.geometry = new THREE.BufferGeometry();
        this._routeLine.geometry.setAttribute(
            'position',
            new THREE.Float32BufferAttribute(positions, 3)
        );
        this._routeLine.computeLineDistances();
        this._routeLine.visible = true;
    }

    /* =========================================================
     * Trajectory (past ego positions)
     * ========================================================= */
    _initTrajectory() {
        const mat = new THREE.LineBasicMaterial({
            color: 0x00ffc0,
            transparent: true,
            opacity: 0.7,
            linewidth: 2,
        });
        const geo = new THREE.BufferGeometry();
        this._trajectoryLine = new THREE.Line(geo, mat);
        this._trajectoryLine.name = 'trajectory';
        this.scene.add(this._trajectoryLine);
    }

    _updateTrajectory(trajectory) {
        if (!trajectory || trajectory.length < 2) {
            this._trajectoryLine.visible = false;
            return;
        }
        const positions = [];
        for (const pt of trajectory) {
            const p = localToThree(pt[0], pt[1]);
            positions.push(p.x, 0.5, p.z);
        }
        this._trajectoryLine.geometry.dispose();
        this._trajectoryLine.geometry = new THREE.BufferGeometry();
        this._trajectoryLine.geometry.setAttribute(
            'position',
            new THREE.Float32BufferAttribute(positions, 3)
        );
        this._trajectoryLine.visible = true;
    }

    /* =========================================================
     * Forward guidance line
     * ========================================================= */
    _initForwardGuidance() {
        const mat = new THREE.LineDashedMaterial({
            color: 0x00ffc0,
            transparent: true,
            opacity: 0.35,
            dashSize: 8,
            gapSize: 8,
        });
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3));
        this._guidanceLine = new THREE.Line(geo, mat);
        this._guidanceLine.name = 'guidance';
        this.scene.add(this._guidanceLine);
    }

    _updateForwardGuidance(egoX, egoY, headingDeg, speed) {
        const len = Math.max(700, speed * 180);
        const rad = headingDeg * Math.PI / 180;
        const dx = Math.sin(rad) * len;
        const dy = Math.cos(rad) * len;

        const startP = localToThree(egoX, egoY);
        const endP = localToThree(egoX + dx, egoY + dy);

        const positions = new Float32Array([
            startP.x, 2.0, startP.z,
            endP.x, 2.0, endP.z,
        ]);
        this._guidanceLine.geometry.setAttribute(
            'position',
            new THREE.Float32BufferAttribute(positions, 3)
        );
        this._guidanceLine.geometry.attributes.position.needsUpdate = true;
        this._guidanceLine.computeLineDistances();
    }

    /* =========================================================
     * Goal marker (pulsing ring)
     * ========================================================= */
    _initGoalMarker() {
        const geo = new THREE.RingGeometry(12, 16, 32);
        geo.rotateX(-Math.PI / 2);
        const mat = new THREE.MeshBasicMaterial({
            color: 0xffe68c,
            transparent: true,
            opacity: 0.7,
            side: THREE.DoubleSide,
        });
        this._goalMarker = new THREE.Mesh(geo, mat);
        this._goalMarker.position.y = 0.5;
        this._goalMarker.name = 'goal';
        this.scene.add(this._goalMarker);
    }

    _updateGoalMarker(goal) {
        if (!goal || !goal.position) {
            this._goalMarker.visible = false;
            return;
        }
        const p = localToThree(goal.position[0], goal.position[1]);
        this._goalMarker.position.x = p.x;
        this._goalMarker.position.z = p.z;
        this._goalMarker.visible = true;

        // Pulse animation
        const t = performance.now() / 1000;
        const scale = 1.0 + 0.2 * Math.sin(t * 2.5);
        this._goalMarker.scale.set(scale, 1, scale);
        this._goalMarker.material.opacity = 0.5 + 0.25 * Math.sin(t * 2.5);
    }

    /* =========================================================
     * Main update (called with each WebPayload)
     * ========================================================= */
    update(payload) {
        if (!payload || !payload.ego) return;

        const ego = payload.ego;
        const headingDeg = ego.heading_deg_nautical ?? ego.heading_deg ?? 0;
        const egoX = ego.position[0];
        const egoY = ego.position[1];
        const speed = ego.speed || 0;

        // ── Ego shape (rebuild once) ──
        this._buildEgoShape(ego.shape);

        // ── Ego position & heading ──
        const egoP = localToThree(egoX, egoY);
        this._egoMesh.position.copy(egoP);
        this._egoMesh.rotation.y = headingToRotationY(headingDeg);

        // Store for camera
        this._egoPos.copy(egoP);
        this._egoHeadingDeg = headingDeg;
        this._egoSpeed = speed;

        // ── Targets ──
        const targets = Array.isArray(payload.targets) ? payload.targets : [];
        for (let i = 0; i < this._targetPool.length; i++) {
            const group = this._targetPool[i];
            if (i < targets.length) {
                const t = targets[i];
                const tp = localToThree(t.position[0], t.position[1]);
                group.position.copy(tp);
                const tHeading = t.heading_deg_nautical ?? t.heading_deg ?? 0;

                const dist = t.distance || 9999;
                const col = targetColor(dist);

                // Hull: rotate by heading
                const hull = group.getObjectByName('hull');
                if (hull) {
                    hull.rotation.y = headingToRotationY(tHeading);
                    hull.material.color.setHex(col);
                    hull.material.emissive.setHex(col);
                    hull.material.emissiveIntensity = dist < 500 ? 0.6 : 0.3;
                }

                // Beacon pillar: color by risk
                const beacon = group.getObjectByName('beacon');
                if (beacon) {
                    beacon.material.color.setHex(col);
                    beacon.material.opacity = dist < 1000 ? 0.8 : 0.5;
                }

                // Water ring: color by risk, pulse for close targets
                const ring = group.getObjectByName('ring');
                if (ring) {
                    ring.material.color.setHex(col);
                    ring.material.opacity = dist < 500 ? 0.6 : 0.3;
                }

                // Distance-based scaling: make far targets larger so they remain visible
                const scaleFactor = Math.max(1.0, dist / 400);
                group.scale.set(scaleFactor, scaleFactor, scaleFactor);

                group.visible = true;
            } else {
                group.visible = false;
            }
        }

        // ── Boundary ──
        this._updateBoundary(payload.boundary);

        // ── Route ──
        this._updateRoute(payload.route);

        // ── Trajectory ──
        this._updateTrajectory(payload.trajectory);

        // ── Forward guidance ──
        this._updateForwardGuidance(egoX, egoY, headingDeg, speed);

        // ── Goal ──
        this._updateGoalMarker(payload.goal);
    }

    /* =========================================================
     * Chase camera
     * ========================================================= */
    _updateCamera() {
        const headRad = this._egoHeadingDeg * Math.PI / 180;

        // Camera behind ego
        const behindDist = 80;
        const cameraHeight = 55;
        const camX = this._egoPos.x - Math.sin(headRad) * behindDist;
        const camZ = this._egoPos.z + Math.cos(headRad) * behindDist;

        this._cameraTarget.set(camX, cameraHeight, camZ);

        // Look-at: ahead of ego
        const aheadDist = 60;
        const lookX = this._egoPos.x + Math.sin(headRad) * aheadDist;
        const lookZ = this._egoPos.z - Math.cos(headRad) * aheadDist;
        this._cameraLookAt.set(lookX, 3, lookZ);

        // Smooth lerp
        this.camera.position.lerp(this._cameraTarget, 0.08);
        this.camera.lookAt(this._cameraLookAt);

        // Update water shader camera position
        if (this._waterMat) {
            this._waterMat.uniforms.uCamPos.value.copy(this.camera.position);
        }
    }

    /* =========================================================
     * Animation loop
     * ========================================================= */
    _startLoop() {
        const animate = () => {
            this._animationId = requestAnimationFrame(animate);
            this._updateCamera();

            // Pulse goal marker continuously
            if (this._goalMarker && this._goalMarker.visible) {
                const t = performance.now() / 1000;
                const scale = 1.0 + 0.2 * Math.sin(t * 2.5);
                this._goalMarker.scale.set(scale, 1, scale);
                this._goalMarker.material.opacity = 0.5 + 0.25 * Math.sin(t * 2.5);
            }

            this.renderer.render(this.scene, this.camera);
        };
        animate();
    }

    /* =========================================================
     * Resize handler
     * ========================================================= */
    _onResize() {
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;
        if (w === 0 || h === 0) return;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    /* =========================================================
     * Cleanup
     * ========================================================= */
    dispose() {
        if (this._animationId) cancelAnimationFrame(this._animationId);
        if (this._resizeObserver) this._resizeObserver.disconnect();
        this.renderer.dispose();
        if (this.renderer.domElement.parentNode) {
            this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
        }
    }
}

/* =========================================================
 * Export to window for non-module <script> access
 * ========================================================= */
window.WaterwayThreeView = WaterwayThreeView;
