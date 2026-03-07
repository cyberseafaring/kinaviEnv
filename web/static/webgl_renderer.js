/* WebGL renderer for waterway-v0 (ENC + AIS).
 *
 * Renders:
 * - ENC boundary polygon (line loop)
 * - Route waypoints (line strip, if present)
 * - Ego trajectory (line strip)
 * - Ego ship (triangle)
 * - Target ships (filled circles)
 * - Goal (ring)
 *
 * Camera:
 * - Follows ego by default
 * - Mouse wheel zoom
 * - Drag to pan (disables follow until "F" pressed)
 */

class WaterwayWebGLRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!this.gl) {
      throw new Error("WebGL2 not supported");
    }

    this.followEgo = true;
    this.panOffset = { x: 0, y: 0 }; // world meters (x=North, y=East)
    this.viewRadiusM = 1600.0;
    this.minViewRadiusM = 200.0;
    this.maxViewRadiusM = 12000.0;

    this._initGL();
    this._initInteractions();
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
  }

  update(payload) {
    if (!payload || !payload.ego || !payload.ego.position) return;
    this.resize();

    const gl = this.gl;
    gl.clearColor(10 / 255, 14 / 255, 20 / 255, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const egoX = payload.ego.position[0];
    const egoY = payload.ego.position[1];
    const cam = this._computeCamera(egoX, egoY);
    const mat = this._worldToClipMat(cam.centerX, cam.centerY, cam.halfW, cam.halfH);

    gl.useProgram(this.program);
    gl.uniformMatrix3fv(this.uMat, false, mat);

    // Draw order: boundary → route → trajectory → goal → targets → ego
    if (payload.boundary && Array.isArray(payload.boundary.vertices)) {
      this._drawLineLoop(payload.boundary.vertices, [0.47, 0.67, 0.86, 0.95]);
    }

    if (payload.route && Array.isArray(payload.route.waypoints) && payload.route.waypoints.length >= 2) {
      this._drawLineStrip(payload.route.waypoints, [1.0, 0.90, 0.55, 0.75]);
    }

    if (Array.isArray(payload.trajectory) && payload.trajectory.length >= 2) {
      this._drawLineStrip(payload.trajectory, [0.0, 1.0, 0.75, 0.45]);
    }

    if (payload.goal && Array.isArray(payload.goal.position)) {
      const r = payload.goal.radius || 50.0;
      this._drawRing(payload.goal.position[0], payload.goal.position[1], r, [1.0, 0.90, 0.55, 0.85]);
    }

    if (Array.isArray(payload.targets)) {
      for (let i = 0; i < payload.targets.length; i++) {
        const t = payload.targets[i];
        if (!t || !Array.isArray(t.position)) continue;
        this._drawCircle(t.position[0], t.position[1], 18.0, [1.0, 0.37, 0.37, 0.92]);
      }
    }

    // Ego ship
    const headingRad = payload.ego.heading || 0.0;
    this._drawEgoTriangle(egoX, egoY, headingRad, 26.0, [0.0, 1.0, 0.55, 0.98]);
  }

  _computeCamera(egoX, egoY) {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const aspect = w / Math.max(1, h);

    let centerX = egoX;
    let centerY = egoY;
    if (!this.followEgo) {
      centerX += this.panOffset.x;
      centerY += this.panOffset.y;
    }

    const halfH = this.viewRadiusM;
    const halfW = this.viewRadiusM * aspect;
    return { centerX, centerY, halfW, halfH };
  }

  _worldToClipMat(centerX, centerY, halfW, halfH) {
    // Clip x maps from world Y (East), clip y maps from world X (North).
    // clip_x = (world_y - centerY) / halfW
    // clip_y = (world_x - centerX) / halfH
    return new Float32Array([
      0.0, 1.0 / halfW, -centerY / halfW,
      1.0 / halfH, 0.0, -centerX / halfH,
      0.0, 0.0, 1.0,
    ]);
  }

  _initGL() {
    const gl = this.gl;

    const vs = `#version 300 es
      precision highp float;
      in vec2 a_pos;
      uniform mat3 u_mat;
      void main() {
        vec3 p = u_mat * vec3(a_pos, 1.0);
        gl_Position = vec4(p.xy, 0.0, 1.0);
      }
    `;

    const fs = `#version 300 es
      precision highp float;
      uniform vec4 u_color;
      out vec4 outColor;
      void main() { outColor = u_color; }
    `;

    const vert = this._compile(gl.VERTEX_SHADER, vs);
    const frag = this._compile(gl.FRAGMENT_SHADER, fs);
    const program = gl.createProgram();
    gl.attachShader(program, vert);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) || "Failed to link program");
    }

    this.program = program;
    this.aPos = gl.getAttribLocation(program, "a_pos");
    this.uMat = gl.getUniformLocation(program, "u_mat");
    this.uColor = gl.getUniformLocation(program, "u_color");

    this.vbo = gl.createBuffer();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.enableVertexAttribArray(this.aPos);
    gl.vertexAttribPointer(this.aPos, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  _compile(type, src) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || "Failed to compile shader");
    }
    return shader;
  }

  _upload(points) {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
  }

  _setColor(rgba) {
    this.gl.uniform4fv(this.uColor, new Float32Array(rgba));
  }

  _drawLineStrip(vertices, rgba) {
    if (!vertices || vertices.length < 2) return;
    const pts = new Float32Array(vertices.length * 2);
    for (let i = 0; i < vertices.length; i++) {
      pts[i * 2 + 0] = vertices[i][0];
      pts[i * 2 + 1] = vertices[i][1];
    }
    this._setColor(rgba);
    this._upload(pts);
    const gl = this.gl;
    gl.drawArrays(gl.LINE_STRIP, 0, vertices.length);
  }

  _drawLineLoop(vertices, rgba) {
    if (!vertices || vertices.length < 3) return;
    const pts = new Float32Array(vertices.length * 2);
    for (let i = 0; i < vertices.length; i++) {
      pts[i * 2 + 0] = vertices[i][0];
      pts[i * 2 + 1] = vertices[i][1];
    }
    this._setColor(rgba);
    this._upload(pts);
    const gl = this.gl;
    gl.drawArrays(gl.LINE_LOOP, 0, vertices.length);
  }

  _drawCircle(cx, cy, r, rgba) {
    const segments = 20;
    const verts = new Float32Array((segments + 2) * 2);
    verts[0] = cx;
    verts[1] = cy;
    for (let i = 0; i <= segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      verts[(i + 1) * 2 + 0] = cx + Math.cos(a) * r;
      verts[(i + 1) * 2 + 1] = cy + Math.sin(a) * r;
    }
    this._setColor(rgba);
    this._upload(verts);
    this.gl.drawArrays(this.gl.TRIANGLE_FAN, 0, segments + 2);
  }

  _drawRing(cx, cy, r, rgba) {
    const segments = 48;
    const verts = new Float32Array(segments * 2);
    for (let i = 0; i < segments; i++) {
      const a = (i / segments) * Math.PI * 2;
      verts[i * 2 + 0] = cx + Math.cos(a) * r;
      verts[i * 2 + 1] = cy + Math.sin(a) * r;
    }
    this._setColor(rgba);
    this._upload(verts);
    this.gl.drawArrays(this.gl.LINE_LOOP, 0, segments);
  }

  _drawEgoTriangle(cx, cy, headingRad, size, rgba) {
    // payload.ego.heading uses math convention: 0=East, CCW positive
    const forward = [Math.cos(headingRad), Math.sin(headingRad)];
    const right = [forward[1], -forward[0]];
    const nose = [cx + forward[0] * size, cy + forward[1] * size];
    const sternL = [
      cx - forward[0] * size * 0.7 - right[0] * size * 0.45,
      cy - forward[1] * size * 0.7 - right[1] * size * 0.45,
    ];
    const sternR = [
      cx - forward[0] * size * 0.7 + right[0] * size * 0.45,
      cy - forward[1] * size * 0.7 + right[1] * size * 0.45,
    ];

    const verts = new Float32Array([
      nose[0], nose[1],
      sternL[0], sternL[1],
      sternR[0], sternR[1],
    ]);
    this._setColor(rgba);
    this._upload(verts);
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3);
  }

  _initInteractions() {
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    const toWorldDelta = (dxPx, dyPx) => {
      const w = this.canvas.width;
      const h = this.canvas.height;
      const aspect = w / Math.max(1, h);
      const halfH = this.viewRadiusM;
      const halfW = this.viewRadiusM * aspect;
      const dxClip = dxPx / Math.max(1, w) * 2.0;
      const dyClip = dyPx / Math.max(1, h) * 2.0;
      // dxClip = Δ(worldY)/halfW ; dyClip = -Δ(worldX)/halfH
      const dWorldY = dxClip * halfW;
      const dWorldX = -dyClip * halfH;
      return { dWorldX, dWorldY };
    };

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const delta = Math.sign(e.deltaY);
      const factor = delta > 0 ? 1.12 : 0.9;
      this.viewRadiusM = Math.min(this.maxViewRadiusM, Math.max(this.minViewRadiusM, this.viewRadiusM * factor));
    }, { passive: false });

    this.canvas.addEventListener("mousedown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      this.followEgo = false;
    });

    window.addEventListener("mouseup", () => {
      dragging = false;
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      const d = toWorldDelta(dx, dy);
      this.panOffset.x -= d.dWorldX;
      this.panOffset.y -= d.dWorldY;
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "f" || e.key === "F") {
        this.followEgo = true;
        this.panOffset = { x: 0, y: 0 };
      }
      if (e.key === "r" || e.key === "R") {
        this.viewRadiusM = 1600.0;
      }
    });
  }
}

window.WaterwayWebGLRenderer = WaterwayWebGLRenderer;

