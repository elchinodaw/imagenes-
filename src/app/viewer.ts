// Comparador antes/después con zoom y paneo sincronizados.
// WebGL2: las dos imágenes se suben como texturas sRGB (el muestreo devuelve luz lineal y los mipmaps se
// promedian en lineal), la mezcla de intensidad se hace en el shader → el deslizador responde al instante.
// Las fotos grandes se dividen en mosaicos con 32 px de solapamiento (sin costuras al alejar).
// Sin WebGL2 se usa Canvas 2D con la mezcla calculada en CPU.

export type ViewMode = 'split' | 'side' | 'toggle';

interface State {
  zoom: number; // píxeles de pantalla (físicos) por píxel de imagen; 1 = 100 %
  cx: number; // centro de la vista en coordenadas de imagen
  cy: number;
}

const VS = `#version 300 es
in vec2 p; uniform vec4 rect; uniform vec4 uvr; out vec2 uv;
void main(){ uv = mix(uvr.xy, uvr.zw, p); vec2 q = mix(rect.xy, rect.zw, p); gl_Position = vec4(q.x, -q.y, 0., 1.); }`;
const FS = `#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
uniform sampler2D A; uniform sampler2D B; uniform float t; uniform float splitX; uniform int showOrig;
vec3 enc(vec3 c){ c = clamp(c, 0., 1.); return mix(c*12.92, 1.055*pow(c, vec3(1.0/2.4))-0.055, step(0.0031308, c)); }
void main(){
  vec3 a = texture(A, uv).rgb, b = texture(B, uv).rgb;
  vec3 c = (showOrig == 1 || gl_FragCoord.x < splitX) ? a : mix(a, b, t);
  o = vec4(enc(c), 1.);
}`;

const OVERLAP = 32;

interface Tile {
  x0: number; y0: number; x1: number; y1: number; // región que dibuja (imagen)
  tx0: number; ty0: number; tw: number; th: number; // región que cubre la textura (con solapamiento)
  a: WebGLTexture; b: WebGLTexture;
}

export class Viewer {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private prog: WebGLProgram | null = null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private tiles: Tile[] = [];
  private cpu: { orig: Uint8ClampedArray; res: Uint8ClampedArray; tiles: { x: number; y: number; w: number; h: number; o: HTMLCanvasElement; r: HTMLCanvasElement }[]; t: number } | null = null;
  private w = 0;
  private h = 0;
  private st: State = { zoom: 1, cx: 0, cy: 0 };
  private fitted = true;
  mode: ViewMode = 'split';
  split = 0.5; // posición de la cortina (0..1 del ancho de la vista)
  intensity = 1;
  holdOriginal = false;
  onChange: (zoom: number) => void = () => {};
  private raf = 0;
  readonly usingGpu: boolean;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (this.gl) this.initGl(this.gl);
    this.usingGpu = !!this.gl;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.attachInput();
  }

  get hasImage(): boolean {
    return this.w > 0;
  }
  get zoom(): number {
    return this.st.zoom;
  }
  get imageSize(): { w: number; h: number } {
    return { w: this.w, h: this.h };
  }

  // ---------- imágenes ----------
  setImages(w: number, h: number, orig: Uint8ClampedArray, res: Uint8ClampedArray): void {
    const sameSize = w === this.w && h === this.h;
    this.clear();
    this.w = w;
    this.h = h;
    const gl = this.gl;
    let ok = false;
    if (gl) {
      try {
        this.uploadTiles(gl, orig, res);
        ok = true;
      } catch (e) {
        console.warn('WebGL sin memoria para las texturas; se usa Canvas 2D', e);
        this.clear();
        this.w = w;
        this.h = h;
      }
    }
    if (!ok) this.setupCpu(orig, res);
    if (!sameSize || this.fitted) this.fit();
    else this.request();
  }

  /** Tras exportar, los búferes vuelven del worker como objetos nuevos: el modo CPU los necesita. */
  rebind(orig: Uint8ClampedArray, res: Uint8ClampedArray): void {
    if (this.cpu) {
      this.cpu.orig = orig;
      this.cpu.res = res;
    }
  }

  clear(): void {
    const gl = this.gl;
    if (gl) for (const t of this.tiles) { gl.deleteTexture(t.a); gl.deleteTexture(t.b); }
    this.tiles = [];
    this.cpu = null;
    this.w = this.h = 0;
    this.request();
  }

  private initGl(gl: WebGL2RenderingContext) {
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader');
      return s;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    gl.useProgram(p);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    const a = gl.getAttribLocation(p, 'p');
    gl.enableVertexAttribArray(a);
    gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
    for (const n of ['A', 'B', 't', 'splitX', 'showOrig', 'rect', 'uvr']) this.u[n] = gl.getUniformLocation(p, n);
    gl.uniform1i(this.u.A, 0);
    gl.uniform1i(this.u.B, 1);
    this.prog = p;
    this.canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
  }

  private uploadTiles(gl: WebGL2RenderingContext, orig: Uint8ClampedArray, res: Uint8ClampedArray) {
    const max = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE) as number, 8192);
    const step = max - 2 * OVERLAP;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    for (let y0 = 0; y0 < this.h; y0 += step) {
      for (let x0 = 0; x0 < this.w; x0 += step) {
        const x1 = Math.min(this.w, x0 + step), y1 = Math.min(this.h, y0 + step);
        const tx0 = Math.max(0, x0 - OVERLAP), ty0 = Math.max(0, y0 - OVERLAP);
        const tw = Math.min(this.w, x1 + OVERLAP) - tx0, th = Math.min(this.h, y1 + OVERLAP) - ty0;
        const mk = (src: Uint8ClampedArray) => {
          const t = gl.createTexture()!;
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.pixelStorei(gl.UNPACK_ROW_LENGTH, this.w);
          gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, tx0);
          gl.pixelStorei(gl.UNPACK_SKIP_ROWS, ty0);
          gl.texStorage2D(gl.TEXTURE_2D, 1 + Math.floor(Math.log2(Math.max(tw, th))), gl.SRGB8_ALPHA8, tw, th);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, tw, th, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(src.buffer, src.byteOffset, src.length));
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          const err = gl.getError();
          if (err === gl.OUT_OF_MEMORY) throw new Error('GL_OUT_OF_MEMORY');
          return t;
        };
        this.tiles.push({ x0, y0, x1, y1, tx0, ty0, tw, th, a: mk(orig), b: mk(res) });
      }
    }
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0);
    gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
  }

  // ---------- modo CPU (sin WebGL2) ----------
  private setupCpu(orig: Uint8ClampedArray, res: Uint8ClampedArray) {
    const T = 4096;
    const tiles: NonNullable<Viewer['cpu']>['tiles'] = [];
    for (let y = 0; y < this.h; y += T)
      for (let x = 0; x < this.w; x += T) {
        const w = Math.min(T, this.w - x), h = Math.min(T, this.h - y);
        const o = document.createElement('canvas');
        o.width = w;
        o.height = h;
        const r = document.createElement('canvas');
        r.width = w;
        r.height = h;
        tiles.push({ x, y, w, h, o, r });
      }
    this.cpu = { orig, res, tiles, t: -1 };
    this.cpuBlend(true);
  }

  private cpuBlend(withOrig = false) {
    const c = this.cpu!;
    if (c.t === this.intensity && !withOrig) return;
    c.t = this.intensity;
    const lin = new Float32Array(256);
    for (let i = 0; i < 256; i++) lin[i] = i / 255 <= 0.04045 ? i / 255 / 12.92 : Math.pow((i / 255 + 0.055) / 1.055, 2.4);
    const enc = new Uint8Array(4096);
    for (let i = 0; i < 4096; i++) { const v = i / 4095; enc[i] = Math.round((v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055) * 255); }
    const t = this.intensity;
    for (const tile of c.tiles) {
      const out = new ImageData(tile.w, tile.h);
      const oi = withOrig ? new ImageData(tile.w, tile.h) : null;
      for (let y = 0; y < tile.h; y++) {
        let s = ((tile.y + y) * this.w + tile.x) * 4;
        let d = y * tile.w * 4;
        for (let x = 0; x < tile.w; x++, s += 4, d += 4) {
          for (let k = 0; k < 3; k++) {
            const a = lin[c.orig[s + k]];
            out.data[d + k] = enc[((a + t * (lin[c.res[s + k]] - a)) * 4095 + 0.5) | 0];
            if (oi) oi.data[d + k] = c.orig[s + k];
          }
          out.data[d + 3] = 255;
          if (oi) oi.data[d + 3] = 255;
        }
      }
      tile.r.getContext('2d')!.putImageData(out, 0, 0);
      if (oi) tile.o.getContext('2d')!.putImageData(oi, 0, 0);
    }
  }

  // ---------- vista ----------
  private resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.fitted) this.fit();
      else this.request();
    }
  }

  /** Ancho de cada panel (en lado a lado se divide la vista en dos). */
  private paneW(): number {
    return this.mode === 'side' ? Math.floor(this.canvas.width / 2) : this.canvas.width;
  }

  fitZoom(): number {
    if (!this.w) return 1;
    return Math.min(this.paneW() / this.w, this.canvas.height / this.h);
  }

  fit(): void {
    this.fitted = true;
    this.st = { zoom: this.fitZoom(), cx: this.w / 2, cy: this.h / 2 };
    this.request();
  }

  /** Zoom absoluto (1 = 100 %: un píxel de la foto por píxel físico de pantalla), anclado en (px, py) de la vista. */
  zoomTo(z: number, px?: number, py?: number): void {
    if (!this.w) return;
    const min = Math.min(this.fitZoom(), 1) * 0.5;
    z = Math.max(min, Math.min(16, z));
    const pw = this.paneW();
    px ??= pw / 2;
    py ??= this.canvas.height / 2;
    const lx = px % pw;
    const ix = this.st.cx + (lx - pw / 2) / this.st.zoom;
    const iy = this.st.cy + (py - this.canvas.height / 2) / this.st.zoom;
    this.st.zoom = z;
    this.st.cx = ix - (lx - pw / 2) / z;
    this.st.cy = iy - (py - this.canvas.height / 2) / z;
    this.fitted = false;
    this.clampCenter();
    this.request();
  }

  /** Centra la vista en (cx, cy) de la foto, con zoom para que un recuadro de lado `size` ocupe ~70 % del panel. */
  focus(cx: number, cy: number, size: number): void {
    if (!this.w) return;
    const z = Math.min(this.paneW(), this.canvas.height) * 0.7 / Math.max(1, size);
    this.st = { zoom: Math.max(this.fitZoom(), Math.min(4, z)), cx, cy };
    this.fitted = false;
    this.clampCenter();
    this.request();
  }

  zoomBy(f: number, px?: number, py?: number): void {
    this.zoomTo(this.st.zoom * f, px, py);
  }

  panBy(dx: number, dy: number): void {
    this.st.cx -= dx / this.st.zoom;
    this.st.cy -= dy / this.st.zoom;
    this.fitted = false;
    this.clampCenter();
    this.request();
  }

  private clampCenter() {
    const pw = this.paneW(), ph = this.canvas.height;
    const hw = pw / 2 / this.st.zoom, hh = ph / 2 / this.st.zoom;
    this.st.cx = this.w <= 2 * hw ? this.w / 2 : Math.max(hw, Math.min(this.w - hw, this.st.cx));
    this.st.cy = this.h <= 2 * hh ? this.h / 2 : Math.max(hh, Math.min(this.h - hh, this.st.cy));
  }

  setMode(m: ViewMode): void {
    this.mode = m;
    if (this.fitted) this.fit();
    else {
      this.clampCenter();
      this.request();
    }
  }
  setIntensity(t: number): void {
    this.intensity = t;
    this.request();
  }
  setSplit(s: number): void {
    this.split = Math.max(0, Math.min(1, s));
    this.request();
  }
  setHoldOriginal(v: boolean): void {
    this.holdOriginal = v;
    this.request();
  }

  request(): void {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      this.draw();
      this.onChange(this.st.zoom);
    });
  }

  /** Mapea un rectángulo de imagen a coordenadas de recorte [-1,1] para un panel con origen en ox. */
  private draw() {
    const W = this.canvas.width, H = this.canvas.height;
    const pw = this.paneW();
    const panes = this.mode === 'side' ? [{ ox: 0, orig: true }, { ox: W - pw, orig: false }] : [{ ox: 0, orig: false }];
    const splitPx = this.mode === 'split' ? this.split * W : -1;
    const showOrig = this.holdOriginal;
    const { zoom, cx, cy } = this.st;
    const gl = this.gl;
    if (gl && this.tiles.length) {
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(this.prog);
      gl.uniform1f(this.u.t, this.intensity);
      const mag = zoom >= 2 ? gl.NEAREST : gl.LINEAR;
      gl.enable(gl.SCISSOR_TEST);
      for (const p of panes) {
        gl.scissor(p.ox, 0, pw, H);
        gl.uniform1i(this.u.showOrig, p.orig || showOrig ? 1 : 0);
        gl.uniform1f(this.u.splitX, p.orig ? 1e9 : splitPx);
        for (const t of this.tiles) {
          const sx0 = p.ox + pw / 2 + (t.x0 - cx) * zoom, sx1 = p.ox + pw / 2 + (t.x1 - cx) * zoom;
          const sy0 = H / 2 + (t.y0 - cy) * zoom, sy1 = H / 2 + (t.y1 - cy) * zoom;
          if (sx1 < p.ox || sx0 > p.ox + pw || sy1 < 0 || sy0 > H) continue;
          gl.uniform4f(this.u.rect, (sx0 / W) * 2 - 1, (sy0 / H) * 2 - 1, (sx1 / W) * 2 - 1, (sy1 / H) * 2 - 1);
          gl.uniform4f(this.u.uvr, (t.x0 - t.tx0) / t.tw, (t.y0 - t.ty0) / t.th, (t.x1 - t.tx0) / t.tw, (t.y1 - t.ty0) / t.th);
          for (const [unit, tex] of [[0, t.a], [1, t.b]] as const) {
            gl.activeTexture(gl.TEXTURE0 + unit);
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, mag);
          }
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
      }
      gl.disable(gl.SCISSOR_TEST);
      return;
    }
    // Canvas 2D (respaldo)
    const g = this.canvas.getContext('2d');
    if (!g) return;
    g.clearRect(0, 0, W, H);
    if (!this.cpu) return;
    this.cpuBlend();
    g.imageSmoothingEnabled = zoom < 2;
    g.imageSmoothingQuality = 'high';
    for (const p of panes) {
      for (const which of p.orig || showOrig ? ['o'] : this.mode === 'split' ? ['o', 'r'] : ['r']) {
        g.save();
        g.beginPath();
        if (which === 'r' && this.mode === 'split') g.rect(splitPx, 0, W - splitPx, H);
        else if (which === 'o' && this.mode === 'split' && !showOrig) g.rect(0, 0, splitPx, H);
        else g.rect(p.ox, 0, pw, H);
        g.clip();
        for (const t of this.cpu.tiles) {
          const sx = p.ox + pw / 2 + (t.x - cx) * zoom, sy = H / 2 + (t.y - cy) * zoom;
          g.drawImage(which === 'o' ? t.o : t.r, sx, sy, t.w * zoom, t.h * zoom);
        }
        g.restore();
      }
    }
  }

  /** Píxeles del panel de resultado tal como se ven (para pruebas). */
  readPixel(x: number, y: number): number[] {
    const gl = this.gl;
    if (gl) {
      const px = new Uint8Array(4);
      gl.readPixels(x, this.canvas.height - 1 - y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      return [...px];
    }
    return [...this.canvas.getContext('2d')!.getImageData(x, y, 1, 1).data];
  }

  // ---------- entrada: ratón, táctil, teclado ----------
  onSplitDrag: () => void = () => {};
  private attachInput() {
    const c = this.canvas;
    const pts = new Map<number, { x: number; y: number }>();
    let dragSplit = false;
    let pinch: { d: number; z: number } | null = null;
    let lastTap = 0;
    const dpr = () => window.devicePixelRatio || 1;
    const local = (e: PointerEvent | WheelEvent | MouseEvent) => {
      const r = c.getBoundingClientRect();
      return { x: (e.clientX - r.left) * dpr(), y: (e.clientY - r.top) * dpr() };
    };
    c.addEventListener('pointerdown', (e) => {
      if (!this.w) return;
      c.setPointerCapture(e.pointerId);
      const p = local(e);
      pts.set(e.pointerId, p);
      dragSplit = this.mode === 'split' && pts.size === 1 && Math.abs(p.x - this.split * c.width) < 22 * dpr();
      if (pts.size === 2) {
        const [a, b] = [...pts.values()];
        pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), z: this.st.zoom };
      }
      const now = performance.now();
      if (e.pointerType !== 'mouse' && now - lastTap < 300) this.toggleZoom(p.x, p.y);
      lastTap = now;
    });
    c.addEventListener('pointermove', (e) => {
      const prev = pts.get(e.pointerId);
      const p = local(e);
      if (!prev) {
        if (this.mode === 'split' && this.w) c.style.cursor = Math.abs(p.x - this.split * c.width) < 22 * dpr() ? 'ew-resize' : 'grab';
        return;
      }
      pts.set(e.pointerId, p);
      if (pinch && pts.size === 2) {
        const [a, b] = [...pts.values()];
        this.zoomTo((pinch.z * Math.hypot(a.x - b.x, a.y - b.y)) / pinch.d, (a.x + b.x) / 2, (a.y + b.y) / 2);
      } else if (dragSplit) {
        this.setSplit(p.x / c.width);
        this.onSplitDrag();
      } else if (pts.size === 1) this.panBy(p.x - prev.x, p.y - prev.y);
    });
    const end = (e: PointerEvent) => {
      pts.delete(e.pointerId);
      if (pts.size < 2) pinch = null;
      if (!pts.size) dragSplit = false;
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => {
      if (!this.w) return;
      e.preventDefault();
      const p = local(e);
      const k = e.ctrlKey ? 0.01 : 0.0015; // gesto de pellizco del trackpad llega con ctrlKey
      this.zoomBy(Math.exp(-e.deltaY * k), p.x, p.y);
    }, { passive: false });
    c.addEventListener('dblclick', (e) => {
      const p = local(e);
      this.toggleZoom(p.x, p.y);
    });
    c.addEventListener('keydown', (e) => {
      if (!this.w) return;
      const step = 60 * dpr();
      const k = e.key;
      if (k === 'ArrowLeft') this.panBy(step, 0);
      else if (k === 'ArrowRight') this.panBy(-step, 0);
      else if (k === 'ArrowUp') this.panBy(0, step);
      else if (k === 'ArrowDown') this.panBy(0, -step);
      else if (k === '+' || k === '=') this.zoomBy(1.25);
      else if (k === '-' || k === '_') this.zoomBy(0.8);
      else if (k === '0') this.fit();
      else if (k === '1') this.zoomTo(1);
      else if (k === '[' || k === ',') { this.setSplit(this.split - 0.05); this.onSplitDrag(); }
      else if (k === ']' || k === '.') { this.setSplit(this.split + 0.05); this.onSplitDrag(); }
      else if (k === ' ' || k === 'o' || k === 'O') { if (!e.repeat) this.setHoldOriginal(true); }
      else return;
      e.preventDefault();
    });
    c.addEventListener('keyup', (e) => {
      if (e.key === ' ' || e.key === 'o' || e.key === 'O') this.setHoldOriginal(false);
    });
    c.addEventListener('blur', () => this.setHoldOriginal(false));
  }

  private toggleZoom(px: number, py: number) {
    if (Math.abs(this.st.zoom - 1) < 0.01) this.fit();
    else this.zoomTo(1, px, py);
  }
}
