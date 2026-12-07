// Vista de mezcla original ↔ resultado en luz lineal, en la GPU (WebGL2), para que el deslizador
// de intensidad responda al instante. Si no hay WebGL2, se usa una mezcla en CPU equivalente.
const VS = `#version 300 es
in vec2 p; out vec2 uv;
void main(){ uv = vec2(p.x*0.5+0.5, 0.5-p.y*0.5); gl_Position = vec4(p,0.,1.); }`;
const FS = `#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
uniform sampler2D A; uniform sampler2D B; uniform float t;
vec3 lin(vec3 c){ return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(0.04045, c)); }
vec3 srgb(vec3 c){ return mix(c*12.92, 1.055*pow(c, vec3(1.0/2.4))-0.055, step(0.0031308, c)); }
void main(){ vec3 a = lin(texture(A, uv).rgb), b = lin(texture(B, uv).rgb); o = vec4(srgb(mix(a, b, t)), 1.); }`;

export class BlendView {
  private gl: WebGL2RenderingContext | null;
  private prog: WebGLProgram | null = null;
  private loc: WebGLUniformLocation | null = null;
  private cpu: { a: Uint8ClampedArray; b: Uint8ClampedArray } | null = null;
  constructor(public canvas: HTMLCanvasElement) {
    this.gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, premultipliedAlpha: false });
  }

  set(w: number, h: number, orig: Uint8ClampedArray, res: Uint8ClampedArray): void {
    this.canvas.width = w;
    this.canvas.height = h;
    const gl = this.gl;
    const maxTex = gl ? (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) : 0;
    if (!gl || w > maxTex || h > maxTex) {
      this.gl = null;
      this.cpu = { a: orig, b: res };
      return;
    }
    if (!this.prog) {
      const sh = (type: number, src: string) => {
        const s = gl.createShader(type)!;
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      };
      const p = gl.createProgram()!;
      gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
      gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(p);
      gl.useProgram(p);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const a = gl.getAttribLocation(p, 'p');
      gl.enableVertexAttribArray(a);
      gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
      gl.uniform1i(gl.getUniformLocation(p, 'A'), 0);
      gl.uniform1i(gl.getUniformLocation(p, 'B'), 1);
      this.loc = gl.getUniformLocation(p, 't');
      this.prog = p;
    }
    const tex = (unit: number, data: Uint8ClampedArray) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(data.buffer, data.byteOffset, data.length));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    };
    tex(0, orig);
    tex(1, res);
    gl.viewport(0, 0, w, h);
  }

  draw(t: number): void {
    if (this.gl && this.prog) {
      this.gl.uniform1f(this.loc, t);
      this.gl.drawArrays(this.gl.TRIANGLE_STRIP, 0, 4);
      return;
    }
    if (this.cpu) {
      const g = this.canvas.getContext('2d')!;
      const { a, b } = this.cpu;
      const out = new ImageData(this.canvas.width, this.canvas.height);
      const lut = new Float32Array(256);
      for (let i = 0; i < 256; i++) lut[i] = i / 255 <= 0.04045 ? i / 255 / 12.92 : Math.pow((i / 255 + 0.055) / 1.055, 2.4);
      for (let i = 0; i < a.length; i += 4) {
        for (let c = 0; c < 3; c++) {
          const v = lut[a[i + c]] + t * (lut[b[i + c]] - lut[a[i + c]]);
          out.data[i + c] = (v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055) * 255;
        }
        out.data[i + 3] = 255;
      }
      g.putImageData(out, 0, 0);
    }
  }
}
