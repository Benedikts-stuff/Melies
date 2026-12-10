import type { LayerFrame, MlfHeader } from "../mlf";
import { SPREAD, TILE } from "./atlas";
import {
  ASCII_FS,
  ASCII_VS,
  COMPOSITE_FS,
  DOWN_FS,
  FULLSCREEN_VS,
  PARTICLE_FS,
  PARTICLE_VS,
  SCENE_FS,
  UP_FS,
} from "./shaders";

export type Look = "ascii" | "particles" | "dither";

export const ASCII_GLYPHS = [
  "·", "∙", ":", "~", "-", "=", "+", "*", "░", "▒", "#", "▓",
  "─", "╱", "│", "╲", "-", "/", "|", "\\",
];

export interface StageOptions {
  look: Look;
  bloom: number;
  /** Device pixels per dot (or glyph scale factor in ASCII mode). */
  dotPx: number;
  contrast: number;
  brightness: number;
  /** Line-layer threshold: lower draws more contour lines, higher increases negative space. */
  line: number;
  color: number;
  noise: number;
  /** Camera yaw and pitch (radians) around the scene in 3D ASCII and particle looks. */
  orbit: [number, number];
  /** Depth-of-field strength in the particle look. */
  aperture: number;
  /** Share of particles that hang as veils between objects and backdrop. */
  veil: number;
  /** How strongly far, non-actor areas are dimmed. */
  depth: number;
  diorama: number;
  /** Share of the canvas the picture takes when it floats frameless (3D looks); 0 fills the canvas. */
  floating: number;
  /** 1 stages the picture: sparse, cool scenery, a moat around figures, figures a step in front. */
  staging: number;
  /** 1 draws each contour as one line of joined strokes instead of a band of parallel ones (ASCII look). */
  crisp: number;
  /** 1 gives the story's foreground full, saturated colour against muted scenery (ASCII look). */
  vivid: number;
  /** 1 empties scenery that holds only dim texture or stray glyphs (ASCII look). */
  clean: number;
}

interface Target {
  fbo: WebGLFramebuffer;
  textures: WebGLTexture[];
  width: number;
  height: number;
}

interface FrameTextures {
  dots: WebGLTexture;
  color: WebGLTexture;
  aux: WebGLTexture;
}

const BLOOM_LEVELS = 5;

class Program {
  readonly handle: WebGLProgram;
  private readonly locations = new Map<string, WebGLUniformLocation | null>();

  constructor(private readonly gl: WebGL2RenderingContext, fragment: string, vertex = FULLSCREEN_VS) {
    const program = gl.createProgram()!;
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "");
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) ?? "");
    this.handle = program;
  }

  use(): this {
    this.gl.useProgram(this.handle);
    return this;
  }

  loc(name: string): WebGLUniformLocation | null {
    if (!this.locations.has(name)) this.locations.set(name, this.gl.getUniformLocation(this.handle, name));
    return this.locations.get(name)!;
  }

  texture(name: string, unit: number, tex: WebGLTexture, target: GLenum = this.gl.TEXTURE_2D): void {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(target, tex);
    this.gl.uniform1i(this.loc(name), unit);
  }
}

/** Multi-pass WebGL2 compositor supporting 3D Negative-Space ASCII, 3D Particles, and Dither. */
export class StageRenderer {
  private readonly scene: Program;
  private readonly ascii: Program;
  private readonly particles: Program;
  private readonly down: Program;
  private readonly up: Program;
  private readonly composite: Program;
  private readonly frames: [FrameTextures, FrameTextures];
  private readonly pattern: WebGLTexture;
  private readonly hdr: boolean;
  private sceneTarget: Target | null = null;
  private bloomTargets: Target[] = [];
  private focus = 0.5;
  private frame: [number, number] = [1, 1];
  /** 0 to 1: staging needs figures to set apart, a picture without any is shown whole. */
  private staged = 0;

  constructor(
    private readonly gl: WebGL2RenderingContext,
    private readonly header: MlfHeader,
    private readonly atlas: WebGLTexture,
  ) {
    this.hdr = gl.getExtension("EXT_color_buffer_float") !== null;
    this.scene = new Program(gl, SCENE_FS);
    this.ascii = new Program(gl, ASCII_FS, ASCII_VS);
    this.particles = new Program(gl, PARTICLE_FS, PARTICLE_VS);
    this.down = new Program(gl, DOWN_FS);
    this.up = new Program(gl, UP_FS);
    this.composite = new Program(gl, COMPOSITE_FS);
    this.frames = [this.createFrameTextures(), this.createFrameTextures()];
    this.pattern = this.createBayerPattern();
  }

  upload(a: LayerFrame, b: LayerFrame): void {
    const { gl } = this;
    const { cols, rows, dotsPerCell } = this.header;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this.frames.forEach((textures, i) => {
      const frame = i === 0 ? a : b;
      gl.bindTexture(gl.TEXTURE_2D, textures.dots);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols * dotsPerCell, rows * dotsPerCell, gl.RGB, gl.UNSIGNED_BYTE, frame.dots);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.bindTexture(gl.TEXTURE_2D, textures.color);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols, rows, gl.RGB, gl.UNSIGNED_BYTE, frame.color);
      gl.bindTexture(gl.TEXTURE_2D, textures.aux);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols, rows, gl.RG, gl.UNSIGNED_BYTE, frame.aux);
    });
    const [nearness, share] = this.cast(a);
    this.focus += (nearness - this.focus) * 0.15;
    this.staged += (Math.min(1, share / 0.03) - this.staged) * 0.15;
  }

  /** Nearness of the figures in `frame` (of the whole picture if it has none) and the share of cells they cover. */
  private cast(frame: LayerFrame): [number, number] {
    const { cols, rows, dotsPerCell: k } = this.header;
    let weighted = 0;
    let weight = 0;
    let total = 0;
    let count = 0;

    for (let r = 0; r < rows; r += 3) {
      for (let c = 0; c < cols; c += 3) {
        const actor = frame.aux[(r * cols + c) * 2];
        const near = frame.dots[(r * k * cols * k + c * k) * 3 + 2];
        weighted += actor * near;
        weight += actor;
        total += near;
        count++;
      }
    }
    return [(weight > 255 * 12 ? weighted / weight : total / count) / 255, weight / count / 255];
  }

  render(mix: number, options: StageOptions, time: number, scatter: number): void {
    const { gl } = this;
    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    if (this.sceneTarget?.width !== width || this.sceneTarget.height !== height) this.allocate(width, height);

    const fit = width / height / (this.header.cols / this.header.rows);
    const share = options.floating;
    this.frame = !share ? [1, 1] : fit > 1 ? [share / fit, share] : [share, share * fit];

    if (options.look === "ascii") this.drawAscii(mix, options, width, time, scatter);
    else if (options.look === "particles") this.drawParticles(mix, options, width, height, time, scatter);
    else this.drawScene(mix, options, width, height);

    this.drawBloom();
    this.drawComposite(options, width, height);
  }

  private drawAscii(mix: number, options: StageOptions, width: number, time: number, scatter: number): void {
    const { gl, header } = this;
    const scale = 2 / Math.max(1, options.dotPx);
    const cols = Math.max(64, Math.round(header.cols * scale));
    const rows = Math.max(36, Math.round(header.rows * scale));
    const cellPx = (width * this.frame[0]) / cols;

    this.bind(this.sceneTarget!);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.clearBufferfv(gl.COLOR, 0, [0.008, 0.008, 0.014, 1]);
    gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 1]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);

    const p = this.useLayers(this.ascii, mix, options);
    p.texture("uAtlas", 6, this.atlas, gl.TEXTURE_2D_ARRAY);
    gl.uniform2f(p.loc("uCellGrid"), cols, rows);
    gl.uniform1f(p.loc("uTime"), time);
    gl.uniform1f(p.loc("uScatter"), scatter);
    gl.uniform1f(p.loc("uCellPx"), cellPx);
    gl.uniform1f(p.loc("uSpread"), (2 * SPREAD) / TILE);
    gl.uniform1f(p.loc("uLine"), options.line);
    gl.uniform1f(p.loc("uCrisp"), options.crisp);
    gl.uniform1f(p.loc("uVivid"), options.vivid);
    gl.uniform1f(p.loc("uClean"), options.clean);
    gl.uniform1f(p.loc("uColor"), options.color);
    gl.uniform2f(p.loc("uOrbit"), options.orbit[0], options.orbit[1]);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.uniform1f(p.loc("uPass"), 1);
    gl.drawArrays(gl.POINTS, 0, cols * rows);

    gl.uniform1f(p.loc("uPass"), 0);
    gl.drawArrays(gl.POINTS, 0, cols * rows);
    gl.disable(gl.DEPTH_TEST);
  }

  private drawScene(mix: number, options: StageOptions, width: number, height: number): void {
    const { gl } = this;
    this.bind(this.sceneTarget!);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);

    const p = this.useLayers(this.scene, mix, options);
    p.texture("uPattern", 6, this.pattern);
    gl.uniform2f(p.loc("uDotGrid"), width / options.dotPx, height / options.dotPx);
    gl.uniform1f(p.loc("uLine"), options.line);
    gl.uniform1f(p.loc("uColor"), options.color);
    gl.uniform1f(p.loc("uNoise"), options.noise);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawParticles(mix: number, options: StageOptions, width: number, height: number, time: number, scatter: number): void {
    const { gl } = this;
    const cols = Math.floor((width * this.frame[0]) / options.dotPx);
    const rows = Math.floor((height * this.frame[1]) / options.dotPx);
    this.bind(this.sceneTarget!);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.clearBufferfv(gl.COLOR, 0, [0.008, 0.008, 0.014, 1]);
    gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 1]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);

    const p = this.useLayers(this.particles, mix, options);
    gl.uniform2f(p.loc("uGrid"), cols, rows);
    gl.uniform1f(p.loc("uTime"), time);
    gl.uniform1f(p.loc("uScatter"), scatter);
    gl.uniform1f(p.loc("uPointPx"), options.dotPx);
    gl.uniform1f(p.loc("uLine"), options.line);
    gl.uniform1f(p.loc("uColor"), options.color);
    gl.uniform2f(p.loc("uOrbit"), options.orbit[0], options.orbit[1]);
    gl.uniform1f(p.loc("uFocus"), this.focus);
    gl.uniform1f(p.loc("uAperture"), options.aperture);
    gl.uniform1f(p.loc("uVeil"), options.veil);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    if (scatter < 0.02) {
      gl.colorMask(false, false, false, false);
      gl.uniform1f(p.loc("uPass"), 1);
      gl.drawArrays(gl.POINTS, 0, cols * rows);
      gl.colorMask(true, true, true, true);
    }

    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    for (const pass of [0, 2]) {
      gl.uniform1f(p.loc("uPass"), pass);
      gl.drawArrays(gl.POINTS, 0, cols * rows);
    }
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.disable(gl.DEPTH_TEST);
  }

  private useLayers(program: Program, mix: number, options: StageOptions): Program {
    const { gl } = this;
    const [a, b] = this.frames;
    const p = program.use();
    p.texture("uDotsA", 0, a.dots);
    p.texture("uDotsB", 1, b.dots);
    p.texture("uColorA", 2, a.color);
    p.texture("uColorB", 3, b.color);
    p.texture("uAuxA", 4, a.aux);
    p.texture("uAuxB", 5, b.aux);

    gl.uniform1f(p.loc("uMix"), mix);
    gl.uniform1f(p.loc("uContrast"), options.contrast);
    gl.uniform1f(p.loc("uBrightness"), options.brightness);
    gl.uniform1f(p.loc("uDepth"), options.depth);
    gl.uniform1f(p.loc("uDiorama"), options.diorama);
    gl.uniform2f(p.loc("uFrame"), this.frame[0], this.frame[1]);
    gl.uniform1f(p.loc("uFloat"), options.floating ? 1 : 0);
    gl.uniform1f(p.loc("uStaging"), options.staging * this.staged);
    gl.uniform1f(p.loc("uCastNear"), this.focus);
    return p;
  }

  private drawBloom(): void {
    let source = this.sceneTarget!.textures[1];
    let sourceSize = [this.sceneTarget!.width, this.sceneTarget!.height];

    for (const target of this.bloomTargets) {
      this.pass(this.down, source, sourceSize, target);
      source = target.textures[0];
      sourceSize = [target.width, target.height];
    }
    for (let i = this.bloomTargets.length - 2; i >= 0; i--) {
      const target = this.bloomTargets[i];
      this.pass(this.up, source, sourceSize, target);
      source = target.textures[0];
      sourceSize = [target.width, target.height];
    }
  }

  private drawComposite(options: StageOptions, width: number, height: number): void {
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);

    const p = this.composite.use();
    p.texture("uScene", 0, this.sceneTarget!.textures[0]);
    p.texture("uBloom", 1, this.bloomTargets[0].textures[0]);
    gl.uniform1f(p.loc("uBloomStrength"), options.bloom);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private pass(program: Program, source: WebGLTexture, size: number[], target: Target): void {
    this.bind(target);
    program.use().texture("uSrc", 0, source);
    this.gl.uniform2f(program.loc("uHalfTexel"), 0.5 / size[0], 0.5 / size[1]);
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3);
  }

  private bind(target: Target): void {
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, target.fbo);
    this.gl.viewport(0, 0, target.width, target.height);
  }

  private allocate(width: number, height: number): void {
    const { gl } = this;
    this.sceneTarget = this.createTarget(width, height, 2);
    const depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    this.bloomTargets = [];
    for (let i = 1; i <= BLOOM_LEVELS; i++) {
      this.bloomTargets.push(this.createTarget(Math.max(1, width >> i), Math.max(1, height >> i), 1));
    }
  }

  private createTarget(width: number, height: number, attachments: number): Target {
    const { gl } = this;
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);

    const textures = Array.from({ length: attachments }, (_, i) => {
      const tex = this.texture2d(gl.LINEAR);
      const [internal, type] = this.hdr ? [gl.RGBA16F, gl.HALF_FLOAT] : [gl.RGBA8, gl.UNSIGNED_BYTE];
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, gl.RGBA, type, null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, tex, 0);
      return tex;
    });
    return { fbo, textures, width, height };
  }

  private createFrameTextures(): FrameTextures {
    const { gl } = this;
    const { cols, rows, dotsPerCell } = this.header;

    const dots = this.texture2d(gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, cols * dotsPerCell, rows * dotsPerCell, 0, gl.RGB, gl.UNSIGNED_BYTE, null);

    const cells = (internal: GLenum, format: GLenum): WebGLTexture => {
      const tex = this.texture2d(gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, cols, rows, 0, format, gl.UNSIGNED_BYTE, null);
      return tex;
    };
    return { dots, color: cells(gl.RGB8, gl.RGB), aux: cells(gl.RG8, gl.RG) };
  }

  private createBayerPattern(): WebGLTexture {
    const { gl } = this;
    let matrix = [[0]];
    while (matrix.length < 8) {
      const n = matrix.length;
      const next = Array.from({ length: 2 * n }, () => new Array<number>(2 * n).fill(0));
      for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
          const v = 4 * matrix[y][x];
          next[y][x] = v;
          next[y][x + n] = v + 2;
          next[y + n][x] = v + 3;
          next[y + n][x + n] = v + 1;
        }
      }
      matrix = next;
    }

    const data = new Uint8Array(matrix.flat().map((v) => Math.round(((v + 0.5) / 64) * 255)));
    const tex = this.texture2d(gl.NEAREST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 8, 8, 0, gl.RED, gl.UNSIGNED_BYTE, data);
    return tex;
  }

  private texture2d(filter: GLenum): WebGLTexture {
    const { gl } = this;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }
}
