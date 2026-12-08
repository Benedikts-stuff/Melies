/** Signed-distance glyph atlas: one 2D-array layer per glyph, stretched into a square cell. */

export const TILE = 64;
export const SPREAD = 6;

const INF = 1e20;

function edt1d(f: Float32Array, n: number, d: Float32Array, v: Int32Array, z: Float32Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;

  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }

  for (let q = 0, j = 0; q < n; q++) {
    while (z[j + 1] < q) j++;
    d[q] = (q - v[j]) * (q - v[j]) + f[v[j]];
  }
}

/** Exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher), in place. */
function edt(grid: Float32Array, size: number): void {
  const f = new Float32Array(size);
  const d = new Float32Array(size);
  const v = new Int32Array(size);
  const z = new Float32Array(size + 1);

  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) f[y] = grid[y * size + x];
    edt1d(f, size, d, v, z);
    for (let y = 0; y < size; y++) grid[y * size + x] = d[y];
  }
  for (let y = 0; y < size; y++) {
    const row = grid.subarray(y * size, (y + 1) * size);
    edt1d(row.slice(), size, d, v, z);
    row.set(d);
  }
}

function toSdf(coverage: Uint8ClampedArray, out: Uint8Array): void {
  const n = TILE * TILE;
  const outside = new Float32Array(n);
  const inside = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const ink = coverage[i * 4 + 3] > 127;
    outside[i] = ink ? 0 : INF;
    inside[i] = ink ? INF : 0;
  }

  edt(outside, TILE);
  edt(inside, TILE);
  for (let i = 0; i < n; i++) {
    const signed = Math.sqrt(inside[i]) - Math.sqrt(outside[i]);
    out[i] = Math.max(0, Math.min(255, Math.round(255 * (0.5 + signed / (2 * SPREAD)))));
  }
}

export async function loadFont(url: string): Promise<string> {
  const family = "MeliesMono";
  const face = new FontFace(family, `url(${url})`);
  document.fonts.add(await face.load());
  return family;
}

const GLYPH_X_STRETCH = 1.3;

/** Must match `glyph_width` in research/teacher_shader.py: linework fills the cell, letters keep shape. */
function glyphWidth(glyph: string, aspect: number): number {
  const code = glyph.codePointAt(0)!;
  return code >= 0x2500 && code <= 0x259f ? 1 : Math.min(1, aspect * GLYPH_X_STRETCH);
}

/** Rasterizes glyphs exactly like the teacher: font box (advance x ascent+descent) into a square cell. */
export function buildAtlas(gl: WebGL2RenderingContext, glyphs: string[], family: string): WebGLTexture {
  const canvas = new OffscreenCanvas(TILE, TILE);
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const size = 96;
  ctx.font = `${size}px ${family}`;

  const metrics = ctx.measureText("M");
  const ascent = metrics.fontBoundingBoxAscent;
  const boxH = ascent + metrics.fontBoundingBoxDescent;
  const data = new Uint8Array(TILE * TILE * glyphs.length);

  glyphs.forEach((glyph, layer) => {
    const width = TILE * glyphWidth(glyph, metrics.width / boxH);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, TILE, TILE);
    ctx.setTransform(width / metrics.width, 0, 0, TILE / boxH, (TILE - width) / 2, 0);
    ctx.fillText(glyph, 0, ascent);
    toSdf(ctx.getImageData(0, 0, TILE, TILE).data, data.subarray(layer * TILE * TILE));
  });

  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R8, TILE, TILE, glyphs.length, 0, gl.RED, gl.UNSIGNED_BYTE, data);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  return tex;
}
