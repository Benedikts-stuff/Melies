export const FULLSCREEN_VS = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

/** Pass 1 (dither look): thresholds the tone layer against an ordered pattern on a dot grid. */
export const SCENE_FS = `#version 300 es
precision highp float;

in vec2 vUv;
uniform sampler2D uDotsA, uDotsB, uColorA, uColorB, uAuxA, uAuxB, uPattern;
uniform vec2 uDotGrid;
uniform float uMix, uContrast, uBrightness, uLine, uColor, uNoise, uDepth, uDiorama;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oGlow;

const vec3 MONO_INK = vec3(0.93, 0.91, 0.80);
const vec3 MONO_PAPER = vec3(0.035, 0.035, 0.06);

float stageFocus(vec2 uv) {
  vec2 q = abs(uv - 0.5) * 2.0;
  float edge = length(max(q - 0.60, 0.0)) / 0.52;
  float fade = mix(1.0, 0.28, smoothstep(0.0, 1.0, edge));
  return mix(1.0, fade, uDiorama);
}

float threshold(vec2 cell) {
  float bayer = texelFetch(uPattern, ivec2(mod(cell, 8.0)), 0).r;
  float noise = fract(52.9829189 * fract(dot(cell, vec2(0.06711056, 0.00583715))));
  return mix(bayer, noise, uNoise);
}

float grade(float tone) {
  return (tone - 0.5) * uContrast + 0.5 + uBrightness;
}

void main() {
  vec2 uv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 cell = floor(uv * uDotGrid);
  vec2 at = (cell + 0.5) / uDotGrid;

  vec3 toneLine = mix(textureLod(uDotsA, at, 0.0).rgb, textureLod(uDotsB, at, 0.0).rgb, uMix);
  float local = mix(textureLod(uDotsA, at, 3.0).r, textureLod(uDotsB, at, 3.0).r, uMix);
  vec2 aux = mix(textureLod(uAuxA, at, 0.0).rg, textureLod(uAuxB, at, 0.0).rg, uMix);
  vec3 base = mix(textureLod(uColorA, at, 0.0).rgb, textureLod(uColorB, at, 0.0).rgb, uMix) + 0.03;

  float focus = stageFocus(uv);
  float backdrop = (1.0 - toneLine.b) * (1.0 - aux.r);
  float tone = grade(toneLine.r) * (1.0 - uDepth * backdrop) * focus;

  bool lit = tone > threshold(cell);
  if (toneLine.g * focus > uLine) lit = grade(local) < 0.5;

  vec3 hue = base / max(max(base.r, base.g), base.b);
  float grey = dot(hue, vec3(1.0 / 3.0));
  hue = clamp(grey + 1.25 * (hue - grey), 0.0, 1.0);
  vec3 ink = mix(MONO_INK, mix(hue, vec3(1.0), 0.18), uColor);
  vec3 paper = mix(MONO_PAPER, hue * 0.09, uColor);

  oColor = vec4(lit ? ink : paper, 1.0);
  oGlow = vec4(lit ? ink * aux.g : vec3(0.0), 1.0);
}`;

/**
 * ASCII look: every cell of the picture is a point sprite at its depth that picks one glyph, a tone
 * glyph for a lit surface or a stroke along a contour. Dark and flat areas stay empty. Pass 1 draws
 * what a figure hides, for when the camera turns.
 *
 * Atlas layers: 0..11 tonal shading ('·' '∙' ':' '~' '-' '=' '+' '*' '░' '▒' '#' '▓')
 *               12..15 bold contours ('─' '╱' '│' '╲'), 16..19 fine contours ('-' '/' '|' '\')
 */
/** Shared by the 3D looks: lets the picture float frameless inside a larger canvas. */
const FLOATING = `
uniform vec2 uFrame;
uniform float uFloat;

// 1 inside the picture, falling to 0 towards a rounded, slowly breathing rim.
float inside(vec2 uv, float t) {
  vec2 q = abs(uv - 0.5) * vec2(2.0, 1.84);
  float d = pow(pow(q.x, 4.0) + pow(q.y, 4.0), 0.25) + 0.05 * stream(uv * 3.0, t);
  return 1.0 - uFloat * smoothstep(0.84, 1.03, d);
}

// Rim particles thin out and drift outward, so the picture has no edge to see.
vec2 fray(vec2 uv, float kept, float rnd) {
  return (uv - 0.5) * (1.0 - kept) * rnd * 0.35;
}

// Staging (uStaging = 1): figures and scenery follow different rules, as on a theatre stage.
// Scenery is sparser, cooler and dimmer, keeps a moat of empty space around every figure, and
// figures stand a step in front of it.
uniform float uStaging, uCastNear;

float actorAt(vec2 at) {
  return mix(textureLod(uAuxA, at, 0.0).r, textureLod(uAuxB, at, 0.0).r, uMix);
}

// Strongest actor matte one to two cells around uv.
float actorNearby(vec2 uv, vec2 cell) {
  float found = 0.0;
  for (int k = 0; k < 8; k++) {
    float a = 0.7854 * float(k);
    found = max(found, actorAt(uv + vec2(cos(a), sin(a)) * cell * (k % 2 == 0 ? 1.0 : 2.0)));
  }
  return found;
}

bool inMoat(float entity, vec2 uv, vec2 cell) {
  return uStaging > 0.5 && entity < 0.25 && actorNearby(uv, cell) > 0.6;
}

// The foreground of the story: a figure, or anything that stands with the figures (the table
// they sit at), which is whatever lies at their depth uCastNear or in front of it.
float entityOf(float actor, float near) {
  return max(actor, smoothstep(uCastNear - 0.05, uCastNear, near));
}

vec3 sceneryTint(vec3 tint, float scenery) {
  return mix(tint, vec3(0.80, 0.88, 1.0) * dot(tint, vec3(1.0 / 3.0)), 0.4 * scenery);
}

const float STAGE_GAP = 0.18;

vec3 layersAt(vec2 at) {
  return mix(textureLod(uDotsA, at, 0.0).rgb, textureLod(uDotsB, at, 0.0).rgb, uMix);
}

// Contours the line layer misses: where tone or depth changes sharply between neighbouring dots.
// They keep figures and scenery readable where the model draws no line.
float contour(vec2 at) {
  vec2 t = 1.5 / vec2(textureSize(uDotsA, 0));
  vec3 dx = layersAt(at + vec2(t.x, 0.0)) - layersAt(at - vec2(t.x, 0.0));
  vec3 dy = layersAt(at + vec2(0.0, t.y)) - layersAt(at - vec2(0.0, t.y));
  return smoothstep(0.05, 0.22, length(vec2(dx.r, dy.r)) + 2.0 * length(vec2(dx.b, dy.b)));
}
`;

export const ASCII_VS = `#version 300 es
precision highp float;

uniform sampler2D uDotsA, uDotsB, uColorA, uColorB, uAuxA, uAuxB;
uniform vec2 uCellGrid, uOrbit;
uniform float uMix, uTime, uScatter, uCellPx, uContrast, uBrightness, uLine, uColor, uDepth, uDiorama, uPass;
uniform float uCrisp, uVivid, uClean;
flat out int vGlyph;
out vec3 vInk;
out vec3 vBody;
out float vGlow;

const float TAN_HALF_FOV = 0.45;
const float PIVOT = 2.0;
const float FAR = 3.5;
const vec4 OFFSCREEN = vec4(2.0, 2.0, 2.0, 1.0);
const vec3 MONO_INK = vec3(0.95, 0.92, 0.82);
const float CLEAN_CUT = 0.34;
// Cells a hidden cell looks sideways, up and down for scenery to continue.
const float BACKFILL_REACH = 24.0;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float stageFocus(vec2 uv) {
  vec2 q = abs(uv - 0.5) * 2.0;
  float edge = length(max(q - 0.62, 0.0)) / 0.50;
  return mix(1.0, mix(1.0, 0.30, smoothstep(0.0, 1.0, edge)), uDiorama);
}

float stream(vec2 p, float t) {
  return sin(p.x * 1.7 + t * 0.31 + 1.3 * sin(p.y * 2.3 - t * 0.23))
       + 0.6 * sin(p.y * 3.1 - t * 0.27 + 1.1 * sin(p.x * 4.3 + t * 0.19));
}

vec2 curl(vec2 p, float t) {
  const float e = 0.01;
  float dx = stream(p + vec2(e, 0.0), t) - stream(p - vec2(e, 0.0), t);
  float dy = stream(p + vec2(0.0, e), t) - stream(p - vec2(0.0, e), t);
  return vec2(dy, -dx) / (2.0 * e);
}
${FLOATING}
vec3 dotsAt(vec2 at) {
  return mix(textureLod(uDotsA, at, 0.0).rgb, textureLod(uDotsB, at, 0.0).rgb, uMix);
}

float depthOf(float near) {
  return 1.0 / mix(1.0 / FAR, 1.0, near);
}

// Line strength and nearness of the cell at a position.
vec2 ridge(vec2 at) {
  at = clamp(at, 0.002, 0.998);
  vec3 layers = dotsAt(at);
  return vec2(max(layers.g, 0.16 * contour(at)), layers.b);
}

// The direction a line runs through the cell (0 ─, 1 ╱, 2 │, 3 ╲): the one along which the line
// continues most strongly on both sides, so neighbouring strokes join up. crest is true only
// for the cell in the middle of the line, so a line is one stroke wide and not a band of them.
// At a depth step the cell on the step itself is not drawn, so its neighbours keep their strokes.
int lineRun(vec2 uv, vec2 cell, vec2 own, out bool crest) {
  const vec2 RUN[4] = vec2[4](vec2(1.0, 0.0), vec2(1.0, -1.0), vec2(0.0, 1.0), vec2(1.0, 1.0));
  vec2 side[8];
  int best = 0;
  for (int i = 0; i < 4; i++) {
    side[2 * i] = ridge(uv + RUN[i] * cell);
    side[2 * i + 1] = ridge(uv - RUN[i] * cell);
    if (side[2 * i].x + side[2 * i + 1].x > side[2 * best].x + side[2 * best + 1].x) best = i;
  }
  vec2 one = side[2 * ((best + 2) % 4)];
  vec2 other = side[2 * ((best + 2) % 4) + 1];
  bool depthStep = max(abs(one.y - own.y), abs(other.y - own.y)) > 0.06;
  crest = depthStep || (own.x >= one.x && own.x > other.x);
  return best;
}

int angleToStroke(vec2 grad, int baseLayer) {
  vec2 tangent = vec2(-grad.y, grad.x);
  float ax = abs(tangent.x);
  float ay = abs(tangent.y);
  if (ax > ay * 1.85) return baseLayer;
  if (ay > ax * 1.85) return baseLayer + 2;
  return (tangent.x * tangent.y < 0.0) ? baseLayer + 1 : baseLayer + 3;
}

// Direction from uv to the figure next to it.
vec2 figureSide(vec2 uv, vec2 cell) {
  vec3 best = vec3(0.0);
  for (int k = 0; k < 8; k++) {
    float a = 0.7854 * float(k);
    vec2 dir = vec2(cos(a), sin(a));
    float found = actorAt(uv + dir * cell * (k % 2 == 0 ? 1.0 : 2.0));
    if (found > best.z) best = vec3(dir, found);
  }
  return best.xy;
}

void main() {
  int cols = int(uCellGrid.x);
  vec2 id = vec2(float(gl_VertexID % cols), float(gl_VertexID / cols));
  vec2 uv = (id + 0.5) / uCellGrid;
  vec2 src = uv;
  vec2 stepUv = 0.5 / uCellGrid;

  vec3 c = dotsAt(uv);

  // Pass 1 fills what a figure hides. A turn of the camera uncovers the ground behind it, and each
  // hidden cell continues the scenery from the nearest edge of the figure, so the gap reads as the
  // wall beside it.
  if (uPass > 0.5) {
    vec2 cellUv = 2.0 * stepUv;
    vec2 toward = vec2(0.0);
    float reach = BACKFILL_REACH;
    for (int k = 0; k < 4; k++) {
      vec2 dir = (k % 2 == 0 ? 1.0 : -1.0) * (k < 2 ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
      for (float n = 1.0; n < reach; n++) {
        vec2 at = uv + dir * n * cellUv;
        if (at != clamp(at, 0.0, 1.0)) break;
        // A small step right next to the cell is an edge too: pass 0 leaves cells on a depth edge out.
        if (dotsAt(at).b < c.b - (n < 3.0 ? 0.03 : 0.08)) {
          reach = n;
          toward = dir;
        }
      }
    }
    if (toward != vec2(0.0)) {
      // Depth is soft around a figure, so tone is read two cells past the edge and depth further out.
      src = clamp(uv + toward * (reach + 2.0) * cellUv, 0.002, 0.998);
      c = dotsAt(src);
      c.b = min(c.b, dotsAt(clamp(uv + toward * (reach + 6.0) * cellUv, 0.002, 0.998)).b);
    } else if (inMoat(entityOf(actorAt(uv), c.b), uv, cellUv)) {
      // Pass 0 leaves the ring around a figure empty, since the figure bleeds into it; here the ring
      // continues the scenery beyond it.
      src = clamp(uv - 3.0 * cellUv * figureSide(uv, cellUv), 0.002, 0.998);
      c = dotsAt(src);
    } else {
      gl_Position = OFFSCREEN;
      gl_PointSize = 0.0;
      return;
    }
  }

  vec3 l = dotsAt(src - vec2(stepUv.x, 0.0));
  vec3 r = dotsAt(src + vec2(stepUv.x, 0.0));
  vec3 u = dotsAt(src - vec2(0.0, stepUv.y));
  vec3 d = dotsAt(src + vec2(0.0, stepUv.y));

  float own = max(c.g, 0.16 * contour(src));
  float line = max(own, 0.65 * max(max(l.g, r.g), max(u.g, d.g)));
  float near = c.b;
  vec2 aux = mix(textureLod(uAuxA, src, 0.0).rg, textureLod(uAuxB, src, 0.0).rg, uMix);
  vec3 base = mix(textureLod(uColorA, src, 0.0).rgb, textureLod(uColorB, src, 0.0).rgb, uMix) + 0.03;
  float actor = uPass > 0.5 ? 0.0 : aux.r;
  float glow = aux.g;

  float focus = stageFocus(uv);
  float backdrop = (1.0 - near) * (1.0 - actor);
  float rawTone = clamp((c.r - 0.5) * uContrast + 0.5 + uBrightness, 0.0, 1.0);
  float tone = rawTone * (1.0 - uDepth * 0.75 * backdrop);

  // The line layer of real frames is weak: its 90th percentile lies between 0.01 and 0.09.
  float lineCut = mix(0.015, 0.14, uLine);
  float fineCut = lineCut * 0.55;
  // Dark, flat areas stay empty; figures and near things keep more of their tone.
  float voidCut = mix(0.24, 0.11, max(actor, near * 0.6));

  // Far scenery is drawn on every other cell, so it is less present; contours and lights stay.
  float entity = entityOf(actor, near);
  float scenery = uStaging * (1.0 - entity);
  ivec2 cell = ivec2(id);
  bool skipped = near < 0.35 && (cell.x + cell.y) % 2 != 0;
  // Depth of field in glyphs: scenery behind the figures loses its fine contours and keeps only
  // strong structure lines, so it reads as soft; light there stays a lit surface, not a few strokes.
  float behind = scenery * smoothstep(0.04, 0.30, uCastNear - near);
  float wash = scenery * smoothstep(0.55, 0.85, rawTone);
  float sceneryCut = lineCut * (1.0 + 2.5 * behind);
  tone = mix(tone, rawTone, wash);
  bool thinned = scenery > 0.5 && skipped && line < sceneryCut && glow < 0.25 && wash < 0.3;
  bool moat = uPass < 0.5 && inMoat(entity, uv, 1.0 / uCellGrid);
  // Clean: scenery is toned where the area around a cell carries light, not where single cells
  // happen to pass the cut, so dim fields and stray glyphs in the dark become empty space.
  float around = mix(textureLod(uDotsA, src, 3.0).r, textureLod(uDotsB, src, 3.0).r, uMix);
  float areaTone = clamp((around - 0.5) * uContrast + 0.5 + uBrightness, 0.0, 1.0) * (1.0 - uDepth * 0.75 * backdrop);
  // Just below the cut every other cell stays, so a lit field thins out instead of ending in a ragged edge.
  bool sparse = areaTone < CLEAN_CUT - 0.07 || (cell.x + cell.y) % 2 != 0;
  bool dim = uClean > 0.5 && entity < 0.5 && areaTone < CLEAN_CUT && sparse;

  vec2 grad = vec2((r.r - l.r) + 0.6 * (r.b - l.b), (d.r - u.r) + 0.6 * (d.b - u.b));
  int glyph = -1;
  float strokeBoost = 0.0;
  bool crest = true;
  int run = -1;
  if (uCrisp > 0.5 && uPass < 0.5 && line >= fineCut) {
    run = lineRun(src, 1.0 / uCellGrid, vec2(own, near), crest);
    // Figures stay dense, drawn with every stroke; only things and scenery are reduced to clean lines.
    crest = crest || actor > 0.4;
  }

  if (line >= sceneryCut && crest && uPass < 0.5) {
    glyph = run < 0 ? angleToStroke(grad, 12) : 12 + run;
    strokeBoost = 0.28 + 0.22 * smoothstep(lineCut, lineCut * 2.5, line);
  } else if (line >= fineCut && crest && (actor > 0.15 || near > 0.45) && uPass < 0.5) {
    glyph = run < 0 ? angleToStroke(grad, 16) : 16 + run;
    strokeBoost = 0.16;
  } else if ((tone >= voidCut && !dim) || glow > 0.08) {
    float normT = clamp((tone - voidCut) / max(0.15, 0.96 - voidCut) + 0.35 * glow, 0.0, 0.999);
    // Far, flat scenery only uses the light glyphs.
    float maxRank = mix(5.0, 11.99, clamp(actor + 0.65 * near + glow, 0.0, 1.0));
    glyph = int(floor(normT * maxRank));
  }

  vec2 rnd = vec2(hash(id), hash(id + 23.0));
  vec2 p = uv * vec2(uCellGrid.x / uCellGrid.y, 1.0) * 3.0 + rnd * 0.3;
  vec2 burst = curl(p * 0.6 + rnd * 6.0, uTime * 0.5) * 0.12 + (rnd - 0.5) * 0.55;
  // The rim dissolves scenery and what leaves the picture below, but never a head: a person in the
  // upper part of the picture stays whole up to its edge.
  float kept = mix(inside(uv, uTime), 1.0, actor * smoothstep(0.45, 0.25, uv.y));
  vec2 pos = uv + burst * uScatter * uScatter + fray(uv, kept, rnd.y);

  vec2 lens = TAN_HALF_FOV * vec2(uCellGrid.x / uCellGrid.y, 1.0);
  float z = depthOf(near) * (1.0 - STAGE_GAP * uStaging * entity) + (rnd.x - 0.5) * 1.4 * uScatter;
  vec3 q = vec3((pos - 0.5) * 2.0 * lens * z, z - PIVOT);
  vec2 angle = uOrbit + vec2(0.055 * sin(uTime * 0.29), 0.025 * cos(uTime * 0.21));
  q.xz = mat2(cos(angle.x), -sin(angle.x), sin(angle.x), cos(angle.x)) * q.xz;
  q.yz = mat2(cos(angle.y), -sin(angle.y), sin(angle.y), cos(angle.y)) * q.yz;
  q.z = max(q.z + PIVOT, 0.25);

  float zoom = mix(1.06 + 0.85 * abs(angle.x) + 0.55 * abs(angle.y), 1.0, uFloat);
  vec2 ndc = q.xy / (q.z * lens) * zoom * uFrame;
  float perspective = min(1.85, 1.95 / q.z);
  bool depthEdge = max(abs(r.b - l.b), abs(d.b - u.b)) > 0.06 && uPass < 0.5;

  if (glyph < 0 || depthEdge || hash(id + 29.0) > kept || thinned || moat) {
    gl_Position = OFFSCREEN;
    gl_PointSize = 0.0;
    return;
  }

  float ndcZ = clamp((q.z - 0.25) / (FAR + 2.0), 0.0, 1.0) * 2.0 - 1.0;
  gl_Position = vec4(ndc.x, -ndc.y, ndcZ, 1.0);
  gl_PointSize = ceil(uCellPx * perspective * 1.04);

  vec3 hue = base / max(max(base.r, base.g), base.b);
  float grey = dot(hue, vec3(1.0 / 3.0));
  // Vivid: what the story is about carries its full colour on a filled, lit body, and scenery
  // steps back into dim, cool grey. Pale tints are left alone, so skin and a white dress stay as they are.
  float vivid = uVivid * entity;
  float chroma = max(max(hue.r, hue.g), hue.b) - min(min(hue.r, hue.g), hue.b);
  float dyed = vivid * smoothstep(0.20, 0.55, chroma);
  hue = clamp(grey + 1.32 * (hue - grey), 0.0, 1.0);
  // Away from white only until the weakest channel is used up, which keeps the hue.
  hue = 1.0 - (1.0 - hue) * min(1.0 + 0.6 * dyed, 1.0 / max(1.0 - min(min(hue.r, hue.g), hue.b), 0.001));
  vec3 dye = mix(MONO_INK, mix(hue, vec3(1.0), 0.14 * (1.0 - vivid)), uColor);
  vec3 tint = sceneryTint(dye, scenery * (1.0 + 0.75 * uVivid));

  // A saturated colour is darker than a pale one of the same tone, so dyed areas get light back.
  float lit = mix(tone, sqrt(tone), 0.5 * dyed);
  float inkLevel = clamp(0.28 + 1.05 * lit + strokeBoost + 0.4 * glow, 0.0, 1.3) * (1.0 - (0.1 + 0.12 * uVivid) * scenery);
  float bodyLevel = (0.10 + (0.16 + 0.16 * uVivid) * actor + 0.12 * wash) * lit;
  vGlyph = glyph;
  vInk = tint * inkLevel * focus * (1.0 - 0.45 * uScatter);
  vBody = mix(vec3(0.008, 0.008, 0.014), tint * bodyLevel * focus, 1.0 - 0.5 * uScatter);
  vGlow = (0.08 + 1.15 * glow + 0.35 * strokeBoost + 0.25 * wash) * focus;
}`;

export const ASCII_FS = `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray uAtlas;
uniform float uPass, uSpread, uCellPx;
flat in int vGlyph;
in vec3 vInk;
in vec3 vBody;
in float vGlow;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oGlow;

void main() {
  float sdf = texture(uAtlas, vec3(gl_PointCoord, float(vGlyph))).r;
  float alpha = clamp((sdf - 0.48) * uSpread * uCellPx + 0.5, 0.0, 1.0);
  vec3 col = mix(vBody, vInk, alpha);
  oColor = vec4(col, 1.0);
  oGlow = vec4(vInk * alpha * vGlow, 1.0);
}`;

/** Particle look: points gather on contours, figures and lights, and flat scenery stays empty. */
export const PARTICLE_VS = `#version 300 es
precision highp float;

uniform sampler2D uDotsA, uDotsB, uColorA, uColorB, uAuxA, uAuxB;
uniform vec2 uGrid, uOrbit;
uniform float uMix, uTime, uScatter, uPointPx, uContrast, uBrightness, uLine, uColor, uDepth, uDiorama;
uniform float uFocus, uAperture, uVeil, uPass;
out vec3 vColor;
out float vGlow;

const float TAN_HALF_FOV = 0.45;
const float PIVOT = 2.0;
const float FAR = 3.5;
const vec4 OFFSCREEN = vec4(2.0, 2.0, 2.0, 1.0);
const vec3 MONO_INK = vec3(0.93, 0.91, 0.80);

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float stageFocus(vec2 uv) {
  vec2 q = abs(uv - 0.5) * 2.0;
  float edge = length(max(q - 0.60, 0.0)) / 0.52;
  return mix(1.0, mix(1.0, 0.28, smoothstep(0.0, 1.0, edge)), uDiorama);
}

float stream(vec2 p, float t) {
  return sin(p.x * 1.7 + t * 0.31 + 1.3 * sin(p.y * 2.3 - t * 0.23))
       + 0.6 * sin(p.y * 3.1 - t * 0.27 + 1.1 * sin(p.x * 4.3 + t * 0.19));
}

vec2 curl(vec2 p, float t) {
  const float e = 0.01;
  float dx = stream(p + vec2(e, 0.0), t) - stream(p - vec2(e, 0.0), t);
  float dy = stream(p + vec2(0.0, e), t) - stream(p - vec2(0.0, e), t);
  return vec2(dy, -dx) / (2.0 * e);
}
${FLOATING}
vec3 dotsAt(vec2 at, float lod) {
  return mix(textureLod(uDotsA, at, lod).rgb, textureLod(uDotsB, at, lod).rgb, uMix);
}

float depthOf(float near) {
  return 1.0 / mix(1.0 / FAR, 1.0, near);
}

void main() {
  int cols = int(uGrid.x);
  vec2 id = vec2(float(gl_VertexID % cols), float(gl_VertexID / cols));
  vec2 rnd = vec2(hash(id), hash(id + 17.0));
  vec2 uv = (id + rnd) / uGrid;

  float rim = inside(uv, uTime);
  if (hash(id + 29.0) > rim) {
    gl_Position = OFFSCREEN;
    return;
  }

  vec2 src = uv;
  vec3 dots = dotsAt(uv, 0.0);
  bool depthEdge = abs(dots.b - dotsAt(uv, 2.0).b) > 0.04;

  if (uPass > 1.5) {
    float reach = exp2(2.0 + hash(id + 91.0) * 5.0);
    float turn = hash(id + 57.0) * 6.2832;
    vec2 texel = 1.0 / vec2(textureSize(uDotsA, 0));
    float farthest = dots.b;
    for (int k = 0; k < 6; k++) {
      float a = turn + 1.0472 * float(k);
      vec2 at = uv + vec2(cos(a), sin(a)) * reach * texel;
      float n = dotsAt(at, 0.0).b;
      if (n < farthest) {
        farthest = n;
        src = at;
      }
    }
    if (dots.b - farthest < 0.08) {
      gl_Position = OFFSCREEN;
      return;
    }
    dots = dotsAt(src, 0.0);
  }

  vec2 aux = mix(textureLod(uAuxA, src, 0.0).rg, textureLod(uAuxB, src, 0.0).rg, uMix);
  vec3 base = mix(textureLod(uColorA, src, 0.0).rgb, textureLod(uColorB, src, 0.0).rgb, uMix) + 0.03;
  float entity = entityOf(aux.r, dots.b);
  float scenery = uStaging * (1.0 - entity);
  if (inMoat(entity, src, 1.5 / vec2(textureSize(uAuxA, 0)))) {
    gl_Position = OFFSCREEN;
    return;
  }

  bool veil = uPass < 0.5 && hash(id + 73.0) < uVeil * 0.45;
  float near = veil ? dotsAt(uv, 3.0).b : dots.b;

  float line = max(dots.g, 0.35 * contour(src));
  float backdrop = (1.0 - dots.b) * (1.0 - aux.r);
  float tone = clamp((dots.r - 0.5) * uContrast + 0.5 + uBrightness, 0.0, 1.0);
  tone *= (1.0 - uDepth * backdrop) * stageFocus(uv);

  vec2 p = uv * vec2(uGrid.x / uGrid.y, 1.0) * 3.0 + rnd * 0.4;
  vec2 drift = curl(p, uTime) * (0.0010 + 0.0028 * (1.0 - tone));
  vec2 burst = curl(p * 0.6 + rnd * 6.0, uTime * 0.5) * 0.10 + (rnd - 0.5) * 0.6;
  vec2 pos = uv + drift + burst * uScatter * uScatter + fray(uv, rim, rnd.y);

  vec2 lens = TAN_HALF_FOV * vec2(uGrid.x / uGrid.y, 1.0);
  float z = depthOf(near) * (1.0 - STAGE_GAP * uStaging * entity) + (rnd.x - 0.5) * (0.04 + 1.5 * uScatter);
  vec3 q = vec3((pos - 0.5) * 2.0 * lens * z, z - PIVOT);
  vec2 angle = uOrbit + vec2(0.07 * sin(uTime * 0.31), 0.03 * cos(uTime * 0.23));
  q.xz = mat2(cos(angle.x), -sin(angle.x), sin(angle.x), cos(angle.x)) * q.xz;
  q.yz = mat2(cos(angle.y), -sin(angle.y), sin(angle.y), cos(angle.y)) * q.yz;
  q.z = max(q.z + PIVOT, 0.25);

  float zoom = mix(1.08 + 0.9 * abs(angle.x) + 0.6 * abs(angle.y), 1.0, uFloat);
  vec2 ndc = q.xy / (q.z * lens) * zoom * uFrame;
  float perspective = min(2.2, 1.9 / q.z);

  bool prepass = uPass > 0.5 && uPass < 1.5;
  float bias = prepass ? 0.0 : 0.10;
  float ndcZ = clamp((q.z - bias - 0.25) / (FAR + 2.0), 0.0, 1.0) * 2.0 - 1.0;

  if (prepass) {
    gl_Position = depthEdge ? OFFSCREEN : vec4(ndc.x, -ndc.y, ndcZ, 1.0);
    gl_PointSize = uPointPx * 1.7 * perspective;
    return;
  }

  // Sparse on flat scenery, dense on contours, figures and lights.
  float salience = mix(0.22, 1.0, max(aux.r, max(smoothstep(uLine * 0.6, uLine * 1.6, line), aux.g)));
  // Scenery gets a little sparser the farther back it lies; contours are never thinned.
  float sparse = mix(1.0, mix(0.7, 0.95, dots.b), scenery);
  float keepProb = ((0.03 + 0.85 * tone * salience) * sparse + 1.35 * line) * (uPass > 1.5 ? 0.45 : 1.0);
  // Particles fade in and out around their threshold instead of popping, so calm scenes do not twinkle.
  float keep = smoothstep(0.0, 0.12, keepProb - hash(id + 41.0));
  bool kept = keep > 0.0;

  // The lens focuses on the figures, which stand STAGE_GAP in front of their measured depth.
  float blur = 1.0 + uAperture * abs(1.0 / q.z - 1.0 / (depthOf(uFocus) * (1.0 - STAGE_GAP * uStaging)));
  float size = (0.75 + 1.25 * tone + 0.9 * line) * perspective * blur;
  gl_Position = kept ? vec4(ndc.x, -ndc.y, ndcZ, 1.0) : OFFSCREEN;
  gl_PointSize = uPointPx * size;

  vec3 hue = base / max(max(base.r, base.g), base.b);
  float grey = dot(hue, vec3(1.0 / 3.0));
  hue = clamp(grey + 1.25 * (hue - grey), 0.0, 1.0);
  vec3 tint = sceneryTint(mix(MONO_INK, mix(hue, vec3(1.0), 0.08), uColor), scenery);
  float level = (0.05 + 1.35 * pow(tone, 1.25) + 0.45 * line) / max(0.7, 0.32 * size * size) * (1.0 - 0.1 * scenery);
  vColor = tint * level * keep * (veil ? 0.55 : 1.0) * (1.0 - 0.5 * uScatter);
  vGlow = 0.12 + aux.g;
}`;

export const PARTICLE_FS = `#version 300 es
precision highp float;
uniform float uPass;
in vec3 vColor;
in float vGlow;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oGlow;
void main() {
  float radius = length(gl_PointCoord - 0.5);
  if (uPass > 0.5 && uPass < 1.5 && radius > 0.5) discard;
  float soft = smoothstep(0.5, 0.12, radius);
  oColor = vec4(vColor * soft, 1.0);
  oGlow = vec4(vColor * soft * vGlow, 1.0);
}`;

/** Dual-Kawase downsample (5 taps at half-texel offsets). */
export const DOWN_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uHalfTexel;
out vec4 oColor;
void main() {
  vec2 h = uHalfTexel;
  vec4 sum = texture(uSrc, vUv) * 4.0;
  sum += texture(uSrc, vUv - h) + texture(uSrc, vUv + h);
  sum += texture(uSrc, vUv + vec2(h.x, -h.y)) + texture(uSrc, vUv - vec2(h.x, -h.y));
  oColor = sum / 8.0;
}`;

/** Dual-Kawase upsample (8 taps on a tent). */
export const UP_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uHalfTexel;
out vec4 oColor;
void main() {
  vec2 h = uHalfTexel;
  vec4 sum = texture(uSrc, vUv + vec2(-2.0 * h.x, 0.0)) + texture(uSrc, vUv + vec2(2.0 * h.x, 0.0));
  sum += texture(uSrc, vUv + vec2(0.0, -2.0 * h.y)) + texture(uSrc, vUv + vec2(0.0, 2.0 * h.y));
  sum += 2.0 * (texture(uSrc, vUv + h) + texture(uSrc, vUv - h));
  sum += 2.0 * (texture(uSrc, vUv + vec2(h.x, -h.y)) + texture(uSrc, vUv - vec2(h.x, -h.y)));
  oColor = sum / 12.0;
}`;

/** Final: scene + bloom, soft filmic shoulder, cinema vignette. */
export const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene, uBloom;
uniform float uBloomStrength;
out vec4 oColor;
void main() {
  vec3 color = texture(uScene, vUv).rgb + texture(uBloom, vUv).rgb * uBloomStrength;
  color = color / (1.0 + max(color - 0.8, 0.0));
  float vignette = smoothstep(1.25, 0.40, length((vUv - 0.5) * vec2(1.2, 1.0)));
  oColor = vec4(color * mix(0.82, 1.0, vignette), 1.0);
}`;
