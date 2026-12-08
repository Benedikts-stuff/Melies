# `Méliès` (powered by `picasscii`) — Master Architecture & Execution Blueprint

> *"Georges Méliès turned spoken dreams into the first poetic cinema — inventing cuts, dissolves, and hand-tinted fantasy worlds. Inside `Méliès`, `picasscii` acts as the minimalist sculptor & painter: decoding high-dimensional video latent worlds directly into 3D negative-space ASCII strokes and living light particles as you tell a story."*

- **Overarching Studio & Package (`Méliès`):**
  - **GitHub:** `Benedikts-stuff/melies` (MIT License)
  - **PyPI:** `pip install melies` (CLI: `melies stage` / `melies export`)
- **Visual Latent-to-3D-Stylization Model (`picasscii`):**
  - **Hugging Face:** `BNENGL/picasscii` (`from melies.picasscii import PicassciiDecoder`) — ~35M-parameter causal neural decoder replacing `WanVAE.decode()`. Maps raw 16-channel `Wan2.1` video latents directly into **6 universal 3D stylization layers (`MLF3`)**, enabling real-time 60-FPS rendering in **3D Negative-Space ASCII**, **3D Particle Dispersion**, or **Ordered Dither** without retraining.

---

## 1. End-to-End Pipeline & Swappable Quality Tiers

```mermaid
flowchart LR
    subgraph Input["1. Méliès Conversational Regie"]
        Mic["Microphone Stream (faster-whisper)"] --> Brain["StoryBrain (Local LLM OR Cloud API)"]
        Txt["Live Text Input"] --> Brain
        State["Timeline (ADVANCE | REVISE | UNDO) + WorldState + Clean StoryScript"] <--> Brain
    end

    subgraph PicassciiCore["2. Swappable Video Backbone + picasscii Decoder"]
        Brain -->|"Anime Chiaroscuro Shot + Context Transition"| Gen["Swappable Wan2.1 Generator (1.3B Fast | 14B Ultra | Cloud)"]
        Gen -->|"Calm Ambient Motion During Silence"| Gen
        Gen -->|"Raw 16-ch Latents Z (52x30)"| Dec["BNENGL/picasscii (~35M Params -> MLF3 6-Layer 3D Surface)"]
    end

    subgraph Stage["3. Volumetric 3D WebGL2 Stage & Post"]
        Dec -->|"416x240 Tone/Line/Near + 208x120 Color/Actor/Glow"| WebGL["Méliès 3D WebGL2 Stage (3D ASCII | 3D Particles | Dither + Orbit/Dolly)"]
        State --> Post["Post-Session Voiceover + Score -> .mp4"]
    end
```

### Guiding Principle: **Playable End-to-End Demo First — Zero Multi-Week Blind Alleys**
Once `BNENGL/picasscii` v1 finishes its overnight Phase-2 run, **Phase 3 immediately wires the playable end-to-end storytelling demo** (using swappable `LongLive-1.3B` / `Wan2.1-14B` + Cloud/Local `StoryBrain`) so we test real human storytelling immersion **on Day 2** before investing GPU days into any secondary fine-tunes.

---

## 2. Core Components in Detail

### A. `Méliès StoryBrain` & Interactive `StoryTimeline`
1. **Conversational Intent Routing (`ADVANCE` | `REVISE` | `UNDO`):**
   - **`ADVANCE` (New Story Beat):** Checkpoints `(WorldState, tail_latents)` (~200 KB in RAM), appends a new `StoryChapter`, emits both the visual prompt and a **polished literary narration line (`clean_narration`)**, and infers the film transition from context (`CONTINUOUS`, `HARD_CUT`, `MATCH_CUT`, or `DISSOLVE`).
   - **`REVISE` (Live Regie Tweak — *"Nutze lieber Farben Richtung Lila"*, *"Stell sie düsterer dar"*):** Deletes and replaces the active chapter's clip by rolling back to the previous chapter's latent checkpoint and updating `WorldState`, without polluting `clean_narration`.
   - **`UNDO`:** Pops the last chapter and resumes from the previous chapter's calm ambient state.
2. **Calm Ambient & Settling Motion During Thinking Pauses (Zero Plot Invention):** While silent, the engine never invents new plot twists or cuts; raindrops keep falling, lights drift softly, and characters settle naturally (e.g., from sitting upright on the sofa into lying down) — with long thinking pauses trimmed in the saved timeline.
3. **Locked Visual Style DNA:** High-end 2D anime film art (*Makoto Shinkai / Satoshi Kon inspired*), clean contour lines, smooth noise-free cel surfaces, luminous atmospheric chiaroscuro lighting, and `medium / three-quarter` framing (~60% figure height) so postures and emotions read clearly. *(Edge fading happens solely in the WebGL2 shader, never as literal theater words in the video prompt.)*

### B. Swappable Latent Video Generators (`GeneratorBackend` Protocol)
Because `Wan2.1-1.3B` and `Wan2.1-14B` share the **identical 16-channel `Wan-VAE` latent space**, `BNENGL/picasscii` works across all tiers without modification:
- **Tier 1 — Fast Interactive (`NVlabs/LongLive-1.3B`, ~8.5 GB VRAM):** ~1.5–2s latency with `KV-Recache` for rapid live improvisation.
- **Tier 2 — Flagship Local Quality (`Wan2.1-T2V-14B` INT8/FP8 + 4-Step `CausVid`/`LightX2V` LoRA, ~15–17 GB VRAM):** Fits on a single 24 GB RTX 3090 because `PicassciiDecoder` skips the heavy `WanVAE.decode()` pixel step; delivers dramatically superior anatomy, subtle body language, and scene depth in ~4–6s per beat (acceptable delay for high immersion, or usable as a 1-click **"Master Timeline in 14B"** pass).
- **Tier 3 — Pluggable Cloud Backend:** Optional remote generator/API adapter when running on laptops without a 24 GB GPU.

### C. Your Custom Model: `BNENGL/picasscii` (`PicassciiDecoder` — `MLF3` Format)
~35M-parameter causal 3D/2D architecture (`CausalConv3d` + `SpatialAttention` + `CrossScaleAttention` + `PixelShuffle`) mapping `Wan2.1` latents `(B, 16, T', 30, 52)` directly at `4×` temporal upsampling (`4T' - 3` frames) into **6 style-agnostic 3D physical layers**:
- **`dots` (`416 × 240`, `8×` spatial super-resolution):**
  1. **`tone`**: Local-HDR shadow-lifted cel luminance (prevents foreground figures from sinking into black against bright windows).
  2. **`line`**: Crisp contour & silhouette ink-line strength.
  3. **`near`**: Temporally smoothed normalized 3D disparity / depth.
- **`color` (`208 × 120`, `4×` spatial):** Local scene RGB color.
- **`aux` (`208 × 120`, `4×` spatial):**
  5. **`actor`**: Flow-stabilized foreground subject matte (MIT `UperNet` ADE20K teacher).
  6. **`glow`**: Emissive focal light intensity driving Dual-Kawase bloom.

*(Surface normals for 3D lighting, tangent angles for directional ASCII strokes `─ ╱ │ ╲`, and frame motion deltas are derived analytically in 3 lines of GLSL from these 6 layers — keeping bandwidth minimal and model capacity sharp.)*

### D. Volumetric 3D WebGL2 „Méliès Stage“ (`stage/`)
Supports live 1-key switching across three 60-FPS looks on the exact same `MLF3` stream:
1. **`[A]` 3D Negative-Space ASCII (Primary Signature Look):** Shadows and dim backdrops remain calm dark negative space (~25–35% void), lit forms use a 12-step tonal ramp (`· ∙ : ~ - = + * ░ ▒ # ▓`) + subtle body tint, and contours pop as directional `─ ╱ │ ╲` strokes lifted into 3D space.
2. **`[P]` 3D Negative-Space Particle Dispersion:** Sand/light particles crystallize densely along contours, actors, and light sources while dissolving flat walls into calm negative space and scattering across 3D space during scene transitions.
3. **`[M]` Ordered Dither:** Classic Bayer / organic stipple print mode.

**Pushing 2.5D Closer to True Volumetric 3D (Two-Step Track):**
- **Step 1 — Zero-Training Volumetric Shader Upgrade (Included in Day-2 Demo):**
  - **Volumetric 3D Shell Thickness:** Inflate foreground `actor`/`prop` depth profiles smoothly from their silhouette center ($\Delta z$ rounded extrusion + multi-slice depth skirts) so characters and objects have real 3D body thickness rather than paper-thin flat sheets when orbiting.
  - **3D Surface-Normal Relighting & Scroll Dolly-Zoom:** Derive 3D normals $(-\partial_x z, -\partial_y z, 1)$ in GLSL for live view-dependent 3D rim lighting, and enable **Mouse-Wheel 3D Dolly-Zoom** (leaning *into* the 3D stage room, not just tilting `±11°`) alongside parallax backfill.
- **Step 2 — Optional Post-Demo 4D Persistent Room Memory (`CUT3R` / `MoGe`):**
  - *Only after Demo v1 is validated:* Feed generated chunks through an online feed-forward metric 3D pointmap updater (`CUT3R` / `MoGe`, ~60 ms/frame on RTX 3090) so static room geometry accumulates persistently in 3D space across camera pans while actors move dynamically inside it.

---

## 3. Clean Repository Structure

Code lives in `/home/benedikt/melies`, while weights, caches (`HF_HOME`), and training shards reside strictly on `/mnt/mimo/melies-data`:

```text
/home/benedikt/melies/
├── pyproject.toml                  # uv-managed, Python 3.12, package name `melies`, strict ruff & mypy
├── BLUEPRINT.md                    # Single source of truth architecture & roadmap
├── CLAUDE.md                       # Hardware, disk, licensing & code-style guardrails
├── LICENSE                         # MIT
├── src/
│   └── melies/                     # Shippable PyPI package (`pip install melies`)
│       ├── __init__.py
│       ├── picasscii/              # Visual latent-to-3D-layer subsystem (`BNENGL/picasscii`)
│       │   ├── decoder.py          # ~35M Causal 3D/2D PicassciiDecoder (PyTorchModelHubMixin)
│       │   ├── frames.py           # Binary MLF3 6-layer serialization
│       │   ├── glyphs.py           # 128-glyph Extended Artist Palette
│       │   └── generator.py        # Swappable Wan2.1 (1.3B LongLive | 14B CausVid | Cloud) engine
│       ├── brain/
│       │   ├── state.py            # WorldState, StoryChapter & StoryTimeline checkpoints
│       │   ├── director.py         # Intent router (ADVANCE | REVISE | UNDO) & prose polisher
│       │   └── providers.py        # Pluggable Cloud API & Local LLM providers
│       ├── stream/
│       │   ├── audio.py            # Low-latency faster-whisper microphone VAD & chunker
│       │   ├── audio_mix.py        # Post-session chapter-synced TTS voiceover, score & MP4 muxer
│       │   └── server.py           # Binary MLF3 WebSocket streamer (FastAPI)
│       └── cli.py                  # `melies stage` & `melies export` CLI
├── stage/                          # MIT-licensed TypeScript + WebGL2 3D Browser Stage
│   ├── src/
│   │   ├── gl/                     # SDF font atlas, 3D ASCII / Particle / Dither shaders & renderer
│   │   ├── audio/                  # Mic capture & optional 0-VRAM headphone ambient soundscape
│   │   └── ui/                     # Minimalist dark cinema UI, chapter strip & MP4 exporter
│   └── package.json
├── tests/                          # Fast pytest unit & tensor-shape suite
└── research/                       # Excluded from wheel; training `BNENGL/picasscii` & benchmarks
    ├── teacher_shader.py           # MIT UperNet + DepthAnythingV2-Small -> MLF3 6-layer teacher
    ├── longlive_prompts.py         # Curated Shinkai/Kon anime medium-shot prompt generator
    ├── stream_dataset.py           # Super-resolution (1248x720 -> 52x30 WanVAE) shard builder
    ├── train_picasscii.py          # bf16 trainer with gradient-edge & latent-gated anti-flicker loss
    └── run_phase2.sh               # Sequential overnight Phase-2 pipeline
```

---

## 4. Pragmatic „Demo-First“ Execution Roadmap

| Phase | Target Window | Deliverable |
| :--- | :--- | :--- |
| **Phase 1: Teacher & 3D WebGL2 Stage** | **Done** | `MLF3` 6-layer teacher (MIT `UperNet` + `DepthAnythingV2-Small` + local HDR lift) & 60-FPS 3D WebGL2 Stage (`[A]` 3D Negative-Space ASCII, `[P]` 3D Particles, `[M]` Dither with mouse orbit & dispersion). |
| **Phase 2: `BNENGL/picasscii` v1 Training** | **Running Overnight** | `run_phase2.sh`: Blender CC-BY shards + 300 `LongLive` anime clips $\rightarrow$ train ~35M `PicassciiDecoder` on RTX 3090. |
| **Phase 3: FIRST PLAYABLE END-TO-END DEMO** | **Next (Day 2 — Priority #1!)** | Wire Mic (`faster-whisper`) + `StoryBrain` (Cloud API or Local LLM, `ADVANCE \| REVISE \| UNDO`) + Swappable `1.3B` / `14B` Generator + trained `PicassciiDecoder` + **Volumetric 3D Shell / Dolly-Zoom / 3D Normal-Light** in `stage/`. **Test real live storytelling immediately!** |
| **Phase 4: Immersion Multipliers & Custom LoRAs** | Days 3–4 *(Only after Demo v1 feels great!)* | Add reactive headphone ambient soundscape + post-session TTS/music `.mp4` export; optionally train **`BNENGL/melies-noir-lora`** (locked negative-space style on `Wan2.1`), **`BNENGL/melies-director-4b`**, or plug in **`CUT3R` / `MoGe`** persistent 4D room geometry. |
| **Phase 5: Benchmark & Public Launch** | Days 5–6 | Benchmark `BNENGL/picasscii` speedup/VRAM vs. `WanVAE.decode()`; publish weights to Hugging Face, `melies` to PyPI/GitHub, and record the showcase film. |
