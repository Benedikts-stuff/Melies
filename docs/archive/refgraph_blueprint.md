# `refgraph` — Master Architecture & Execution Blueprint

**One-Line Pitch:** Build exact, typed citation and override graphs across 10,000+ legal, regulatory, and technical documents in minutes on a single GPU — catching implicit aliases and missing external documents without LLM API costs.

- **Languages & Domains:** Bilingual (**English + German**) across Legislation & Case Law (`EUR-Lex`, `gesetze-im-internet`, `Open Legal Data`) and Technical Standards (`IETF RFCs`).
- **Release Artifacts (MIT License — GitHub: `Benedikts-stuff/refgraph` | Hugging Face: `BNENGL`):**
  1. **PyPI Package:** `pip install refgraph` (with optional `refgraph[pdf]`) + CLI `refgraph`
  2. **Hugging Face Model Suite:** `BNENGL/refgraph-extractor-base`, `BNENGL/refgraph-retriever-base`, `BNENGL/refgraph-linker-base` (built natively on `jhu-clsp/mmBERT-base`, 8,192 context, zero `trust_remote_code` required, ~1.5 GB combined VRAM in `bf16`)
  3. **Public Benchmark:** `BNENGL/refgraph-bench` (4 difficulty tiers with document-level holdout)
  4. **Interactive Demo:** CPU/ZeroGPU Hugging Face Space (`BNENGL/refgraph-demo`) + standalone HTML graph explorer

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph Ingest["1. Corpus Indexing (Once)"]
        Docs["10,000+ Docs (.md, .xml, .html, .txt, .pdf)"] --> Parser["Hierarchical Clause Parser"]
        Parser --> Index["Target Index (Nodes + Local Aliases + Hybrid BM25 & Dense Vectors)"]
    end

    subgraph Extract["2. Mention & Alias Extraction"]
        Docs --> Ext["refgraph-extractor-base (8k Context BIOES + Alias Tracker)"]
        Ext --> Mentions["Enriched Reference Queries"]
    end

    subgraph Match["3. Two-Stage Corpus Grounding"]
        Mentions --> Ret["refgraph-retriever-base (Asymmetric Bi-Encoder + BM25 RRF)"]
        Index --> Ret
        Ret --> TopK["Top-15 Candidate Clauses"]
        TopK --> Link["refgraph-linker-base (Cross-Encoder + Calibrated NIL Gate)"]
        Link --> Graph["Typed Reference Graph (CITES | DEFINES | OVERRIDES | SUPERSEDES + EXTERNAL Stubs)"]
    end
```

> [!IMPORTANT]
> **Why `Doc 1 -> Doc 999` works even when names differ completely:**
> Before matching, `Parser` extracts each target document's official title, identifier codes, section headers, and self-declared short names, while `refgraph-extractor-base` resolves intra-document shorthand definitions (e.g., *"Verordnung (EU) 2024/1689 (im Folgenden: KI-VO)"* on page 1 enriches *"gemäß Art. 6 KI-VO"* on page 42) before `refgraph-retriever-base` searches the asymmetric vector + lexical index.

---

## 2. Graph Schema & Public Python API

### Node & Edge Schema

| Entity | Fields | Semantics |
| :--- | :--- | :--- |
| **`Node`** | `id`, `doc_id`, `parent_id`, `level` (`DOCUMENT` \| `CLAUSE` \| `EXTERNAL`), `title`, `number`, `aliases`, `text` | Hierarchical tree per document (`BGB` $\rightarrow$ `BGB::§823` $\rightarrow$ `BGB::§823::Abs1`) plus auto-clustered `EXTERNAL` stub nodes for out-of-corpus targets. |
| **`Edge`** | `source_node_id`, `target_node_id`, `relation` (`CITES` \| `DEFINES` \| `OVERRIDES` \| `SUPERSEDES`), `is_external`, `confidence`, `span`, `mention_text`, `resolved_hint` | Directed semantic dependency between exact clauses or whole documents. |

### Target Code Aesthetics & Developer Experience

Every file inside `src/refgraph/` adheres to strict visual clarity: Python 3.12+ native type syntax, dataclasses, clean vertical rhythm, concise Google-style docstrings on public interfaces only, and zero redundant inline comments.

```python
from pathlib import Path
from refgraph import EdgeType, RefGraph

engine = RefGraph.from_pretrained(device="cuda", batch_size=64)

graph = engine.build(
    Path("./regulatory_corpus"),
    glob="**/*.md",
    min_confidence=0.65,
)

overrides = graph.edges(relation=EdgeType.OVERRIDES, include_external=False)
missing_docs = graph.external_targets(min_inbound_refs=3)

nx_graph = graph.to_networkx()
graph.to_parquet("./output/corpus_graph")
graph.save_html("./output/interactive_graph.html")
```

CLI counterpart:

```bash
refgraph build ./regulatory_corpus -o ./output/graph --html ./output/preview.html
```

---

## 3. Neural Model Suite Specification

All three models fine-tune **`jhu-clsp/mmBERT-base`** (~307M total / ~110M non-embedding parameters, 8,192 max tokens, MIT license, native `ModernBert` architecture with unpadded FlashAttention).

### Model 1: `refgraph-extractor-base`
- **Task:** Long-context token span extraction (`B-REF`, `I-REF`, `E-REF`, `S-REF`, `O`) + auxiliary `B-ALIAS_DEF` / `I-ALIAS_DEF` tagging to capture local definitions (*"hereinafter referred to as..."*, *"nachfolgend ... genannt"*).
- **Windowing:** 8,192-token sliding windows (stride 7,168), always prepending the document header + first 512 tokens so document-opening definitions stay in attention scope even on page 80.
- **Loss:** Focal Cross-Entropy + span-boundary consistency loss.

### Model 2: `refgraph-retriever-base`
- **Task:** Asymmetric dense retrieval paired with fast lexical BM25 via Reciprocal Rank Fusion (RRF).
- **Formatting:**
  - Query input: `[CLS] [QRY] <doc_title> | <local_alias_expansion> | <left_ctx> <ref>mention</ref> <right_ctx>`
  - Target input: `[CLS] [TGT] <doc_title> | <identifiers_and_aliases> | <section_breadcrumb> | <clause_text>`
- **Projection & Pooling:** Mean-pooled normalized 768-d embeddings (with Matryoshka loss supporting 256-d / 768-d) so 300,000 clause vectors take **< 300 MB RAM** in `float16`.
- **Loss:** Symmetric/Asymmetric InfoNCE with in-batch negatives + 7 mined hard negatives per positive.

### Model 3: `refgraph-linker-base`
- **Task:** Joint candidate verification, `EXTERNAL / NIL` detection, and 4-way relation classification (`CITES`, `DEFINES`, `OVERRIDES`, `SUPERSEDES`).
- **Architecture:** Cross-encoder scoring `(marked_query_context, candidate_target)` for each of the Top-15 retriever candidates, followed by a lightweight listwise calibration head over the 15 candidate logits + a learned `NIL` logit (`z_nil`), trained with temperature scaling so `confidence` reflects true empirical precision.
- **Why Listwise + `NIL` Logit Wins:** Instead of an arbitrary cosine cutoff, the model sees whether *one* candidate stands out clearly over siblings or whether *all 15* candidates miss a critical norm number/year/jurisdiction — routing cleanly to an `EXTERNAL` stub node.

---

## 4. Data & 3090-Distillation Pipeline

> [!WARNING]
> **Disk Budget Guardrail:** `/` has only 14 GB free while `/mnt/mimo` has 37 GB free. All raw downloads, intermediate shards, Hugging Face caches (`HF_HOME`), and training checkpoints MUST reside under `/mnt/mimo/refgraph-data/` as Zstd-compressed Parquet files with automatic stage cleanup, capping peak disk usage strictly below **24 GB**.

### Ground-Truth Sources (Zero Label Noise)

1. **`EUR-Lex` (EN + DE aligned via CELLAR / HTML):**
   - Native inline `<a href="...celex...">` anchor spans give exact character offsets + exact target document & article IDs in both English and German.
   - Official EUR-Lex metadata (`amends`, `repeals`, `derogates_from`, `cites`) seeds high-precision `SUPERSEDES`, `OVERRIDES`, and `CITES` labels, augmented by clause-level cues (*"by way of derogation from"*, *"abweichend von"*, *"for the purposes of"*, *"im Sinne von"*).
2. **German Statutes & Case Law (`gesetze-im-internet` XML + `Open Legal Data`):**
   - Statutory XMLs build a 100% clean hierarchical target tree (`Law -> § / Art. -> Abs.`).
   - Rather than trusting noisy legacy regex fields in `Open Legal Data`, we run a high-precision deterministic canonical anchor resolver (`§ X Abs. Y <KnownLawAbbrev>` and unambiguous docket numbers) to keep **only 99.5%+ precision anchors** as seed positives, then synthetically harden them in Stage 2.
3. **`IETF RFCs` (EN XML/HTML):**
   - Clean technical specifications with explicit `<xref target="RFC9110" section="9.3"/>` tags and header relations (`Updates`, `Obsoletes`).

### Synthetic Hardening & Hard-Negative Mining on 1x RTX 3090

```mermaid
flowchart TD
    Seed["500k Clean Explicit Links (EUR-Lex EN/DE + DE-Law + RFCs)"] --> Split["Strict Document-Level Holdout Split (Train 85% / Val 5% / Test 10%)"]
    Split --> Rewrite["vLLM on RTX 3090 (Quantized 14B/32B Teacher): Rewrite 45% of Explicit Spans into Tier-2 Aliases & Tier-3 Implicit Descriptions"]
    Rewrite --> Verify["Cycle-Consistency Filter: Reject Rewrites That Drop Mandatory Disambiguating Facts"]
    Verify --> TrainRet["Train Retriever v1 on Ryzen 5950X + RTX 3090"]
    TrainRet --> Mine["Mine Top-15 Hard Negatives Across Full Corpus (Same Law Wrong §, Sibling Rulings, Amended Versions)"]
    Mine --> Drop["Apply 30% Target-Document Dropout -> TrueEXTERNAL / NIL Examples"]
    Drop --> TrainFinal["Train Final Extractor, Retriever v2 & Calibrated Linker"]
```

---

## 5. Repository Structure & Quality Standards

Code lives cleanly in `/home/benedikt/refgraph`, strictly separating the shippable library from research pipelines:

```text
/home/benedikt/refgraph/
├── pyproject.toml              # uv-managed, builds ONLY src/refgraph into wheel
├── README.md                   # Quickstart, architecture diagram, benchmark & ablations
├── LICENSE                     # MIT
├── src/
│   └── refgraph/               # Shippable PyPI package (< 2,200 LoC, 100% typed)
│       ├── __init__.py         # Clean public exports: RefGraph, Graph, Node, Edge, EdgeType
│       ├── schema.py           # Immutable dataclasses & serialization (Parquet/JSON/NetworkX)
│       ├── parser.py           # Hierarchical splitter (.md, .txt, .xml, .html + optional [pdf])
│       ├── index.py            # Hybrid dense + BM25 corpus index with RRF fusion
│       ├── models/
│       │   ├── extractor.py    # 8k sliding-window span + local alias extractor
│       │   ├── retriever.py    # Asymmetric bi-encoder wrapper
│       │   └── linker.py       # Cross-encoder + listwise NIL & relation head
│       ├── pipeline.py         # End-to-end batched GPU/CPU orchestrator (RefGraph)
│       ├── viz.py              # Zero-server standalone HTML graph explorer
│       └── cli.py              # Clean CLI (`refgraph build ...`)
├── tests/                      # Fast unit + integration tests (pytest, < 10s runtime)
└── research/                   # Excluded from wheel; reproducible science & training
    ├── data/                   # Streaming EUR-Lex, gesetze-im-internet, OLD & RFC builders
    ├── distill/                # vLLM synthetic alias/implicit rewriter & verifier
    ├── train/                  # Extractor, Retriever, Hard-Negative Mining & Linker trainers
    ├── bench/                  # refgraph-bench builder + Regex / BGE-M3 / LLM baselines
    └── space/                  # Gradio / HTML Hugging Face Space app
```

> [!TIP]
> **Enforced Code Hygiene:** Every commit passes `ruff format --check`, `ruff check` (`E`, `F`, `I`, `UP`, `B`, `SIM`), and `mypy --strict src/refgraph`. Functions stay focused (< 50 lines), naming is self-documenting, and comments explain *why* (invariants, math, edge cases), never *what*.

---

## 6. Scientific Benchmark (`refgraph-bench`) & Baselines

To make the release undeniable for research internship reviewers, `refgraph-bench` evaluates end-to-end **Span-to-Target Clause Macro-F1**, **Recall@15**, **Calibrated NIL-F1**, and **Throughput (pages/sec on 1x RTX 3090)** across four stratified buckets:

1. **Tier 1 — Explicit Citations:** Standard statutory/RFC identifiers (`§ 823 Abs. 1 BGB`, `Regulation (EU) 2016/679 Art. 6`, `RFC 9110 Section 9`).
2. **Tier 2 — Informal Aliases & Short Titles:** Unofficial names, abbreviations, dated references (*"Heizungsgesetz"*, *"AI Act"*, *"BGH-Urteil zur Prospekthaftung vom Mai 2022"*).
3. **Tier 3 — Contextual & Implicit References:** Document-local aliases and semantic rule references without numbers (*"abweichend von der eingangs genannten Verordnung"*, *"pursuant to the general liability provisions"*).
4. **Tier 4 — Out-of-Corpus (`EXTERNAL / NIL`):** Queries whose true target document is withheld from the 10,000-document index (penalizes hallucinated false-positive edges).

**Head-to-Head Baselines on Identical Hardware:**
- `Regex + RapidFuzz Title Matcher` (fast, collapses on Tiers 2–3)
- `BM25 + BAAI/bge-m3` Cosine Thresholding (fails on asymmetric references & Tier 4 NIL precision)
- `Local 14B/32B LLM` via `vLLM` (competitive quality on small samples, 50–100x slower at 10,000-document scale)
- **Ablations included in README:** `mmBERT-base` vs. `EuroBERT-210m`, Dense-only vs. Hybrid RRF, Naïve Threshold vs. Listwise `NIL` Head, Seed-only vs. 3090-Distilled Hardened Training.

---

## 7. Phased Execution Roadmap

| Phase | Target Window | Deliverable |
| :--- | :--- | :--- |
| **Phase 1: Core Package & Parsers** | Day 1 (Hours 1–8) | Bootstrap `/home/benedikt/refgraph` (`uv`, `ruff`, `mypy`) + `/mnt/mimo/refgraph-data`; implement `schema`, hierarchical `parser`, hybrid `index`, HTML `viz`, `cli`, and full unit test suite. |
| **Phase 2: Streaming Data & Benchmark Split** | Day 1 (Hours 9–20) | Stream & parse `EUR-Lex` (EN/DE), `gesetze-im-internet`, high-precision `Open Legal Data` anchors, and `IETF RFCs` into Zstd Parquet (< 15 GB); lock contamination-free `refgraph-bench` test holdout first. |
| **Phase 3: 3090 Synthetic Hardening** | Day 1–2 (Overnight) | Run local `vLLM` teacher on RTX 3090 to generate & verify Tier-2/Tier-3 implicit/alias rewrites on the training split. |
| **Phase 4: Model Suite Training + Hard Negatives** | Day 2 | Train `extractor`, train `retriever v1`, mine Top-15 hard negatives across 5950X + 3090, apply 30% NIL target dropout, train `retriever v2` + calibrated `linker`. |
| **Phase 5: Evaluation, Error Analysis & Iteration** | Days 3–5 | Run `refgraph-bench` against Regex, `bge-m3`, and LLM baselines; inspect worst failure modes; run backbone/loss ablations and re-tighten weights. |
| **Phase 6: Polish & Public Launch** | Days 6–7 | Export `safetensors` + Model Cards + Dataset Card to Hugging Face, publish `refgraph` v0.1.0 to PyPI, deploy live Hugging Face Space, finalize technical README. |
