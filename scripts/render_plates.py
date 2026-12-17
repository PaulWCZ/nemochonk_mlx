"""Generates 3 high-DPI editorial plates (3200x1800 Retina) in the exact PaulWCZ_Portfolio
design system (Light Archival Paper, Smith Chart Crimson, Suisse Intl / Suisse Works / IBM Plex Mono)
rendered via headless Google Chrome. Zero AI image generation.
"""

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "assets" / "plates"
FONTS_URI = "file:///Users/paulwitczak/Documents/Projets/PaulWCZ_Portfolio/da/assets/fonts"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

COMMON_CSS = f"""
@font-face {{ font-family: "Suisse Intl"; src: url("{FONTS_URI}/SuisseIntl-Regular.woff2") format("woff2"); font-weight: 400; }}
@font-face {{ font-family: "Suisse Intl"; src: url("{FONTS_URI}/SuisseIntl-Bold.woff2") format("woff2"); font-weight: 700; }}
@font-face {{ font-family: "Suisse Works"; src: url("{FONTS_URI}/SuisseWorks-RegularItalic-WebS.woff2") format("woff2"); font-weight: 400; font-style: italic; }}
@font-face {{ font-family: "IBM Plex Mono"; src: url("{FONTS_URI}/ibm-plex-mono-latin-400.woff2") format("woff2"); font-weight: 400; }}
@font-face {{ font-family: "IBM Plex Mono"; src: url("{FONTS_URI}/ibm-plex-mono-latin-500.woff2") format("woff2"); font-weight: 500; }}

:root {{
  --accent: #9e2b25;
  --accent-surface: #f2dfdd;
  --secondary: #1e3a5f;
  --paper: #fefcf8;
  --vellum: #f8f4ec;
  --archive: #efe7da;
  --desk: #e3dacb;
  --ink: #1c1917;
  --muted: #615a52;
  --hairline: #d6ccbd;
  --border-strong: #8b8175;
  --sans: "Suisse Intl", -apple-system, sans-serif;
  --serif: "Suisse Works", Georgia, serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: 1600px; height: 900px; overflow: hidden;
  background: var(--desk); color: var(--ink);
  font-family: var(--sans); -webkit-font-smoothing: antialiased;
  display: flex; align-items: center; justify-content: center;
}}
.frame {{
  width: 1528px; height: 828px;
  background: var(--paper);
  border: 1.5px solid var(--border-strong);
  position: relative; overflow: hidden;
  display: flex; flex-direction: column;
}}
.frame::after {{
  content: ""; position: absolute; inset: 0; pointer-events: none;
  opacity: 0.052; mix-blend-mode: multiply;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 240 240' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.88' numOctaves='4' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  background-size: 200px 200px;
}}
.topbar {{
  display: flex; justify-content: space-between; align-items: center;
  padding: 15px 36px; border-bottom: 1px solid var(--hairline);
  background: var(--vellum); font-family: var(--mono);
  font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted);
}}
.dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--accent); margin-right: 8px; }}
.footer {{
  margin-top: auto; padding: 13px 36px; border-top: 1px solid var(--hairline);
  background: var(--vellum); display: flex; justify-content: space-between;
  font-family: var(--mono); font-size: 11px; color: var(--muted); letter-spacing: 0.05em;
}}
em {{ font-family: var(--serif); font-style: italic; font-weight: 400; color: var(--accent); }}
"""

PLATE_01 = f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.hero {{ padding: 34px 36px 26px; border-bottom: 1px solid var(--hairline); display: flex; justify-content: space-between; align-items: flex-end; }}
h1 {{ font-size: 52px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.02; }}
.sub {{ margin-top: 10px; font-family: var(--mono); font-size: 14px; color: var(--muted); }}
.tag-box {{ text-align: right; font-family: var(--mono); font-size: 12px; line-height: 1.6; color: var(--muted); }}
.tag-box strong {{ color: var(--accent); font-weight: 500; }}

.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--hairline); }}
.kpi {{ padding: 24px 36px; border-right: 1px solid var(--hairline); }}
.kpi:last-child {{ border-right: none; }}
.kpi-l {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-bottom: 10px; }}
.kpi-v {{ font-size: 48px; font-weight: 700; letter-spacing: -0.035em; line-height: 1; }}
.kpi-v.crimson {{ color: var(--accent); }}
.kpi-v.navy {{ color: var(--secondary); }}
.kpi-u {{ font-family: var(--mono); font-size: 15px; font-weight: 400; color: var(--muted); margin-left: 5px; }}
.track {{ margin-top: 14px; height: 6px; background: var(--archive); }}
.fill {{ height: 100%; background: var(--accent); }}
.fill.navy {{ background: var(--secondary); }}

.body {{ flex: 1; display: grid; grid-template-columns: 1.55fr 1fr; }}
.left {{ padding: 28px 36px; border-right: 1px solid var(--hairline); display: flex; flex-direction: column; gap: 16px; }}
.right {{ padding: 28px 32px; background: var(--vellum); display: flex; flex-direction: column; gap: 18px; }}
.sec {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); display: flex; justify-content: space-between; border-bottom: 1px solid var(--hairline); padding-bottom: 8px; }}
.term {{ flex: 1; background: var(--vellum); border: 1px solid var(--hairline); padding: 20px 24px; font-size: 16px; line-height: 1.65; }}
.prompt-q {{ font-family: var(--mono); font-size: 13px; color: var(--secondary); margin-bottom: 12px; }}
.think {{ color: var(--muted); font-size: 14px; border-left: 2px solid var(--hairline); padding-left: 14px; margin-bottom: 14px; }}
.ans {{ font-weight: 700; font-size: 19px; color: var(--ink); }}
.card {{ background: var(--paper); border: 1px solid var(--hairline); padding: 16px 20px; }}
</style></head><body>
<div class="frame">
  <div class="topbar">
    <div><span class="dot"></span>LOCAL METAL · APPLE M4 PRO · 64 GB UNIFIED MEMORY</div>
    <div>PLATE 01 · LIVE INSTRUMENT SNAPSHOT · 17 DEC 2026</div>
  </div>
  <div class="hero">
    <div>
      <h1>Mistral 5 Nano 95B, <em>locally on a Mac</em></h1>
      <div class="sub">mistralai/NemoChonk-Nano-95B-A7B-Preview · Day-0 MLX Port · 100% offline</div>
    </div>
    <div class="tag-box">
      BUILT FOR <strong>1× H100 / H200</strong><br>
      RUNNING ON <strong>MACBOOK PRO 64 GB</strong>
    </div>
  </div>
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-l">Decode Speed</div>
      <div class="kpi-v crimson">52.0<span class="kpi-u">tok/s</span></div>
      <div class="track"><div class="fill" style="width:78%"></div></div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Peak Metal Memory</div>
      <div class="kpi-v navy">42.6<span class="kpi-u">/ 64 GB</span></div>
      <div class="track"><div class="fill navy" style="width:66.5%"></div></div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Model Scale</div>
      <div class="kpi-v">95.2<span class="kpi-u">B (6.7B active)</span></div>
      <div style="font-family:var(--mono);font-size:12px;color:var(--muted);margin-top:12px;">Q3-Mixed · 43.3 GB on disk</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Load Time</div>
      <div class="kpi-v">8.7<span class="kpi-u">sec</span></div>
      <div style="font-family:var(--mono);font-size:12px;color:var(--muted);margin-top:12px;">11 safetensors shards · strict=True</div>
    </div>
  </div>
  <div class="body">
    <div class="left">
      <div class="sec"><span>LIVE CAPTURED OUTPUT</span><span>EFFORT: LOW · 115 TOKENS · 49.9 TOK/S</span></div>
      <div class="term">
        <div class="prompt-q">&gt; How many primes are there below 100? Answer concisely.</div>
        <div class="think">Primes: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97 = 25. Respond concise.</div>
        <div class="ans">There are 25 prime numbers below 100.</div>
      </div>
    </div>
    <div class="right">
      <div class="card">
        <div class="sec"><span>SUSTAINED DECODE (400 TOKENS)</span><span style="color:var(--accent);font-weight:500;">52.0 TOK/S</span></div>
        <svg viewBox="0 0 440 130" style="width:100%;height:130px;margin-top:10px;display:block;">
          <line x1="0" y1="25" x2="440" y2="25" stroke="#d6ccbd" stroke-dasharray="3,3"/>
          <line x1="0" y1="65" x2="440" y2="65" stroke="#d6ccbd" stroke-dasharray="3,3"/>
          <line x1="0" y1="105" x2="440" y2="105" stroke="#d6ccbd" stroke-dasharray="3,3"/>
          <text x="4" y="20" fill="#615a52" font-family="IBM Plex Mono" font-size="10">60 tok/s</text>
          <text x="4" y="60" fill="#615a52" font-family="IBM Plex Mono" font-size="10">40 tok/s</text>
          <text x="4" y="100" fill="#615a52" font-family="IBM Plex Mono" font-size="10">20 tok/s</text>
          <polyline fill="none" stroke="#9e2b25" stroke-width="2.5"
            points="30,44 65,42 100,40 135,41 170,39 205,40 240,38 275,39 310,38 345,39 380,37 415,38 438,37"/>
        </svg>
      </div>
      <div class="card" style="font-family:var(--mono);font-size:12px;line-height:1.85;color:var(--muted);">
        <div class="sec" style="margin-bottom:8px;"><span>SPEC SHEET</span><span>MLX 0.32.5</span></div>
        <div>Architecture : <strong style="color:var(--ink);">40 blocks (32 GDP + 8 DSA)</strong></div>
        <div>MoE Routing  : <strong style="color:var(--ink);">512 experts · top-10 + 1 shared</strong></div>
        <div>Conversion   : <strong style="color:var(--ink);">2m 47s (streaming &lt; 3 GB RAM)</strong></div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>PAULWCZ · LOCAL AI EXPERIMENT</span>
    <span>MISTRAL 5 NANO PREVIEW · MLX + CUSTOM METAL KERNELS</span>
  </div>
</div>
</body></html>"""

PLATE_02 = f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.head {{ padding: 30px 36px 22px; border-bottom: 1px solid var(--hairline); display: flex; justify-content: space-between; align-items: flex-end; }}
h1 {{ font-size: 44px; font-weight: 700; letter-spacing: -0.03em; }}
.sub {{ margin-top: 8px; font-family: var(--mono); font-size: 13px; color: var(--muted); }}
.grid {{ flex: 1; display: grid; grid-template-columns: 1.15fr 1fr; }}
.col {{ padding: 28px 36px; display: flex; flex-direction: column; gap: 20px; }}
.col:first-child {{ border-right: 1px solid var(--hairline); }}
.col:last-child {{ background: var(--vellum); }}
.sec {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); border-bottom: 1px solid var(--hairline); padding-bottom: 8px; display: flex; justify-content: space-between; }}
.bar-row {{ margin-bottom: 14px; }}
.bar-meta {{ display: flex; justify-content: space-between; font-family: var(--mono); font-size: 12px; margin-bottom: 6px; }}
.bar-bg {{ height: 22px; background: var(--archive); border: 1px solid var(--hairline); position: relative; }}
.bar-in {{ height: 100%; }}
.c-red {{ background: var(--accent); }}
.c-navy {{ background: var(--secondary); }}
.c-ink {{ background: var(--ink); }}
.c-muted {{ background: #9b9184; }}
.pattern {{
  font-family: var(--mono); font-size: 13px; letter-spacing: 0.14em; line-height: 1.9;
  background: var(--paper); border: 1px solid var(--hairline); padding: 16px 18px; word-break: break-all;
}}
.p-m {{ color: var(--secondary); font-weight: 500; }}
.p-s {{ color: var(--accent); font-weight: 700; background: var(--accent-surface); padding: 0 3px; }}
.p-e {{ color: var(--ink); }}
.card {{ background: var(--paper); border: 1px solid var(--hairline); padding: 16px 20px; font-size: 14px; line-height: 1.6; }}
.card strong {{ font-weight: 700; }}
</style></head><body>
<div class="frame">
  <div class="topbar">
    <div><span class="dot"></span>MEMORY ANATOMY &amp; HYBRID ARCHITECTURE</div>
    <div>PLATE 02 · FROM 63.3 GB (H100) TO 42.6 GB (64 GB MAC)</div>
  </div>
  <div class="head">
    <div>
      <h1>Fitting <em>63.3 GB</em> into a 64 GB MacBook Pro</h1>
      <div class="sub">Streaming conversion in 32-expert batches (&lt; 3 GB peak RAM during conversion, 2m 47s total)</div>
    </div>
    <div style="font-family:var(--mono);font-size:13px;color:var(--accent);font-weight:500;">-20.7 GB · ZERO SWAP</div>
  </div>
  <div class="grid">
    <div class="col">
      <div class="sec"><span>MEMORY BUDGET BEFORE / AFTER</span><span>GIGABYTES</span></div>
      <div>
        <div class="bar-row">
          <div class="bar-meta"><span><strong>Native HF Checkpoint</strong> (MXFP4 + BF16 + MTP + Vision)</span><span><strong>63.3 GB</strong></span></div>
          <div class="bar-bg"><div class="bar-in c-muted" style="width:98.9%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-meta"><span>Routed experts (512 × 28 layers): MXFP4 → <strong>Q3 affine</strong></span><span>47.9 → <strong>36.1 GB</strong></span></div>
          <div class="bar-bg"><div class="bar-in c-red" style="width:56.4%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-meta"><span>Attention + Shared + Embeddings: BF16 → <strong>Q4 affine</strong></span><span>11.5 → <strong>6.3 GB</strong></span></div>
          <div class="bar-bg"><div class="bar-in c-navy" style="width:9.8%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-meta"><span>MTP heads + Vision encoder (stripped for text v1)</span><span>2.8 → <strong>0.0 GB</strong></span></div>
          <div class="bar-bg"><div class="bar-in c-ink" style="width:0%"></div></div>
        </div>
        <div class="bar-row" style="margin-top:22px;padding-top:16px;border-top:1px solid var(--hairline);">
          <div class="bar-meta"><span><strong style="color:var(--accent);">Total loaded on Metal GPU (M4 Pro 64 GB)</strong></span><span><strong style="color:var(--accent);">42.6 / 64.0 GB</strong></span></div>
          <div class="bar-bg"><div class="bar-in c-red" style="width:66.5%"></div></div>
        </div>
      </div>
      <div class="card" style="margin-top:auto;">
        <strong>Nice surprise on MXFP4:</strong> Mistral's 47.9 GB of native routed experts are <em>100% bit-compatible</em> with MLX's <code>mx.dequantize(..., mode="mxfp4")</code>. On 96/128 GB Macs, the same converter runs in <code>--mode mxfp4</code> with zero re-quantization.
      </div>
    </div>
    <div class="col">
      <div class="sec"><span>HYBRID PATTERN · 72 SUBLAYERS → 40 BLOCKS</span><span>1M CONTEXT</span></div>
      <div class="pattern">
        <span class="p-m">M</span>-<span class="p-m">M</span>-<span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-s">*</span><span class="p-e">E</span><span class="p-m">M</span><span class="p-e">E</span><span class="p-m">M</span>-<span class="p-m">M</span>-
      </div>
      <div class="card">
        <strong>32 GDP blocks (M)</strong> — Gated DeltaProduct (3 Householder steps per token) running on MLX's native Metal <code>gated_delta_kernel</code>.
      </div>
      <div class="card">
        <strong>8 DSA blocks (*)</strong> — Sparse MQA without RoPE (NoPE) + top-2048 Lightning Indexer.
      </div>
      <div class="card">
        <strong>28 Shortcut Latent MoE blocks (E)</strong> — 3 parallel wide residual streams + latent bottleneck <code>3072 → 768 → 4096 → 768 → 3072</code>.
      </div>
    </div>
  </div>
  <div class="footer">
    <span>60,861 TENSORS MAPPED · 11/11 UNIT TESTS PASSING</span>
    <span>NEMOCHONK_MLX · APPLE SILICON</span>
  </div>
</div>
</body></html>"""

PLATE_03 = f"""<!doctype html><html><head><meta charset="utf-8"><style>{COMMON_CSS}
.head {{ padding: 30px 36px 22px; border-bottom: 1px solid var(--hairline); display: flex; justify-content: space-between; align-items: flex-end; }}
h1 {{ font-size: 44px; font-weight: 700; letter-spacing: -0.03em; }}
.sub {{ margin-top: 8px; font-family: var(--mono); font-size: 13px; color: var(--muted); }}
.grid {{ flex: 1; display: grid; grid-template-columns: 1.25fr 1fr; }}
.col {{ padding: 28px 36px; display: flex; flex-direction: column; gap: 18px; }}
.col:first-child {{ border-right: 1px solid var(--hairline); }}
.col:last-child {{ background: var(--vellum); }}
.sec {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); border-bottom: 1px solid var(--hairline); padding-bottom: 8px; display: flex; justify-content: space-between; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th {{ font-family: var(--mono); font-size: 10px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); text-align: left; padding: 10px 8px; border-bottom: 1.5px solid var(--border-strong); }}
td {{ padding: 14px 8px; border-bottom: 1px solid var(--hairline); vertical-align: middle; }}
.mono {{ font-family: var(--mono); }}
.badge {{ display: inline-block; font-family: var(--mono); font-size: 10px; padding: 3px 8px; text-transform: uppercase; letter-spacing: 0.05em; }}
.b-ok {{ background: var(--accent-surface); color: var(--accent); font-weight: 500; }}
.b-no {{ background: var(--archive); color: var(--muted); }}
.log-card {{ background: var(--paper); border: 1px solid var(--hairline); padding: 14px 18px; font-size: 13.5px; line-height: 1.55; }}
.log-title {{ font-family: var(--mono); font-size: 11px; color: var(--accent); font-weight: 500; text-transform: uppercase; margin-bottom: 4px; }}
</style></head><body>
<div class="frame">
  <div class="topbar">
    <div><span class="dot"></span>ENGINEERING LOG · REAL MEASUREMENTS &amp; BUGS</div>
    <div>PLATE 03 · WHAT WORKED, WHAT WE THREW AWAY</div>
  </div>
  <div class="head">
    <div>
      <h1>Metal optimizations <em>measured</em>, not guessed</h1>
      <div class="sub">Micro-benchmarks at real 95B shapes on M4 Pro + real snags hit along the way</div>
    </div>
    <div style="font-family:var(--mono);font-size:12px;color:var(--secondary);font-weight:500;">~75–80% OF MEMORY BANDWIDTH CEILING</div>
  </div>
  <div class="grid">
    <div class="col">
      <div class="sec"><span>MICRO-BENCHMARKS ON M4 PRO</span><span>TIME PER CALL</span></div>
      <table>
        <thead>
          <tr><th>Operation (95B shapes)</th><th>Baseline</th><th>Optimized</th><th>Speedup</th><th>Verdict</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>clamped_relu2</strong><br><span class="mono" style="font-size:11px;color:var(--muted);">Custom Metal kernel</span></td>
            <td class="mono">0.251 ms</td>
            <td class="mono"><strong>0.155 ms</strong></td>
            <td class="mono" style="color:var(--accent);font-weight:500;">1.62×</td>
            <td><span class="badge b-ok">Kept</span></td>
          </tr>
          <tr>
            <td><strong>gated_group_rms_norm</strong><br><span class="mono" style="font-size:11px;color:var(--muted);">Metal kernel simd_sum</span></td>
            <td class="mono">0.186 ms</td>
            <td class="mono"><strong>0.176 ms</strong></td>
            <td class="mono" style="color:var(--accent);font-weight:500;">1.06×</td>
            <td><span class="badge b-ok">Kept</span></td>
          </tr>
          <tr>
            <td><strong>GDP wqkv_gate (Q4)</strong><br><span class="mono" style="font-size:11px;color:var(--muted);">1 fused GEMM vs 4</span></td>
            <td class="mono">0.462 ms</td>
            <td class="mono"><strong>0.430 ms</strong></td>
            <td class="mono" style="color:var(--accent);font-weight:500;">1.07×</td>
            <td><span class="badge b-ok">Kept</span></td>
          </tr>
          <tr>
            <td><strong>GDP Conv1d+SiLU T=1</strong><br><span class="mono" style="font-size:11px;color:var(--muted);">@mx.compile vs nn.Conv1d</span></td>
            <td class="mono"><strong>0.166 ms</strong></td>
            <td class="mono">0.181 ms</td>
            <td class="mono" style="color:var(--muted);">0.92×</td>
            <td><span class="badge b-no">Dropped</span></td>
          </tr>
        </tbody>
      </table>
      <div class="log-card" style="margin-top:auto;">
        <div class="log-title" style="color:var(--secondary);">NEXT BIG LEVER: +50% TO 2× (80–100 TOK/S)</div>
        We are already memory-bandwidth bound (273 GB/s on M4 Pro). The next jump isn't rewriting in Rust/C++ — it's enabling Mistral's native <strong>MTP speculative decoding (depth=3)</strong>, already trained and shipped in the checkpoint.
      </div>
    </div>
    <div class="col">
      <div class="sec"><span>3 REAL SNAGS CAUGHT ALONG THE WAY</span><span>DAY-0 DEBUGGING</span></div>
      <div class="log-card">
        <div class="log-title">01 · Tekken v15 Tokenizer</div>
        <code>mistral-common 1.9.1</code> crashed with <code>Unknown version: v15</code>. Fixed by upgrading to <code>1.13.1</code>, which also handles <code>reasoning_effort</code>.
      </div>
      <div class="log-card">
        <div class="log-title">02 · Streaming BF16 Safetensors</div>
        <code>safe_open(framework="mlx")</code> rejected <code>bfloat16</code>. Replaced with a 35-line pure Python <code>mmap</code> reader (<code>uint16 → bfloat16</code>).
      </div>
      <div class="log-card">
        <div class="log-title">03 · RMSNormGated Operation Order</div>
        In GDP layers, Mistral computes <code>RMSNorm(x * silu(gate))</code> (<code>norm_before_gate=False</code>), not <code>RMSNorm(x) * silu(gate)</code>.
      </div>
    </div>
  </div>
  <div class="footer">
    <span>FULL ENGINEERING LOG IN JOURNAL.MD</span>
    <span>PAULWCZ · NEMOCHONK_MLX</span>
  </div>
</div>
</body></html>"""


def render_plate(name: str, html: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / f"{name}.html"
    png_path = OUT_DIR / f"{name}.png"
    html_path.write_text(html, encoding="utf-8")

    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1600,900",
        f"--screenshot={png_path}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Rendered {png_path} ({png_path.stat().st_size / 1024:.0f} KB)")


def main():
    render_plate("plate_01_hero", PLATE_01)
    render_plate("plate_02_memory", PLATE_02)
    render_plate("plate_03_benchmarks", PLATE_03)


if __name__ == "__main__":
    main()
