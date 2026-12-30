# How the phone scans a card (steps 1 to 6)

Source of `scan-steps.png`: a drawn illustration (HTML and inline SVG, rendered with headless Chrome at 1000 px wide, scale 2). It contains no photo, no screenshot, no real handwriting and no patient data. The steps and their constants are described in `docs/app-contract.md`.

```html
<!doctype html><meta charset="utf-8"><style>
:root { --bg:#f2f4f8; --surface:#ffffff; --ink:#14213d; --muted:#586581; --line:#d3dae6; --accent:#a3195b; --scan:#0c8f7e; --off:#8892a8; --ink-stroke:#1d2b4f; }
* { box-sizing: border-box; } html, body { margin: 0; }
body { background: var(--bg); color: var(--ink); font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; width: 1000px; padding: 28px; }
h1 { font-size: 22px; margin: 0 0 4px; } .sub { color: var(--muted); font-size: 13px; margin: 0 0 20px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; display: flex; flex-direction: column; gap: 8px; }
.head { display: flex; align-items: baseline; gap: 10px; }
.n { width: 24px; height: 24px; border-radius: 50%; background: var(--ink); color: #fff; font-size: 13px; font-weight: 700; display: inline-grid; place-items: center; flex: none; }
.t { font-size: 16px; font-weight: 700; } .d { font-size: 12px; color: var(--muted); margin: 0; }
svg { width: 100%; height: auto; display: block; color: var(--ink-stroke); }
svg text { font-family: inherit; font-size: 11px; fill: var(--muted); } svg .lbl-strong { fill: var(--ink); font-weight: 600; }
.chips { display: flex; flex-wrap: wrap; gap: 7px; padding-top: 10px; }
.chip { font-size: 13px; padding: 4px 11px; border-radius: 999px; border: 1px solid var(--line); }
.chip.read { border-color: var(--scan); color: var(--scan); font-weight: 600; } .chip.manual { color: var(--off); border-style: dashed; }
.map { display: grid; grid-template-columns: auto auto 1fr; gap: 10px 14px; align-items: center; font-size: 15px; padding-top: 14px; }
.mark { font-family: Menlo, monospace; border: 1px solid var(--line); border-radius: 6px; padding: 2px 14px; text-align: center; }
.cap { font-size: 12px; color: var(--muted); margin: 6px 0 0; }
</style><h1>How the phone scans a card</h1><p class="sub">Offline card reader, steps 1 to 6. Drawn illustration: no photo, no real handwriting.</p><div class="grid"><div class="panel"><div class="head"><span class="n">1</span><span class="t">Find the card</span></div><p class="d">SIFT points paired with the template, RANSAC; at least 40 inliers</p><svg viewBox="0 0 340 180" role="img" aria-label="Points on a tilted photo of a card are paired with the same points on the blank template from the pack">
            <g transform="rotate(-8 85 92)">
              <rect x="20" y="45" width="130" height="95" rx="3" fill="var(--surface)" stroke="currentColor" stroke-width="1.4"/>
              <rect x="20" y="45" width="130" height="11" fill="var(--accent)" opacity="0.75"/>
              <path d="M60 56V140M82 56V140M104 56V140M126 56V140M20 70H150M20 84H150M20 98H150M20 112H150M20 126H150" stroke="currentColor" stroke-width="0.6" opacity="0.45" fill="none"/>
            </g>
            <rect x="200" y="45" width="130" height="95" rx="3" fill="var(--surface)" stroke="currentColor" stroke-width="1.4" stroke-dasharray="4 3"/>
            <rect x="200" y="45" width="130" height="11" fill="var(--accent)" opacity="0.35"/>
            <path d="M240 56V140M262 56V140M284 56V140M306 56V140M200 70H330M200 84H330M200 98H330M200 112H330M200 126H330" stroke="currentColor" stroke-width="0.6" opacity="0.3" fill="none"/>
            <g stroke="var(--scan)" stroke-width="1.1" opacity="0.85" fill="none">
              <line x1="36" y1="66.6" x2="220" y2="60"/><line x1="115.9" y1="60.4" x2="300" y2="65"/><line x1="71.3" y1="102" x2="250" y2="100"/><line x1="139.1" y1="117.7" x2="315" y2="125"/><line x1="40.8" y1="136.6" x2="215" y2="130"/>
            </g>
            <g fill="var(--scan)">
              <circle cx="36" cy="66.6" r="3"/><circle cx="115.9" cy="60.4" r="3"/><circle cx="71.3" cy="102" r="3"/><circle cx="139.1" cy="117.7" r="3"/><circle cx="40.8" cy="136.6" r="3"/>
              <circle cx="220" cy="60" r="3"/><circle cx="300" cy="65" r="3"/><circle cx="250" cy="100" r="3"/><circle cx="315" cy="125" r="3"/><circle cx="215" cy="130" r="3"/>
            </g>
            <text x="85" y="172" text-anchor="middle">photo</text>
            <text x="265" y="172" text-anchor="middle">blank card in the pack</text>
          </svg></div><div class="panel"><div class="head"><span class="n">2</span><span class="t">Straighten, cut one visit</span></div><p class="d">Warp onto the template; cut the visit's column from grid.json</p><svg viewBox="0 0 340 180" role="img" aria-label="One visit column of the straightened card is cut into separate cells">
            <rect x="15" y="20" width="170" height="140" rx="3" fill="var(--surface)" stroke="currentColor" stroke-width="1.4"/>
            <rect x="15" y="20" width="170" height="12" fill="var(--accent)" opacity="0.75"/>
            <path d="M72 32V160M101 32V160M130 32V160M159 32V160M15 46H185M15 60H185M15 74H185M15 88H185M15 102H185M15 116H185M15 130H185M15 144H185" stroke="currentColor" stroke-width="0.6" opacity="0.4" fill="none"/>
            <path d="M22 54h34M22 68h28M22 82h38M22 96h30M22 110h36M22 124h26M22 138h34M22 152h30" stroke="currentColor" stroke-width="2" opacity="0.3" fill="none"/>
            <rect x="130" y="32" width="29" height="128" fill="var(--scan)" opacity="0.18"/>
            <rect x="130" y="32" width="29" height="128" fill="none" stroke="var(--scan)" stroke-width="2"/>
            <path d="M196 90H222" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M222 90l-7-4v8z" fill="currentColor"/>
            <g fill="var(--surface)" stroke="currentColor" stroke-width="1.1">
              <rect x="236" y="26" width="86" height="17" rx="2"/><rect x="236" y="49" width="86" height="17" rx="2"/><rect x="236" y="72" width="86" height="17" rx="2"/><rect x="236" y="95" width="86" height="17" rx="2"/><rect x="236" y="118" width="86" height="17" rx="2"/>
            </g>
            <text x="279" y="150" text-anchor="middle">… 22 cells</text>
            <text x="144" y="174" text-anchor="middle" class="lbl-strong">visit 3</text>
          </svg></div><div class="panel"><div class="head"><span class="n">3</span><span class="t">Skip manual fields</span></div><p class="d">A field of kind text is never read</p><div class="chips"><span class="chip read">USG</span><span class="chip read">TT vaccine</span><span class="chip read">Urine bilirubin</span><span class="chip read">Iron tablet</span><span class="chip read">Calcium tablet</span><span class="chip manual">Visit date</span><span class="chip manual">Weight</span><span class="chip manual">Temperature</span><span class="chip manual">Pulse</span><span class="chip manual">Blood pressure</span><span class="chip manual">Glucose</span><span class="chip manual">Haemoglobin</span><span class="chip manual">Edema</span><span class="chip manual">Urine albumin</span></div><p class="cap">Solid: read by pack v24. Dashed: left empty for manual entry.</p></div><div class="panel"><div class="head"><span class="n">4</span><span class="t">Erase printed lines, check ink</span></div><p class="d">Fixed span 0.6; a cell under the ink gate is not read</p><svg viewBox="0 0 372 180" role="img" aria-label="A cell with printed lines and handwriting becomes handwriting only; a cell with no handwriting is left empty">
            <rect x="14" y="22" width="110" height="46" fill="var(--surface)" stroke="none"/>
            <path d="M14 26H124M14 64H124M18 22V68M120 22V68" stroke="currentColor" stroke-width="1.6" opacity="0.55" fill="none"/>
            <path d="M44 54c3-16 15-17 15-4s-13 9-3 13M70 36c-8 5-7 17 2 18s9-12 0-13" stroke="currentColor" stroke-width="2.4" fill="none" stroke-linecap="round"/>
            <path d="M136 45H170" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M170 45l-7-4v8z" fill="currentColor"/>
            <rect x="184" y="22" width="110" height="46" fill="var(--surface)" stroke="var(--line)" stroke-width="1"/>
            <path d="M214 54c3-16 15-17 15-4s-13 9-3 13M240 36c-8 5-7 17 2 18s9-12 0-13" stroke="currentColor" stroke-width="2.4" fill="none" stroke-linecap="round"/>
            <text x="304" y="42" class="lbl-strong" fill="var(--scan)">ink:</text><text x="304" y="56" class="lbl-strong">read</text>

            <rect x="14" y="108" width="110" height="46" fill="var(--surface)" stroke="none"/>
            <path d="M14 112H124M14 150H124M18 108V154M120 108V154" stroke="currentColor" stroke-width="1.6" opacity="0.55" fill="none"/>
            <path d="M136 131H170" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M170 131l-7-4v8z" fill="currentColor"/>
            <rect x="184" y="108" width="110" height="46" fill="var(--surface)" stroke="var(--line)" stroke-width="1" stroke-dasharray="4 3"/>
            <text x="304" y="128">no ink:</text><text x="304" y="142">left empty</text>
            <text x="69" y="92" text-anchor="middle">as cut</text><text x="239" y="92" text-anchor="middle">lines erased</text>
          </svg></div><div class="panel"><div class="head"><span class="n">5</span><span class="t">Read the cell</span></div><p class="d">48 x 192 grey cell into reader.onnx (CRNN + CTC)</p><svg viewBox="0 0 340 150" role="img" aria-label="A cell goes into the reader, which outputs a character and a confidence">
            <rect x="10" y="52" width="96" height="32" fill="var(--surface)" stroke="var(--line)" stroke-width="1"/>
            <path d="M44 60l22 16M66 60L44 76" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" fill="none"/>
            <text x="58" y="102" text-anchor="middle">48 × 192 cell</text>
            <path d="M114 68H138" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M138 68l-7-4v8z" fill="currentColor"/>
            <rect x="146" y="40" width="84" height="56" rx="8" fill="var(--ink)" stroke="none"/>
            <text x="188" y="64" text-anchor="middle" style="fill: var(--bg); font-weight: 600">reader</text>
            <text x="188" y="80" text-anchor="middle" style="fill: var(--bg); opacity: 0.75; font-size: 10px">in the pack</text>
            <path d="M238 68H262" stroke="currentColor" stroke-width="1.4" fill="none"/><path d="M262 68l-7-4v8z" fill="currentColor"/>
            <rect x="270" y="46" width="58" height="26" rx="5" fill="var(--surface)" stroke="var(--scan)" stroke-width="1.6"/>
            <text x="299" y="64" text-anchor="middle" class="lbl-strong" style="font-size: 14px">x</text>
            <text x="299" y="90" text-anchor="middle">sure: 1.00</text>
          </svg></div><div class="panel"><div class="head"><span class="n">6</span><span class="t">Turn characters into a value</span></div><p class="d">Ticks map to yes or no; numbers go through the grammar</p><div class="map"><span class="mark">y</span><span>&rarr;</span><span>yes / done / present</span><span class="mark">x</span><span>&rarr;</span><span>no / not done / absent</span><span class="mark">-</span><span>&rarr;</span><span>no / not done / absent</span></div><p class="cap">A ranged number is forced to a value inside its range.</p></div></div>
```
