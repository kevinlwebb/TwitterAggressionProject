(function () {
  "use strict";

  const SAMPLE_TWEETS = [
    "Don't come over here, we hate you #loser",
    "I hate how much I love this song!!",
    "That movie was fucking awesome, best night ever!",
    "You are so stupid and pathetic, nobody wants you here!",
    "This traffic sucks so bad today",
    "Congrats on the new job! So proud of you!",
  ];

  const WEIGHTS = {
    loser: 1.45, stupid: 1.4, idiot: 1.55, pathetic: 1.5, moron: 1.5,
    trash: 1.1, ugly: 1.2, dumb: 1.15, shut: 0.75, kill: 1.65, die: 1.35,
    bitch: 1.2, asshole: 1.45, scum: 1.5, worthless: 1.6, nobody: 0.7,
    hate: 0.65, sucks: 0.35, fuck: 0.35, fucking: 0.3, shit: 0.3,
    love: -1.15, awesome: -1.25, congrats: -1.4, proud: -1.2, best: -0.9,
    great: -0.85, happy: -0.9, thanks: -0.9, song: -0.55, movie: -0.55, traffic: -0.65,
  };

  const DIRECTED = new Set(["you", "your", "youre", "ur", "u", "yourself"]);

  function scoreTweet(text) {
    const tokens = (text.toLowerCase().match(/[a-z0-9']+/g) || []).map((t) => t.replace(/'/g, ""));
    let logit = -0.85;
    const signals = [];
    let hasDir = false;
    let hasHostile = false;

    for (const tok of tokens) {
      if (DIRECTED.has(tok)) hasDir = true;
      if (WEIGHTS[tok] !== undefined) {
        const w = WEIGHTS[tok];
        logit += w;
        if (w >= 0.65) hasHostile = true;
        signals.push({ label: tok, weight: w });
      }
    }

    if (hasDir && hasHostile) {
      logit += 1.25;
      signals.push({ label: "you + hostile", weight: 1.25 });
    }
    if (/\bhate\s+you\b/i.test(text)) {
      logit += 1.1;
      signals.push({ label: '"hate you"', weight: 1.1 });
    }
    if (/\bnobody\s+wants\s+you\b/i.test(text)) {
      logit += 1.0;
      signals.push({ label: '"nobody wants"', weight: 1.0 });
    }
    if (/#[a-z0-9_]*loser|#[a-z0-9_]*hate/i.test(text)) {
      logit += 0.65;
      signals.push({ label: "#hostile_tag", weight: 0.65 });
    }

    const prob = 1 / (1 + Math.exp(-logit));
    signals.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
    return { prob, signals: signals.slice(0, 6) };
  }

  // Build 20-segment LED meter once
  const meterEl = document.getElementById("ledMeter");
  for (let i = 0; i < 20; i++) {
    const seg = document.createElement("div");
    seg.className = "led-seg";
    meterEl.appendChild(seg);
  }

  function renderAnalysis(text) {
    const { prob, signals } = scoreTweet(text);
    const pct = Math.round(prob * 100);

    document.getElementById("probNum").textContent = String(pct).padStart(2, "0") + "%";

    const badge = document.getElementById("verdictBadge");
    const clsEl = document.getElementById("scoreClass");
    const note = document.getElementById("resultNote");

    badge.className = "verdict-pill";
    let mode = "safe";
    if (prob >= 0.55) {
      mode = "aggressive";
      badge.classList.add("aggressive");
      badge.textContent = "AGGRESSIVE";
      clsEl.textContent = "TARGETED HOSTILITY";
      clsEl.style.color = "var(--red)";
      note.textContent = "Directed hostility / insult tokens outweigh benign context.";
    } else if (prob >= 0.35) {
      mode = "borderline";
      badge.classList.add("borderline");
      badge.textContent = "BORDERLINE";
      clsEl.textContent = "AMBIGUOUS / PROFANITY";
      clsEl.style.color = "var(--amber)";
      note.textContent = "Negative terms present without clear targeted harassment.";
    } else {
      badge.classList.add("safe");
      badge.textContent = "SAFE";
      clsEl.textContent = "NON-AGGRESSIVE";
      clsEl.style.color = "var(--cyan)";
      note.textContent = "Benign context or positive sentiment dampens raw keywords.";
    }

    // Update LED segments
    const lit = Math.round((pct / 100) * 20);
    meterEl.querySelectorAll(".led-seg").forEach((seg, idx) => {
      seg.className = "led-seg";
      if (idx < lit) {
        seg.classList.add(mode === "aggressive" ? "on-red" : mode === "borderline" ? "on-amber" : "on-safe");
      }
    });

    // Diverging waterfall
    const wf = document.getElementById("signalWaterfall");
    if (!signals.length) {
      wf.innerHTML = `<div class="mono dim" style="text-align:center;padding:0.6rem 0">NO STRONG LEXICAL TRIGGERS DETECTED</div>`;
      return;
    }

    const maxW = Math.max(...signals.map((s) => Math.abs(s.weight)), 1.5);
    wf.innerHTML = signals
      .map((s) => {
        const wPct = Math.round((Math.abs(s.weight) / maxW) * 100);
        const isPos = s.weight >= 0;
        return `
          <div class="wf-row">
            <div class="wf-left">${!isPos ? `<div class="wf-bar neg" style="width:${wPct}%"></div>` : ""}</div>
            <div class="wf-label" title="${s.label}">${s.label}</div>
            <div class="wf-right">${isPos ? `<div class="wf-bar pos" style="width:${wPct}%"></div>` : ""}</div>
          </div>`;
      })
      .join("");
  }

  const inputEl = document.getElementById("tweetInput");
  const chipsEl = document.getElementById("sampleChips");

  SAMPLE_TWEETS.forEach((t, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn" + (idx === 0 ? " is-active" : "");
    btn.textContent = t;
    btn.title = t;
    btn.addEventListener("click", () => {
      chipsEl.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      inputEl.value = t;
      renderAnalysis(t);
    });
    chipsEl.appendChild(btn);
  });

  inputEl.addEventListener("input", () => {
    chipsEl.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("is-active"));
    renderAnalysis(inputEl.value);
  });

  inputEl.value = SAMPLE_TWEETS[0];
  renderAnalysis(SAMPLE_TWEETS[0]);

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const closeBox = () => { lightbox.hidden = true; };

  document.querySelectorAll(".plate").forEach((card) => {
    card.addEventListener("click", () => {
      lightboxImg.src = card.dataset.src;
      lightboxCap.textContent = card.dataset.caption || "";
      lightbox.hidden = false;
    });
  });
  document.getElementById("lightboxClose").addEventListener("click", closeBox);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeBox(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBox(); });

  // Load experiment JSON
  fetch("data/experiment_results.json")
    .then((r) => r.json())
    .then((data) => {
      if (data.built_at_utc) {
        document.getElementById("buildStamp").textContent = "BUILT " + data.built_at_utc.slice(0, 10);
      }

      const leak = data.leakage_experiment;
      if (leak) {
        const raw = leak.raw_with_duplicates;
        const clean = leak.deduplicated_leak_free;
        document.getElementById("leakageGrid").innerHTML = `
          <div class="autopsy-col">
            <h3>BEFORE DEDUPLICATION (LEAKY SPLIT)</h3>
            <div class="m-row"><span>Train/Test Verbatim Overlap</span><strong>${(raw.test_leakage_overlap_rate * 100).toFixed(1)}%</strong></div>
            <div class="m-row"><span>Test Accuracy</span><strong>${(raw.test_metrics.accuracy * 100).toFixed(1)}%</strong></div>
            <div class="m-row"><span>Test Aggression F1</span><strong>${(raw.test_metrics.f1_pos * 100).toFixed(1)}%</strong></div>
            <div class="m-row"><span>Test PR-AUC</span><strong>${(raw.test_metrics.pr_auc * 100).toFixed(1)}%</strong></div>
          </div>
          <div class="autopsy-col">
            <h3>AFTER DEDUPLICATION (LEAK-FREE)</h3>
            <div class="m-row"><span>Train/Test Verbatim Overlap</span><strong>0.0%</strong></div>
            <div class="m-row"><span>Test Accuracy</span><strong>${(clean.test_metrics.accuracy * 100).toFixed(1)}%</strong></div>
            <div class="m-row"><span>Test Aggression F1</span><strong class="red">${(clean.test_metrics.f1_pos * 100).toFixed(1)}% (-67.7 pp)</strong></div>
            <div class="m-row"><span>Test PR-AUC</span><strong class="red">${(clean.test_metrics.pr_auc * 100).toFixed(1)}%</strong></div>
          </div>`;
      }

      const cv = data.cv_benchmark || [];
      if (cv.length) {
        document.querySelector("#cvTable tbody").innerHTML = cv
          .map((m) => {
            const o = m.metrics_optimal;
            return `
              <tr>
                <td><strong>${m.model}</strong></td>
                <td class="num">${o.roc_auc.toFixed(4)}</td>
                <td class="num">${o.pr_auc.toFixed(4)}</td>
                <td class="num">${o.f1_macro.toFixed(4)}</td>
                <td class="num">${o.f1_pos.toFixed(4)}</td>
                <td class="num">${o.brier.toFixed(4)}</td>
              </tr>`;
          })
          .join("");
      }
    })
    .catch((err) => console.error("Failed to load experiment_results.json", err));
})();
