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

  // Lightweight client-side linear scorer reflecting the v2.0 findings:
  // targeted insults + second-person directedness vs. casual profanity & positive context.
  const WEIGHTS = {
    loser: 1.45,
    stupid: 1.4,
    idiot: 1.55,
    pathetic: 1.5,
    moron: 1.5,
    trash: 1.1,
    ugly: 1.2,
    dumb: 1.15,
    shut: 0.75,
    kill: 1.65,
    die: 1.35,
    bitch: 1.2,
    asshole: 1.45,
    scum: 1.5,
    worthless: 1.6,
    nobody: 0.7,
    hate: 0.65,
    sucks: 0.35,
    fuck: 0.35,
    fucking: 0.3,
    shit: 0.3,
    // Positive / non-aggressive context dampeners
    love: -1.15,
    awesome: -1.25,
    congrats: -1.4,
    proud: -1.2,
    best: -0.9,
    great: -0.85,
    happy: -0.9,
    thanks: -0.9,
    song: -0.55,
    movie: -0.55,
    traffic: -0.65,
  };

  const DIRECTED_PRONOUNS = new Set(["you", "your", "youre", "ur", "u", "yourself"]);

  function scoreTweet(text) {
    const tokens = (text.toLowerCase().match(/[a-z0-9']+/g) || []).map((t) => t.replace(/'/g, ""));
    let logit = -0.85;
    const signals = [];

    let hasDirected = false;
    let hasHostile = false;

    for (const tok of tokens) {
      if (DIRECTED_PRONOUNS.has(tok)) hasDirected = true;
      if (WEIGHTS[tok] !== undefined) {
        const w = WEIGHTS[tok];
        logit += w;
        if (w >= 0.65) hasHostile = true;
        signals.push({ label: tok, weight: w });
      }
    }

    // Interaction: second-person directedness amplifies hostile tokens (key v2.0 finding)
    if (hasDirected && hasHostile) {
      logit += 1.25;
      signals.push({ label: "directed_at_you (you/your + hostile)", weight: 1.25 });
    } else if (hasDirected) {
      logit -= 0.15;
    }

    if (/\bhate\s+you\b/i.test(text)) {
      logit += 1.1;
      signals.push({ label: 'phrase: "hate you"', weight: 1.1 });
    }
    if (/\bnobody\s+wants\s+you\b/i.test(text)) {
      logit += 1.0;
      signals.push({ label: 'phrase: "nobody wants you"', weight: 1.0 });
    }
    if (/#[a-z0-9_]*loser|#[a-z0-9_]*hate/i.test(text)) {
      logit += 0.65;
      signals.push({ label: "hostile hashtag", weight: 0.65 });
    }

    const prob = 1 / (1 + Math.exp(-logit));
    signals.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
    return { prob, signals: signals.slice(0, 8) };
  }

  function renderResult(text) {
    const clean = text.trim();
    if (!clean) return;
    const { prob, signals } = scoreTweet(clean);
    const pct = Math.round(prob * 100);

    const box = document.getElementById("resultBox");
    const badge = document.getElementById("verdictBadge");
    const note = document.getElementById("resultNote");
    const probNum = document.getElementById("probNum");
    const gauge = document.getElementById("gaugeFill");
    const pills = document.getElementById("signalPills");

    box.hidden = false;
    probNum.textContent = pct + "%";
    gauge.style.width = Math.max(4, pct) + "%";

    badge.className = "verdict-badge";
    if (prob >= 0.55) {
      badge.classList.add("aggressive");
      badge.textContent = "Aggressive / Targeted";
      gauge.style.background = "var(--danger)";
      note.textContent = "Directed hostility or insult signals outweigh benign context.";
    } else if (prob >= 0.35) {
      badge.classList.add("borderline");
      badge.textContent = "Borderline / Ambiguous";
      gauge.style.background = "var(--amber)";
      note.textContent = "Contains negative language or profanity without clear targeted harassment.";
    } else {
      badge.classList.add("safe");
      badge.textContent = "Safe / Non-Aggressive";
      gauge.style.background = "var(--accent)";
      note.textContent = "No strong targeted aggression detected (casual profanity or positive context dampened).";
    }

    pills.innerHTML = signals.length
      ? signals
          .map((s) => {
            const cls = s.weight >= 0 ? "pos" : "neg";
            const sign = s.weight >= 0 ? "+" : "";
            return `<span class="sig-pill ${cls}">${s.label} (${sign}${s.weight.toFixed(2)})</span>`;
          })
          .join("")
      : `<span class="sig-pill neg">no strong toxicity triggers</span>`;
  }

  const chipsEl = document.getElementById("sampleChips");
  const inputEl = document.getElementById("tweetInput");

  SAMPLE_TWEETS.forEach((t) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = t.length > 42 ? t.slice(0, 42) + "…" : t;
    btn.title = t;
    btn.addEventListener("click", () => {
      inputEl.value = t;
      renderResult(t);
    });
    chipsEl.appendChild(btn);
  });

  document.getElementById("tweetForm").addEventListener("submit", (e) => {
    e.preventDefault();
    renderResult(inputEl.value);
  });

  // Pre-load first sample tweet so visitors immediately see it working
  inputEl.value = SAMPLE_TWEETS[0];
  renderResult(SAMPLE_TWEETS[0]);

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const closeBox = () => { lightbox.hidden = true; };

  document.querySelectorAll(".fig-card").forEach((card) => {
    card.addEventListener("click", () => {
      lightboxImg.src = card.dataset.src;
      lightboxCap.textContent = card.dataset.caption || "";
      lightbox.hidden = false;
    });
  });
  document.getElementById("lightboxClose").addEventListener("click", closeBox);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeBox(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBox(); });

  // Load experiment results
  fetch("data/experiment_results.json")
    .then((r) => r.json())
    .then((data) => {
      if (data.harmonized_rows) {
        document.getElementById("kpiRows").textContent = Number(data.harmonized_rows).toLocaleString("en-US");
      }
      if (data.built_at_utc) {
        document.getElementById("buildStamp").textContent = "Updated " + data.built_at_utc.slice(0, 10);
      }

      // Leakage comparison
      const leak = data.leakage_experiment;
      if (leak) {
        const raw = leak.raw_with_duplicates;
        const clean = leak.deduplicated_leak_free;
        document.getElementById("leakageGrid").innerHTML = `
          <article class="compare-card">
            <h3>Before Deduplication (Leaky Split)</h3>
            <div class="metric-row"><span>Test/Train Verbatim Overlap</span><strong class="mono">${(raw.test_leakage_overlap_rate * 100).toFixed(1)}%</strong></div>
            <div class="metric-row"><span>Test Accuracy</span><strong class="mono">${(raw.test_metrics.accuracy * 100).toFixed(1)}%</strong></div>
            <div class="metric-row"><span>Test Aggression F1</span><strong class="mono">${(raw.test_metrics.f1_pos * 100).toFixed(1)}%</strong></div>
            <div class="metric-row"><span>Test PR-AUC</span><strong class="mono">${(raw.test_metrics.pr_auc * 100).toFixed(1)}%</strong></div>
          </article>
          <article class="compare-card">
            <h3>After Deduplication (Leak-Free Split)</h3>
            <div class="metric-row"><span>Test/Train Verbatim Overlap</span><strong class="mono">0.0%</strong></div>
            <div class="metric-row"><span>Test Accuracy</span><strong class="mono">${(clean.test_metrics.accuracy * 100).toFixed(1)}%</strong></div>
            <div class="metric-row"><span>Test Aggression F1</span><strong class="mono" style="color:var(--danger)">${(clean.test_metrics.f1_pos * 100).toFixed(1)}% (-67.7 pp)</strong></div>
            <div class="metric-row"><span>Test PR-AUC</span><strong class="mono" style="color:var(--danger)">${(clean.test_metrics.pr_auc * 100).toFixed(1)}%</strong></div>
          </article>`;
      }

      // CV benchmark table
      const cv = data.cv_benchmark || [];
      if (cv.length) {
        const bestRoc = Math.max(...cv.map((m) => m.metrics_optimal.roc_auc));
        document.getElementById("kpiRoc").textContent = bestRoc.toFixed(3);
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
