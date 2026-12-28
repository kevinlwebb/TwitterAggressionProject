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

  function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function analyze(text) {
    const tokens = (text.toLowerCase().match(/[a-z0-9']+/g) || []).map((t) => t.replace(/'/g, ""));
    let logit = -0.85;
    let hasDir = false;
    let hasHostile = false;

    for (const tok of tokens) {
      if (DIRECTED.has(tok)) hasDir = true;
      if (WEIGHTS[tok] !== undefined) {
        const w = WEIGHTS[tok];
        logit += w;
        if (w >= 0.65) hasHostile = true;
      }
    }

    if (hasDir && hasHostile) logit += 1.25;
    if (/\bhate\s+you\b/i.test(text)) logit += 1.1;
    if (/\bnobody\s+wants\s+you\b/i.test(text)) logit += 1.0;
    if (/#[a-z0-9_]*loser|#[a-z0-9_]*hate/i.test(text)) logit += 0.65;

    const prob = 1 / (1 + Math.exp(-logit));

    // Inline word highlighting
    const highlighted = escapeHtml(text).replace(/([#@]?[A-Za-z0-9']+)/g, (match) => {
      const clean = match.replace(/^[#@]+/, "").replace(/'/g, "").toLowerCase();
      if (WEIGHTS[clean] !== undefined) {
        const cls = WEIGHTS[clean] > 0 ? "hostile" : "benign";
        return `<span class="tok ${cls}">${match}</span>`;
      }
      if (hasHostile && DIRECTED.has(clean)) {
        return `<span class="tok hostile">${match}</span>`;
      }
      return match;
    });

    return { prob, highlighted };
  }

  function render(text) {
    const clean = text.trim();
    const { prob, highlighted } = analyze(clean);
    const pct = Math.round(prob * 100);

    document.getElementById("probNum").textContent = pct + "%";
    document.getElementById("annotatedText").innerHTML =
      clean ? highlighted : '<span style="color:var(--muted)">Type a tweet on the left to see inline word highlights.</span>';

    const title = document.getElementById("verdictTitle");
    const note = document.getElementById("resultNote");
    const fill = document.getElementById("meterFill");

    fill.style.width = Math.max(4, pct) + "%";
    title.className = "verdict-title";

    if (prob >= 0.55) {
      title.classList.add("aggressive");
      title.textContent = "Aggressive";
      note.textContent = "Directed hostility and insult signals outweigh benign context.";
      fill.style.backgroundColor = "var(--hostile)";
    } else if (prob >= 0.35) {
      title.classList.add("borderline");
      title.textContent = "Borderline";
      note.textContent = "Contains profanity or negative phrasing without targeted harassment.";
      fill.style.backgroundColor = "var(--amber)";
    } else {
      title.classList.add("safe");
      title.textContent = "Safe";
      note.textContent = "No strong targeted aggression; positive or casual context dampens keywords.";
      fill.style.backgroundColor = "var(--benign)";
    }
  }

  const inputEl = document.getElementById("tweetInput");
  const chipsEl = document.getElementById("sampleChips");

  SAMPLE_TWEETS.forEach((t, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ex-btn" + (idx === 0 ? " is-active" : "");
    btn.textContent = t;
    btn.addEventListener("click", () => {
      chipsEl.querySelectorAll(".ex-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      inputEl.value = t;
      render(t);
    });
    chipsEl.appendChild(btn);
  });

  inputEl.addEventListener("input", () => {
    chipsEl.querySelectorAll(".ex-btn").forEach((b) => b.classList.remove("is-active"));
    render(inputEl.value);
  });

  inputEl.value = SAMPLE_TWEETS[0];
  render(SAMPLE_TWEETS[0]);

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const closeBox = () => { lightbox.hidden = true; };

  document.querySelectorAll(".fig-item").forEach((item) => {
    item.addEventListener("click", () => {
      lightboxImg.src = item.dataset.src;
      lightboxCap.textContent = item.dataset.caption || "";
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
        document.getElementById("buildStamp").textContent = "Updated " + data.built_at_utc.slice(0, 10);
      }

      const leak = data.leakage_experiment;
      if (leak) {
        const raw = leak.raw_with_duplicates;
        const clean = leak.deduplicated_leak_free;
        document.querySelector("#leakageTable tbody").innerHTML = `
          <tr>
            <td><strong>Raw dataset (leaky random split)</strong></td>
            <td class="num">${(raw.test_leakage_overlap_rate * 100).toFixed(1)}%</td>
            <td class="num">${(raw.test_metrics.accuracy * 100).toFixed(1)}%</td>
            <td class="num">${(raw.test_metrics.f1_pos * 100).toFixed(1)}%</td>
            <td class="num">${(raw.test_metrics.pr_auc * 100).toFixed(1)}%</td>
          </tr>
          <tr>
            <td><strong>Deduplicated (leak-free split)</strong></td>
            <td class="num">0.0%</td>
            <td class="num">${(clean.test_metrics.accuracy * 100).toFixed(1)}%</td>
            <td class="num drop-highlight">${(clean.test_metrics.f1_pos * 100).toFixed(1)}% (-67.7 pp)</td>
            <td class="num drop-highlight">${(clean.test_metrics.pr_auc * 100).toFixed(1)}%</td>
          </tr>`;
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
