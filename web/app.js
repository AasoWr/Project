const CUSTOM_USER_OFFSET = 100000;
const STORAGE_KEY = "cinesense_account";

const state = {
  meta: null,
  accounts: [],
  currentAccount: null,
  userRatingsMap: new Map(),
  evalLoaded: false,
  selectedGenre: "",
  authMode: "register",
};

const PALETTES = [
  ["#292524", "#0c0a09"],
  ["#1e1b4b", "#09090b"],
  ["#3f1d2b", "#0b0c10"],
  ["#164e63", "#0b0c10"],
  ["#3b0764", "#0b0c10"],
  ["#14532d", "#0b0c10"],
];

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function shortGenres(genresText) {
  return String(genresText || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 2)
    .join(" · ");
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.color = isError ? "#fda4af" : "#86efac";
  el.style.borderColor = isError ? "rgba(225, 29, 72, 0.4)" : "rgba(34, 197, 94, 0.35)";
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
}

function getMatchPct(movie, mode) {
  let raw = null;
  if (mode === "search") {
    raw = movie.final_score ?? movie.semantic_score;
  } else if (mode === "recommend") {
    raw = movie.hybrid_score;
  } else if (mode === "similar") {
    raw = movie.similarity_score;
  }
  if (raw === null || raw === undefined) return "";
  return `${Math.min(99, Math.max(10, Math.round(raw * 100)))}%`;
}

function makeThumbHtml(movie) {
  const pal = PALETTES[Math.abs(movie.id || 0) % PALETTES.length];
  const fallbackHtml = `
    <div class="thumb-fallback" style="background: linear-gradient(145deg, ${pal[0]}, ${pal[1]});">
      <div class="fb-center-title">${escapeHtml(movie.title)}</div>
    </div>`;

  if (!movie.poster_url) {
    return fallbackHtml;
  }
  return `
    <img src="${escapeHtml(movie.poster_url)}" alt="${escapeHtml(movie.title)}" loading="lazy"
         onerror="this.parentElement.dataset.failed='1'; this.outerHTML=decodeURIComponent('${encodeURIComponent(fallbackHtml)}');" />`;
}

function renderSkeletons(container, count = 9) {
  container.innerHTML = Array.from({ length: count })
    .map(() => `<div class="skeleton-thumb" aria-hidden="true"></div>`)
    .join("");
}

function renderMovieGrid(container, items, mode) {
  if (!items || items.length === 0) {
    container.innerHTML = `<div class="empty-state">Không tìm thấy phim phù hợp.</div>`;
    return;
  }
  container.innerHTML = items
    .map((m, idx) => {
      const match = getMatchPct(m, mode);
      const genres = shortGenres(m.genres_text) || "Phim";
      return `
      <article class="movie-card" data-idx="${idx}">
        <div class="thumb-wrap">
          ${makeThumbHtml(m)}
          ${m.is_cold_start ? `<span class="badge-cold">Mới</span>` : ""}
          ${match ? `<span class="badge-match">♡ ${escapeHtml(match)}</span>` : ""}
          <span class="badge-rating">★ ${Number(m.vote_average || 0).toFixed(1)}</span>
        </div>
        <div class="card-info">
          <div class="card-title">${escapeHtml(m.title)}</div>
          <div class="card-sub">
            <span class="card-genre">${escapeHtml(genres)}</span>
            <span class="card-year-pill">${escapeHtml(m.year || "N/A")}</span>
          </div>
        </div>
      </article>`;
    })
    .join("");

  container.querySelectorAll(".movie-card").forEach((card) => {
    card.addEventListener("click", () => openMovieModal(items[Number(card.dataset.idx)]));
  });
}

function buildModalScores(m) {
  const entries = [];
  if (m.hybrid_score !== undefined) entries.push(["Hybrid", m.hybrid_score.toFixed(4)]);
  if (m.cf_score !== undefined) entries.push(["CF (SVD)", m.cf_score.toFixed(4)]);
  if (m.cb_score !== undefined) entries.push(["E5 Content", m.cb_score.toFixed(4)]);
  if (m.semantic_score !== undefined) entries.push(["E5 Sim", m.semantic_score.toFixed(4)]);
  if (m.final_score !== undefined) entries.push(["Cá nhân hóa", m.final_score.toFixed(4)]);
  if (m.similarity_score !== undefined) entries.push(["Tương đồng", m.similarity_score.toFixed(4)]);
  if (!entries.length) return "";
  return `
    <div class="modal-scores">
      ${entries
        .map(
          ([k, v]) => `
        <div class="modal-score-item">
          <div class="ms-label">${escapeHtml(k)}</div>
          <div class="ms-val">${escapeHtml(v)}</div>
        </div>`
        )
        .join("")}
    </div>`;
}

function renderRatingSection(movieId) {
  const selectedUid = Number(document.getElementById("globalUserSelect").value || 0);
  const acc = state.currentAccount;
  const canRate = acc && selectedUid === Number(acc.virtual_user_id);

  if (!canRate) {
    return `
      <div class="rate-box">
        <span class="rate-label">Muốn chấm điểm để hệ thống học sở thích của bạn?</span>
        <button type="button" class="btn-amber" id="modalAuthPrompt">Đăng nhập / Tạo tài khoản</button>
      </div>`;
  }

  const currentRating = state.userRatingsMap.get(Number(movieId)) || 0;
  return `
    <div class="rate-box">
      <span class="rate-label">Đánh giá của <strong>${escapeHtml(acc.display_name)}</strong>${currentRating ? ` (đã chấm ★${currentRating})` : ""}:</span>
      <div class="star-group" id="modalStarGroup">
        ${[1, 2, 3, 4, 5]
          .map(
            (star) =>
              `<button type="button" class="star-btn ${currentRating >= star ? "active" : ""}" data-star="${star}">${star} ★</button>`
          )
          .join("")}
      </div>
    </div>`;
}

async function submitMovieRating(movie, rating) {
  const acc = state.currentAccount;
  if (!acc) return;
  const res = await fetch("/api/rate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      account_id: acc.account_id,
      tmdb_id: movie.id,
      rating,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Không lưu được đánh giá.", true);
    return;
  }

  state.userRatingsMap.set(Number(movie.id), Number(rating));
  acc.rating_count = data.total_ratings;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(acc));

  document.querySelectorAll("#modalStarGroup .star-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.star) <= rating);
  });
  const label = document.querySelector(".rate-box .rate-label");
  if (label) {
    label.innerHTML = `Đánh giá của <strong>${escapeHtml(acc.display_name)}</strong> (đã chấm ★${rating}):`;
  }

  showToast(`Đã lưu ★${rating} cho "${movie.title}" — Đã cập nhật gợi ý!`);
  await runRecommend();
  if (document.getElementById("searchPersonalize").checked) {
    runSemanticSearch();
  }
}

function openMovieModal(m) {
  const modal = document.getElementById("movieModal");
  const body = document.getElementById("modalBody");
  body.innerHTML = `
    <div class="thumb-wrap" style="margin-bottom: 16px; max-height: 260px;">
      ${makeThumbHtml(m)}
      <span class="badge-rating">★ ${Number(m.vote_average || 0).toFixed(1)} (${m.vote_count} votes)</span>
    </div>
    <h2 style="margin:0 0 6px;">${escapeHtml(m.title)} ${m.year ? `(${escapeHtml(m.year)})` : ""}</h2>
    <p class="muted" style="margin:0 0 10px;">${escapeHtml(m.genres_text)} · ${escapeHtml(m.original_language || "N/A")}</p>
    ${buildModalScores(m)}
    ${renderRatingSection(m.id)}
    <p style="line-height:1.65; font-size:14px; margin:0 0 16px;">${escapeHtml(m.overview)}</p>
    <button class="btn-amber" id="modalFindSimilar">Tìm phim tương tự</button>`;
  modal.classList.remove("hidden");

  const authPromptBtn = document.getElementById("modalAuthPrompt");
  if (authPromptBtn) {
    authPromptBtn.addEventListener("click", () => {
      modal.classList.add("hidden");
      openAuthModal("register");
    });
  }

  document.querySelectorAll("#modalStarGroup .star-btn").forEach((btn) => {
    btn.addEventListener("click", () => submitMovieRating(m, Number(btn.dataset.star)));
  });

  document.getElementById("modalFindSimilar").addEventListener("click", () => {
    modal.classList.add("hidden");
    switchTab("similar");
    loadSimilarById(m.id);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "evaluation" && !state.evalLoaded) {
    loadEvaluation();
  }
}

async function syncUserRatingsMap(userId) {
  state.userRatingsMap.clear();
  if (!userId) return;
  const res = await fetch(`/api/user/ratings?user_id=${userId}`);
  const data = await res.json();
  (data.ratings || []).forEach((r) => {
    state.userRatingsMap.set(Number(r.tmdbId), Number(r.rating));
  });
}

function renderUserSelector(selectedValue = null) {
  const sel = document.getElementById("globalUserSelect");
  const prev = selectedValue ?? sel.value;
  sel.innerHTML = "";

  if (state.accounts.length > 0) {
    const accGroup = document.createElement("optgroup");
    accGroup.label = "Tài khoản tự tạo";
    state.accounts.forEach((acc) => {
      const opt = document.createElement("option");
      opt.value = String(acc.virtual_user_id);
      opt.textContent = `${acc.display_name} (@${acc.username})`;
      accGroup.appendChild(opt);
    });
    sel.appendChild(accGroup);
  }

  const mlGroup = document.createElement("optgroup");
  mlGroup.label = "Dữ liệu mẫu (MovieLens)";
  (state.meta?.users || []).forEach((u) => {
    const opt = document.createElement("option");
    opt.value = String(u);
    opt.textContent = `User ${u}`;
    mlGroup.appendChild(opt);
  });
  sel.appendChild(mlGroup);

  if (prev && Array.from(sel.options).some((o) => o.value === String(prev))) {
    sel.value = String(prev);
  }
}

function updateAuthUI() {
  const authBtn = document.getElementById("btnOpenAuth");
  const logoutBtn = document.getElementById("btnLogout");
  if (state.currentAccount) {
    authBtn.textContent = `@${state.currentAccount.username}`;
    logoutBtn.classList.remove("hidden");
  } else {
    authBtn.textContent = "Tạo tài khoản";
    logoutBtn.classList.add("hidden");
  }
}

function openAuthModal(mode = "register") {
  state.authMode = mode;
  document.querySelectorAll(".auth-tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.auth === mode));
  document.getElementById("displayNameWrap").classList.toggle("hidden", mode !== "register");
  document.getElementById("authSubmitBtn").textContent = mode === "register" ? "Tạo tài khoản" : "Đăng nhập";
  document.getElementById("authError").classList.add("hidden");
  document.getElementById("authModal").classList.remove("hidden");
  document.getElementById("authUsername").focus();
}

async function handleAuthSubmit(e) {
  e.preventDefault();
  const username = document.getElementById("authUsername").value.trim();
  const password = document.getElementById("authPassword").value;
  const displayName = document.getElementById("authDisplayName").value.trim();
  const errEl = document.getElementById("authError");
  errEl.classList.add("hidden");

  const endpoint = state.authMode === "register" ? "/api/auth/register" : "/api/auth/login";
  const payload = state.authMode === "register" ? { username, password, display_name: displayName } : { username, password };

  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    errEl.textContent = data.error || "Thao tác thất bại.";
    errEl.classList.remove("hidden");
    return;
  }

  const acc = data.account;
  state.currentAccount = acc;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(acc));

  const idx = state.accounts.findIndex((a) => a.account_id === acc.account_id);
  if (idx >= 0) state.accounts[idx] = acc;
  else state.accounts.unshift(acc);

  renderUserSelector(acc.virtual_user_id);
  updateAuthUI();

  // Với tài khoản mới chưa có trong ma trận CF, đặt alpha mặc định 0.25 để E5 dẫn dắt cá nhân hóa
  const alphaInput = document.getElementById("recAlpha");
  alphaInput.value = "0.25";
  document.getElementById("alphaVal").textContent = "0.25";
  document.getElementById("searchPersonalize").checked = true;

  document.getElementById("authModal").classList.add("hidden");
  document.getElementById("authForm").reset();
  showToast(`Xin chào ${acc.display_name}! Hãy chấm điểm ★ phim bạn thích để cá nhân hóa.`);

  await syncUserRatingsMap(acc.virtual_user_id);
  await Promise.all([runRecommend(), runSemanticSearch()]);
}

async function runSemanticSearch() {
  const q = document.getElementById("searchInput").value.trim();
  if (!q) return;
  const lang = document.getElementById("filterLang").value;
  const topK = document.getElementById("searchTopK").value;
  const personalize = document.getElementById("searchPersonalize").checked;
  const userId = personalize ? document.getElementById("globalUserSelect").value : "";

  const container = document.getElementById("searchResults");
  renderSkeletons(container, Number(topK) || 9);

  const qs = new URLSearchParams({ q, top_k: topK, min_votes: 10 });
  if (state.selectedGenre) qs.set("genre", state.selectedGenre);
  if (lang) qs.set("lang", lang);
  if (userId) qs.set("user_id", userId);

  const res = await fetch(`/api/search?${qs.toString()}`);
  const data = await res.json();
  renderMovieGrid(container, data.items || [], "search");
}

async function runRecommend() {
  const userId = document.getElementById("globalUserSelect").value;
  const alpha = document.getElementById("recAlpha").value;
  const topK = document.getElementById("recTopK").value;

  const container = document.getElementById("recResults");
  renderSkeletons(container, Number(topK) || 9);

  const qs = new URLSearchParams({ user_id: userId, alpha, top_k: topK });
  const res = await fetch(`/api/recommend?${qs.toString()}`);
  const data = await res.json();

  document.getElementById("recOnboarding").classList.toggle("hidden", !data.needs_onboarding);
  document.getElementById("historyMeta").textContent = `Đã thích (${data.total_train_interactions}):`;
  const histContainer = document.getElementById("userHistory");
  histContainer.innerHTML = (data.history || [])
    .map(
      (h) =>
        `<button type="button" class="hist-pill" data-tmdb="${h.tmdbId}">${escapeHtml(h.title)} <strong>★${h.rating}</strong></button>`
    )
    .join("");
  histContainer.querySelectorAll(".hist-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      switchTab("similar");
      loadSimilarById(pill.dataset.tmdb);
    });
  });

  renderMovieGrid(container, data.items || [], "recommend");
}

async function loadSimilarCatalog(q = "") {
  const qs = new URLSearchParams({ limit: 80 });
  if (q) qs.set("q", q);
  const res = await fetch(`/api/movies?${qs.toString()}`);
  const data = await res.json();
  const sel = document.getElementById("simMovieSelect");
  sel.innerHTML = (data.items || [])
    .map((m) => `<option value="${m.id}">${escapeHtml(m.title)} (${escapeHtml(m.year)})</option>`)
    .join("");
}

async function loadSimilarById(tmdbId) {
  if (!tmdbId) return;
  const container = document.getElementById("simResults");
  renderSkeletons(container, 9);

  const res = await fetch(`/api/similar?tmdb_id=${tmdbId}&top_k=9`);
  const data = await res.json();
  const src = data.source;
  if (src) {
    document.getElementById("simSourceCard").innerHTML = `
      <div class="source-banner">
        <div class="thumb-wrap">${makeThumbHtml(src)}</div>
        <div>
          <h3 style="margin:0 0 4px;">${escapeHtml(src.title)} (${escapeHtml(src.year)})</h3>
          <div class="muted">${escapeHtml(src.genres_text)} · ★ ${Number(src.vote_average || 0).toFixed(1)}</div>
        </div>
      </div>`;
  }
  renderMovieGrid(container, data.items || [], "similar");
}

function buildHtmlTable(rows, highlightModelPrefix = "Hybrid(BiasedSVD") {
  if (!rows || rows.length === 0) return "<p class='muted'>Chưa có dữ liệu.</p>";
  const cols = Object.keys(rows[0]);
  return `
    <table>
      <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .map((r) => {
            const isBest = String(r.Model || "").startsWith(highlightModelPrefix);
            return `<tr class="${isBest ? "best-row" : ""}">${cols
              .map((c) => `<td>${typeof r[c] === "number" ? Number(r[c]).toFixed(4).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m)) : escapeHtml(r[c])}</td>`)
              .join("")}</tr>`;
          })
          .join("")}
      </tbody>
    </table>`;
}

async function loadEvaluation() {
  const res = await fetch("/api/evaluation");
  const data = await res.json();
  document.getElementById("evalTableWrap").innerHTML = buildHtmlTable(data.comparison);
  document.getElementById("tuneTableWrap").innerHTML = buildHtmlTable(data.tuning, "__none__");
  document.getElementById("stabilityTableWrap").innerHTML = buildHtmlTable(data.multi_seed, "Hybrid(BiasedSVD");
  document.getElementById("evalCharts").innerHTML = (data.figures || [])
    .map(
      (f) => `
      <div class="chart-card">
        <h3>${escapeHtml(f.title)}</h3>
        <img src="${escapeHtml(f.url)}?v=${Date.now()}" alt="${escapeHtml(f.title)}" />
      </div>`
    )
    .join("");
  state.evalLoaded = true;
}

async function bootstrap() {
  document.getElementById("brandHome").addEventListener("click", (e) => {
    e.preventDefault();
    switchTab("search");
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  const modal = document.getElementById("movieModal");
  document.getElementById("modalClose").addEventListener("click", () => modal.classList.add("hidden"));
  modal.addEventListener("click", (e) => {
    if (e.target.id === "movieModal") modal.classList.add("hidden");
  });

  const authModal = document.getElementById("authModal");
  document.getElementById("btnOpenAuth").addEventListener("click", () => {
    openAuthModal(state.currentAccount ? "login" : "register");
  });
  document.getElementById("authClose").addEventListener("click", () => authModal.classList.add("hidden"));
  authModal.addEventListener("click", (e) => {
    if (e.target.id === "authModal") authModal.classList.add("hidden");
  });
  document.querySelectorAll(".auth-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => openAuthModal(btn.dataset.auth));
  });
  document.getElementById("authForm").addEventListener("submit", handleAuthSubmit);

  document.getElementById("btnLogout").addEventListener("click", async () => {
    state.currentAccount = null;
    localStorage.removeItem(STORAGE_KEY);
    updateAuthUI();
    const defaultUid = state.meta?.users?.[0] || 1;
    document.getElementById("globalUserSelect").value = String(defaultUid);
    document.getElementById("recAlpha").value = "0.7";
    document.getElementById("alphaVal").textContent = "0.70";
    await syncUserRatingsMap(defaultUid);
    runRecommend();
    showToast("Đã đăng xuất về chế độ người dùng mẫu.");
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      modal.classList.add("hidden");
      authModal.classList.add("hidden");
    } else if (e.key === "/" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "SELECT") {
      e.preventDefault();
      switchTab("search");
      document.getElementById("searchInput").focus();
    }
  });

  const metaRes = await fetch("/api/meta");
  const meta = await metaRes.json();
  state.meta = meta;
  state.accounts = meta.accounts || [];

  document.querySelector("#statusPill .status-text").textContent = `${meta.n_movies_indexed.toLocaleString()} phim`;

  // Khôi phục tài khoản đang đăng nhập nếu còn tồn tại trong DB
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved) {
      const matched = state.accounts.find((a) => a.account_id === saved.account_id);
      if (matched) state.currentAccount = matched;
      else localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    localStorage.removeItem(STORAGE_KEY);
  }

  // Populate left Genre sidebar
  const genreSidebar = document.getElementById("genreSidebar");
  meta.genres.slice(0, 18).forEach((g) => {
    genreSidebar.insertAdjacentHTML(
      "beforeend",
      `<button type="button" class="genre-btn" data-genre="${escapeHtml(g)}">${escapeHtml(g)}</button>`
    );
  });
  genreSidebar.querySelectorAll(".genre-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      genreSidebar.querySelectorAll(".genre-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedGenre = btn.dataset.genre;
      switchTab("search");
      runSemanticSearch();
    });
  });

  const langSel = document.getElementById("filterLang");
  meta.languages.forEach((l) => langSel.insertAdjacentHTML("beforeend", `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`));

  const initialUid = state.currentAccount ? state.currentAccount.virtual_user_id : (meta.users?.[0] || 1);
  renderUserSelector(initialUid);
  updateAuthUI();

  if (state.currentAccount) {
    document.getElementById("recAlpha").value = "0.25";
    document.getElementById("alphaVal").textContent = "0.25";
  }

  document.getElementById("globalUserSelect").addEventListener("change", async (e) => {
    const uid = Number(e.target.value);
    const alphaInput = document.getElementById("recAlpha");
    if (uid > CUSTOM_USER_OFFSET) {
      alphaInput.value = "0.25";
      document.getElementById("alphaVal").textContent = "0.25";
    } else {
      alphaInput.value = "0.7";
      document.getElementById("alphaVal").textContent = "0.70";
    }
    await syncUserRatingsMap(uid);
    runRecommend();
    if (document.getElementById("searchPersonalize").checked) {
      runSemanticSearch();
    }
  });

  document.getElementById("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    switchTab("search");
    runSemanticSearch();
  });

  ["filterLang", "searchTopK", "searchPersonalize"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runSemanticSearch);
  });

  document.querySelectorAll("#sampleQueries .chip").forEach((c) => {
    c.addEventListener("click", () => {
      document.getElementById("searchInput").value = c.dataset.q;
      runSemanticSearch();
    });
  });

  const alphaInput = document.getElementById("recAlpha");
  alphaInput.addEventListener("input", () => {
    document.getElementById("alphaVal").textContent = Number(alphaInput.value).toFixed(2);
  });
  alphaInput.addEventListener("change", runRecommend);
  document.getElementById("btnRecommend").addEventListener("click", runRecommend);
  document.getElementById("recTopK").addEventListener("change", runRecommend);

  let simTimer = null;
  document.getElementById("simFilterInput").addEventListener("input", (e) => {
    clearTimeout(simTimer);
    simTimer = setTimeout(() => loadSimilarCatalog(e.target.value.trim()), 250);
  });
  document.getElementById("simMovieSelect").addEventListener("change", (e) => {
    loadSimilarById(e.target.value);
  });
  document.getElementById("btnSimilar").addEventListener("click", () => {
    loadSimilarById(document.getElementById("simMovieSelect").value);
  });

  await syncUserRatingsMap(initialUid);
  await Promise.all([runSemanticSearch(), runRecommend(), loadSimilarCatalog()]);
  const firstSimId = document.getElementById("simMovieSelect").value;
  if (firstSimId) loadSimilarById(firstSimId);
}

bootstrap();
