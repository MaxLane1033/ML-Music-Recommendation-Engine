const state = {
  vibes: [],
  currentVibe: null, // full detail object from GET /api/vibes/:id
  featureMeta: null, // [{key, label, description, default_weight}, ...], fetched once and cached
};

const el = {
  vibeList: document.getElementById("vibe-list"),
  newVibeBtn: document.getElementById("new-vibe-btn"),
  emptyState: document.getElementById("empty-state"),
  newVibeForm: document.getElementById("new-vibe-form"),
  newVibeName: document.getElementById("new-vibe-name"),
  createVibeBtn: document.getElementById("create-vibe-btn"),
  vibeView: document.getElementById("vibe-view"),
  vibeTitle: document.getElementById("vibe-title"),
  songSearch: document.getElementById("song-search"),
  artistFilterToggle: document.getElementById("artist-filter-toggle"),
  artistFilterInput: document.getElementById("artist-filter-input"),
  searchResults: document.getElementById("search-results"),
  artistBrowseToggle: document.getElementById("artist-browse-toggle"),
  artistBrowsePanel: document.getElementById("artist-browse-panel"),
  artistBrowseSearch: document.getElementById("artist-browse-search"),
  artistBrowseResults: document.getElementById("artist-browse-results"),
  artistTrackList: document.getElementById("artist-track-list"),
  weightsToggle: document.getElementById("weights-toggle"),
  weightsPanel: document.getElementById("weights-panel"),
  weightsList: document.getElementById("weights-list"),
  popularitySlider: document.getElementById("popularity-slider"),
  popularityValue: document.getElementById("popularity-value"),
  seedChips: document.getElementById("seed-chips"),
  generateBtn: document.getElementById("generate-btn"),
  generateError: document.getElementById("generate-error"),
  rounds: document.getElementById("rounds"),
  sourceButtons: document.querySelectorAll(".source-option"),
  sourceHint: document.getElementById("source-hint"),
  playlistPickToggle: document.getElementById("playlist-pick-toggle"),
  playlistPickPanel: document.getElementById("playlist-pick-panel"),
  playlistLabelFilter: document.getElementById("playlist-label-filter"),
  playlistPickList: document.getElementById("playlist-pick-list"),
};

const MIN_SEEDS = 3;

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed: ${response.status}`);
  }
  if (response.status === 204) return null;
  return response.json();
}

function showPanel(panel) {
  [el.emptyState, el.newVibeForm, el.vibeView].forEach((p) => p.classList.add("hidden"));
  panel.classList.remove("hidden");
}

async function loadVibes() {
  state.vibes = await api("/api/vibes");
  renderSidebar();
}

function renderSidebar() {
  el.vibeList.innerHTML = "";
  for (const vibe of state.vibes) {
    const row = document.createElement("div");
    row.className = "vibe-row";

    const btn = document.createElement("button");
    btn.className = "vibe-item" + (state.currentVibe && state.currentVibe.id === vibe.id ? " active" : "");
    btn.textContent = vibe.name;
    btn.addEventListener("click", () => selectVibe(vibe.id));
    row.appendChild(btn);

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "vibe-delete";
    deleteBtn.title = "Delete vibe";
    deleteBtn.textContent = "\u{1F5D1}️";
    deleteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteVibe(vibe);
    });
    row.appendChild(deleteBtn);

    el.vibeList.appendChild(row);
  }
}

async function deleteVibe(vibe) {
  if (!confirm(`Delete "${vibe.name}"? This removes its seeds and all recommendation rounds. This can't be undone.`)) {
    return;
  }
  await api(`/api/vibes/${vibe.id}`, { method: "DELETE" });
  const wasCurrent = state.currentVibe && state.currentVibe.id === vibe.id;
  if (wasCurrent) state.currentVibe = null;
  await loadVibes();
  if (wasCurrent) {
    showPanel(el.emptyState);
  }
}

async function selectVibe(id) {
  state.currentVibe = await api(`/api/vibes/${id}`);
  if (state.currentVibe.source === "playlist") await loadPlaylist();
  renderSidebar();
  renderVibeView();
}

function renderVibeView() {
  showPanel(el.vibeView);
  el.vibeTitle.textContent = state.currentVibe.name;
  el.songSearch.value = "";
  el.artistFilterInput.value = "";
  el.artistFilterInput.classList.add("hidden");
  el.searchResults.innerHTML = "";
  el.artistBrowsePanel.classList.add("hidden");
  el.artistBrowseSearch.value = "";
  el.artistBrowseResults.innerHTML = "";
  el.artistTrackList.innerHTML = "";
  el.weightsPanel.classList.add("hidden");
  el.generateError.classList.add("hidden");
  el.playlistPickPanel.classList.add("hidden");
  renderSource();
  renderSeedChips();
  renderRounds();
  renderWeights();
  renderPopularitySlider();
}

// ---------- recommendation source: ReccoBeats catalogue or the hand-labeled playlist ----------

const SOURCE_HINTS = {
  catalog: "Recommendations come from ReccoBeats' whole catalogue.",
  playlist: "Recommendations come only from our 108 hand-labeled playlist songs, the same pool as the experiments. Each song shows its label.",
};

async function loadPlaylist() {
  if (!state.playlist) {
    state.playlist = await api("/api/playlist");
    state.playlistLabel = Object.fromEntries(state.playlist.map((s) => [s.reccobeats_id, s.label]));
    const labels = [...new Set(state.playlist.map((s) => s.label))].sort();
    el.playlistLabelFilter.innerHTML = "";
    for (const value of ["", ...labels]) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = value || "All vibes";
      el.playlistLabelFilter.appendChild(opt);
    }
  }
  return state.playlist;
}

function isPlaylistMode() {
  return state.currentVibe && state.currentVibe.source === "playlist";
}

function renderSource() {
  const source = state.currentVibe.source || "catalog";
  el.sourceButtons.forEach((btn) => {
    const active = btn.dataset.source === source;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });
  el.sourceHint.textContent = SOURCE_HINTS[source];
  el.playlistPickToggle.classList.toggle("hidden", source !== "playlist");
  if (source !== "playlist") el.playlistPickPanel.classList.add("hidden");
}

el.sourceButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (btn.dataset.source === state.currentVibe.source) return;
    try {
      state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}/source`, {
        method: "PUT",
        body: JSON.stringify({ source: btn.dataset.source }),
      });
      if (isPlaylistMode()) await loadPlaylist();
    } catch (err) {
      alert(err.message);
      return;
    }
    renderSource();
    renderRounds();
  });
});

el.playlistPickToggle.addEventListener("click", async () => {
  el.playlistPickPanel.classList.toggle("hidden");
  if (!el.playlistPickPanel.classList.contains("hidden")) {
    await loadPlaylist();
    renderPlaylistPicker();
  }
});

el.playlistLabelFilter.addEventListener("change", renderPlaylistPicker);

function renderPlaylistPicker() {
  const seedIds = new Set(state.currentVibe.seeds.map((s) => s.reccobeats_id));
  const wanted = el.playlistLabelFilter.value;
  const songs = state.playlist
    .filter((s) => !seedIds.has(s.reccobeats_id) && (!wanted || s.label === wanted))
    .map((s) => ({ ...s, title: s.title, artist: `${s.artist}  ·  ${s.label}` }));
  renderTrackRows(el.playlistPickList, songs, async (song) => {
    const original = state.playlist.find((s) => s.reccobeats_id === song.reccobeats_id);
    await addSeed({ reccobeats_id: original.reccobeats_id, title: original.title, artist: original.artist,
                    spotify_url: original.spotify_url });
    renderPlaylistPicker();
  });
}

function renderPopularitySlider() {
  const value = state.currentVibe.popularity_fraction ?? 0.5;
  el.popularitySlider.value = value;
  el.popularityValue.textContent = value.toFixed(2);
}

el.popularitySlider.addEventListener("input", () => {
  el.popularityValue.textContent = parseFloat(el.popularitySlider.value).toFixed(2);
});

el.popularitySlider.addEventListener("change", async () => {
  state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}/popularity`, {
    method: "PUT",
    body: JSON.stringify({ popularity_fraction: parseFloat(el.popularitySlider.value) }),
  });
});

function renderSeedChips() {
  el.seedChips.innerHTML = "";
  for (const seed of state.currentVibe.seeds) {
    const chip = document.createElement("div");
    chip.className = "seed-chip";

    if (seed.thumbnail_url) {
      const img = document.createElement("img");
      img.className = "thumb";
      img.src = seed.thumbnail_url;
      chip.appendChild(img);
    }

    const label = document.createElement("span");
    label.textContent = `${seed.title} — ${seed.artist}`;
    chip.appendChild(label);

    const removeBtn = document.createElement("button");
    removeBtn.textContent = "x";
    removeBtn.addEventListener("click", () => removeSeed(seed.id));
    chip.appendChild(removeBtn);

    el.seedChips.appendChild(chip);
  }

  const seedCount = state.currentVibe.seeds.length;
  const hasRounds = state.currentVibe.rounds.length > 0;
  el.generateBtn.disabled = seedCount < MIN_SEEDS;
  el.generateBtn.textContent = hasRounds ? "Generate 5 more" : "Generate recommendations";
}

function renderRounds() {
  el.rounds.innerHTML = "";
  for (const round of state.currentVibe.rounds) {
    el.rounds.appendChild(buildRoundCard(round));
  }
}

function buildRoundCard(round) {
  const roundDiv = document.createElement("div");
  roundDiv.className = "round";

  const headerRow = document.createElement("div");
  headerRow.className = "round-header";

  const heading = document.createElement("h3");
  heading.textContent = `Round ${round.round_number}`;
  headerRow.appendChild(heading);

  const sub = document.createElement("span");
  sub.className = "round-sub";
  const rated = round.songs.filter((s) => s.thumbs === 1 || s.thumbs === -1).length;
  sub.textContent = `from ${round.seed_count_at_time} seed songs · ${rated}/${round.songs.length} rated`;
  headerRow.appendChild(sub);

  roundDiv.appendChild(headerRow);

  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = "Thumbs up the songs that fit this vibe, thumbs down the ones that don't. Your next round uses your votes.";
  roundDiv.appendChild(hint);

  for (const song of round.songs) {
    roundDiv.appendChild(buildSongCard(song, round));
  }
  return roundDiv;
}

async function setThumbs(round, song, value) {
  const next = song.thumbs === value ? null : value; // clicking the same thumb again clears it
  try {
    const updated = await api(
      `/api/vibes/${state.currentVibe.id}/rounds/${round.id}/songs/${song.id}/thumbs`,
      { method: "PUT", body: JSON.stringify({ thumbs: next }) },
    );
    song.thumbs = updated.thumbs;
  } catch (err) {
    alert(err.message);
    return;
  }
  renderRounds();
}

el.weightsToggle.addEventListener("click", () => {
  el.weightsPanel.classList.toggle("hidden");
});

async function renderWeights() {
  if (!state.featureMeta) {
    state.featureMeta = await api("/api/features");
  }

  el.weightsList.innerHTML = "";
  const weights = state.currentVibe.feature_weights || {};

  for (const feature of state.featureMeta) {
    const row = document.createElement("div");
    row.className = "weight-row";

    const labelRow = document.createElement("div");
    labelRow.className = "weight-label-row";

    const label = document.createElement("label");
    label.textContent = feature.label;
    labelRow.appendChild(label);

    const valueDisplay = document.createElement("span");
    valueDisplay.className = "weight-value";
    const currentValue = weights[feature.key] ?? feature.default_weight;
    valueDisplay.textContent = currentValue.toFixed(1);
    labelRow.appendChild(valueDisplay);

    row.appendChild(labelRow);

    const description = document.createElement("p");
    description.className = "hint weight-description";
    description.textContent = feature.description;
    row.appendChild(description);

    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = "0";
    slider.max = "3";
    slider.step = "0.05";
    slider.value = currentValue;
    slider.addEventListener("input", () => {
      valueDisplay.textContent = parseFloat(slider.value).toFixed(1);
    });
    slider.addEventListener("change", () => {
      saveWeight(feature.key, parseFloat(slider.value));
    });
    row.appendChild(slider);

    el.weightsList.appendChild(row);
  }
}

async function saveWeight(key, value) {
  state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}/weights`, {
    method: "PUT",
    body: JSON.stringify({ weights: { [key]: value } }),
  });
}

function buildSongCard(song, round) {
  const card = document.createElement("div");
  card.className = "song-card";
  if (song.thumbs === 1) card.classList.add("liked");
  if (song.thumbs === -1) card.classList.add("disliked");

  const rankBadge = document.createElement("span");
  rankBadge.className = "rec-rank";
  rankBadge.textContent = String(song.rank).padStart(2, "0");
  card.appendChild(rankBadge);

  if (song.thumbnail_url) {
    const img = document.createElement("img");
    img.className = "thumb";
    img.src = song.thumbnail_url;
    card.appendChild(img);
  }

  const meta = document.createElement("div");
  meta.className = "song-meta";

  const title = document.createElement("div");
  title.innerHTML = `<strong>${escapeHtml(song.title)}</strong> — ${escapeHtml(song.artist)}`;
  meta.appendChild(title);

  const score = document.createElement("div");
  score.className = "score";
  score.textContent = `Match: ${song.match_score}%`;
  meta.appendChild(score);

  const label = isPlaylistMode() && state.playlistLabel ? state.playlistLabel[song.reccobeats_id] : null;
  if (label) {
    const chip = document.createElement("span");
    chip.className = "label-chip";
    chip.textContent = label;
    meta.appendChild(chip);
  }

  const explanation = document.createElement("div");
  explanation.className = "explanation";
  explanation.textContent = song.explanation;
  meta.appendChild(explanation);

  if (song.spotify_url) {
    const link = document.createElement("a");
    link.href = song.spotify_url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "Open in Spotify";
    meta.appendChild(document.createElement("br"));
    meta.appendChild(link);
  }

  card.appendChild(meta);

  if (round) {
    const votes = document.createElement("div");
    votes.className = "votes";
    for (const [value, icon, label] of [[1, "\u{1F44D}", "Fits the vibe"], [-1, "\u{1F44E}", "Doesn't fit"]]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vote " + (value === 1 ? "up" : "down") + (song.thumbs === value ? " selected" : "");
      btn.textContent = icon;
      btn.title = label;
      btn.setAttribute("aria-label", label);
      btn.setAttribute("aria-pressed", song.thumbs === value ? "true" : "false");
      btn.addEventListener("click", () => setThumbs(round, song, value));
      votes.appendChild(btn);
    }
    card.appendChild(votes);
  }
  return card;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

let searchTimeout = null;
function scheduleSearch() {
  clearTimeout(searchTimeout);
  const query = el.songSearch.value.trim();
  // ReccoBeats requires at least 3 characters in the title search.
  if (query.length < 3) {
    el.searchResults.innerHTML = "";
    return;
  }
  searchTimeout = setTimeout(() => runSearch(query, el.artistFilterInput.value.trim()), 300);
}

el.songSearch.addEventListener("input", scheduleSearch);
el.artistFilterInput.addEventListener("input", scheduleSearch);

el.artistFilterToggle.addEventListener("click", () => {
  const isHidden = el.artistFilterInput.classList.contains("hidden");
  if (isHidden) {
    el.artistFilterInput.classList.remove("hidden");
    el.artistFilterInput.focus();
  } else {
    el.artistFilterInput.classList.add("hidden");
    el.artistFilterInput.value = "";
    scheduleSearch();
  }
});

async function runSearch(query, artist) {
  let results;
  try {
    const params = new URLSearchParams({ q: query });
    if (artist) params.set("artist", artist);
    results = await api(`/api/search?${params.toString()}`);
  } catch (err) {
    el.searchResults.innerHTML = "";
    return;
  }
  renderTrackRows(el.searchResults, results, addSeed);
}

// Shared renderer for any list of {title, artist, thumbnail_url, ...} tracks that should add a seed on click.
function renderTrackRows(container, tracks, onClick) {
  container.innerHTML = "";
  for (const track of tracks) {
    const row = document.createElement("div");
    row.className = "search-result-row";

    if (track.thumbnail_url) {
      const img = document.createElement("img");
      img.className = "thumb";
      img.src = track.thumbnail_url;
      row.appendChild(img);
    }

    const label = document.createElement("span");
    label.textContent = `${track.title} — ${track.artist}`;
    row.appendChild(label);

    row.addEventListener("click", () => onClick(track));
    container.appendChild(row);
  }
}

el.artistBrowseToggle.addEventListener("click", () => {
  const isHidden = el.artistBrowsePanel.classList.contains("hidden");
  if (isHidden) {
    el.artistBrowsePanel.classList.remove("hidden");
    el.artistBrowseSearch.focus();
  } else {
    el.artistBrowsePanel.classList.add("hidden");
    el.artistBrowseSearch.value = "";
    el.artistBrowseResults.innerHTML = "";
    el.artistTrackList.innerHTML = "";
  }
});

let artistSearchTimeout = null;
el.artistBrowseSearch.addEventListener("input", () => {
  clearTimeout(artistSearchTimeout);
  const query = el.artistBrowseSearch.value.trim();
  el.artistTrackList.innerHTML = "";
  if (query.length < 2) {
    el.artistBrowseResults.innerHTML = "";
    return;
  }
  artistSearchTimeout = setTimeout(() => runArtistSearch(query), 300);
});

async function runArtistSearch(query) {
  let artists;
  try {
    artists = await api(`/api/artists/search?q=${encodeURIComponent(query)}`);
  } catch (err) {
    el.artistBrowseResults.innerHTML = "";
    return;
  }
  el.artistBrowseResults.innerHTML = "";
  for (const artist of artists) {
    const row = document.createElement("div");
    row.className = "search-result-row";
    row.textContent = artist.name;
    row.addEventListener("click", () => loadArtistTracks(artist));
    el.artistBrowseResults.appendChild(row);
  }
}

async function loadArtistTracks(artist) {
  el.artistTrackList.innerHTML = "<p class=\"hint\">Loading songs...</p>";
  let tracks;
  try {
    tracks = await api(`/api/artists/${encodeURIComponent(artist.artist_id)}/tracks`);
  } catch (err) {
    el.artistTrackList.innerHTML = "";
    return;
  }
  const heading = document.createElement("p");
  heading.className = "hint";
  heading.textContent = `Songs by ${artist.name} (most popular first):`;
  el.artistTrackList.innerHTML = "";
  el.artistTrackList.appendChild(heading);

  const list = document.createElement("div");
  el.artistTrackList.appendChild(list);
  renderTrackRows(list, tracks, addSeed);
}

async function addSeed(result) {
  try {
    await api(`/api/vibes/${state.currentVibe.id}/seeds`, {
      method: "POST",
      body: JSON.stringify(result),
    });
  } catch (err) {
    alert(err.message);
    return;
  }
  el.songSearch.value = "";
  el.searchResults.innerHTML = "";
  state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}`);
  renderSeedChips();
}

async function removeSeed(seedId) {
  await api(`/api/vibes/${state.currentVibe.id}/seeds/${seedId}`, { method: "DELETE" });
  state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}`);
  renderSeedChips();
}

el.generateBtn.addEventListener("click", async () => {
  el.generateError.classList.add("hidden");
  el.generateBtn.disabled = true;
  try {
    await api(`/api/vibes/${state.currentVibe.id}/generate`, { method: "POST" });
    state.currentVibe = await api(`/api/vibes/${state.currentVibe.id}`);
    renderSeedChips();
    renderRounds();
  } catch (err) {
    el.generateError.textContent = err.message;
    el.generateError.classList.remove("hidden");
  } finally {
    el.generateBtn.disabled = state.currentVibe.seeds.length < MIN_SEEDS;
  }
});

el.newVibeBtn.addEventListener("click", () => {
  el.newVibeName.value = "";
  showPanel(el.newVibeForm);
});

el.createVibeBtn.addEventListener("click", async () => {
  const name = el.newVibeName.value.trim();
  if (!name) return;
  const vibe = await api("/api/vibes", { method: "POST", body: JSON.stringify({ name }) });
  await loadVibes();
  await selectVibe(vibe.id);
});

el.newVibeName.addEventListener("keydown", (e) => {
  if (e.key === "Enter") el.createVibeBtn.click();
});

loadVibes();
