(() => {
  const CELL_LABELS = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"];
  const STATE_ICONS = {
    DISCONNECTED: "🔌",
    NOT_CALIBRATED: "🧭",
    IDLE: "📄",
    NEED_CLEAN_BOARD: "📄",
    READY_FOR_GAME: "✏️",
    WAITING_FOR_HUMAN: "✏️",
    HAND_DETECTED: "✋",
    CONFIRMING_MOVE: "⏳",
    ROBOT_MOVING: "🤖",
    GAME_OVER_ROBOT_WIN: "🏆",
    GAME_OVER_DRAW: "🤝",
    GAME_OVER_HUMAN_WIN: "🎉",
    PAUSED_ERROR: "⚠️",
  };

  let latestSnapshot = null;
  let jogStepMm = 5;
  let lastEventId = 0;
  let soundEnabled = true;
  let voiceEnabled = true;
  let simHandState = false;
  let simShiftToggle = false;
  let audioCtx = null;

  const $ = (id) => document.getElementById(id);

  // ---------- Audio & Czech Voice ----------
  function playTone(freqs, dur = 0.14) {
    if (!soundEnabled) return;
    try {
      if (!audioCtx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        audioCtx = new Ctx();
      }
      if (audioCtx.state === "suspended") audioCtx.resume();
      freqs.forEach((f, idx) => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.value = f;
        const start = audioCtx.currentTime + idx * (dur * 0.85);
        gain.gain.setValueAtTime(0.001, start);
        gain.gain.exponentialRampToValueAtTime(0.14, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, start + dur);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(start);
        osc.stop(start + dur + 0.02);
      });
    } catch (_) {}
  }

  function speakCs(text) {
    if (!voiceEnabled || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = "cs-CZ";
      u.rate = 1.02;
      window.speechSynthesis.speak(u);
    } catch (_) {}
  }

  function handleSoundEvent(ev) {
    if (ev === "ready") {
      playTone([523, 659, 784]);
      speakCs("Připraven ke hře. Můžeš kreslit!");
    } else if (ev === "move") {
      playTone([440, 554]);
    } else if (ev === "your_turn") {
      playTone([587, 740]);
      speakCs("Jsi na tahu.");
    } else if (ev === "robot_win") {
      playTone([523, 659, 784, 1046], 0.18);
      speakCs("Konec hry. Tentokrát vyhrál robot!");
    } else if (ev === "draw") {
      playTone([523, 587, 523], 0.16);
      speakCs("Konec hry. Je to remíza!");
    } else if (ev === "error") {
      playTone([220, 180], 0.2);
    }
  }

  // ---------- API Helpers ----------
  async function postJson(url, body = null) {
    const opts = { method: "POST", headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      alert(data.detail || `Chyba požadavku (${resp.status})`);
      throw new Error(data.detail || resp.statusText);
    }
    return data;
  }

  // ---------- Build 3x3 Board & Fills ----------
  const boardEl = $("ttt-board");
  const cellEls = [];
  for (let i = 0; i < 9; i++) {
    const div = document.createElement("div");
    div.className = "ttt-cell";
    div.innerHTML = `<span class="cell-lbl">${CELL_LABELS[i]}</span><span class="cell-sym"></span>`;
    div.addEventListener("click", async () => {
      if (!latestSnapshot || !latestSnapshot.camera_state?.simulated) return;
      if (latestSnapshot.board[i] !== null) return;
      await postJson("/api/sim/move", {
        cell_idx: i,
        symbol: $("sim-symbol").value,
        color: $("sim-color").value,
      });
    });
    boardEl.appendChild(div);
    cellEls.push(div);
  }

  const fillsGrid = $("fills-grid");
  const fillEls = [];
  for (let i = 0; i < 9; i++) {
    const d = document.createElement("div");
    d.className = "fill-item";
    d.innerHTML = `<span>${CELL_LABELS[i]}</span><strong>0.0%</strong>`;
    fillsGrid.appendChild(d);
    fillEls.push(d);
  }

  // ---------- Tabs ----------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // ---------- Topbar Actions ----------
  $("btn-sound").addEventListener("click", async () => {
    soundEnabled = !soundEnabled;
    $("btn-sound").classList.toggle("off", !soundEnabled);
    await postJson("/api/settings", { sound_enabled: soundEnabled });
  });
  $("btn-voice").addEventListener("click", async () => {
    voiceEnabled = !voiceEnabled;
    $("btn-voice").classList.toggle("off", !voiceEnabled);
    await postJson("/api/settings", { voice_enabled: voiceEnabled });
  });
  $("btn-fullscreen").addEventListener("click", () => {
    document.body.classList.toggle("kids-mode");
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  });
  $("btn-estop").addEventListener("click", () => postJson("/api/game/stop"));

  // ---------- Game Actions ----------
  $("btn-new-game").addEventListener("click", () => postJson("/api/game/new"));
  $("btn-resume").addEventListener("click", () => postJson("/api/game/resume"));
  $("btn-swap-sym").addEventListener("click", () => postJson("/api/game/swap-symbols"));

  $("btn-sim-hand").addEventListener("click", async () => {
    simHandState = !simHandState;
    $("btn-sim-hand").textContent = simHandState ? "✋ Odebrat ruku" : "✋ Ruka nad deskou";
    await postJson("/api/sim/hand", { present: simHandState });
  });
  $("btn-sim-clear").addEventListener("click", () => postJson("/api/sim/clear"));
  $("btn-sim-shift").addEventListener("click", () => {
    simShiftToggle = !simShiftToggle;
    postJson("/api/sim/shift-board", simShiftToggle ? { dx_px: 38, dy_px: -18, angle_deg: 12 } : { dx_px: 0, dy_px: 0, angle_deg: 0 });
  });

  // ---------- Calibration & Hardware Actions ----------
  $("btn-connect").addEventListener("click", () =>
    postJson("/api/robot/connect", {
      ur_ip: $("cfg-ur-ip").value.trim(),
      simulate_ur: $("cfg-sim-ur").checked,
      simulate_camera: $("cfg-sim-cam").checked,
    })
  );
  $("btn-move-look").addEventListener("click", () => postJson("/api/robot/move-look"));
  $("btn-unlock").addEventListener("click", async () => {
    const res = await postJson("/api/robot/unlock");
    alert(res.message || "Příkaz odeslán.");
  });

  document.querySelectorAll(".step-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".step-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      jogStepMm = Number(b.dataset.step);
    });
  });

  document.querySelectorAll(".jog-btn").forEach((b) => {
    b.addEventListener("click", () =>
      postJson("/api/robot/jog", {
        dx_mm: Number(b.dataset.dx) * jogStepMm,
        dy_mm: Number(b.dataset.dy) * jogStepMm,
        dz_mm: Number(b.dataset.dz) * jogStepMm,
        lock_orientation: $("jog-lock-ori").checked,
      })
    );
  });

  $("btn-cal-look").addEventListener("click", () => postJson("/api/calibration/save-look"));
  document.querySelectorAll(".touch-btn").forEach((b) => {
    b.addEventListener("click", () => postJson(`/api/calibration/save-touch/${b.dataset.id}`));
  });
  $("btn-dry-run").addEventListener("click", () => postJson("/api/calibration/dry-run"));
  $("btn-cal-autofill").addEventListener("click", () => postJson("/api/calibration/mock-autofill"));
  $("btn-cal-reset").addEventListener("click", () => {
    if (confirm("Opravdu vymazat uloženou kalibraci?")) postJson("/api/calibration/reset");
  });
  $("btn-force-move").addEventListener("click", () => postJson("/api/game/force-move"));

  // ---------- Sliders ----------
  let sliderTimer = null;
  document.querySelectorAll(".cfg-slider").forEach((sl) => {
    sl.addEventListener("input", () => {
      const key = sl.dataset.key;
      const scale = Number(sl.dataset.scale || 1);
      $(`val-${key}`).textContent = sl.value;
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(() => {
        postJson("/api/settings", { [key]: Number(sl.value) / scale });
      }, 150);
    });
  });
  $("cfg-draw-winline").addEventListener("change", () =>
    postJson("/api/settings", { draw_winning_line: $("cfg-draw-winline").checked })
  );

  // ---------- Render State Snapshot ----------
  let syncedInputsOnce = false;

  function render(snap) {
    latestSnapshot = snap;

    if (snap.event_id && snap.event_id !== lastEventId) {
      lastEventId = snap.event_id;
      if (snap.sound_event) handleSoundEvent(snap.sound_event);
    }

    soundEnabled = !!snap.settings?.sound_enabled;
    voiceEnabled = !!snap.settings?.voice_enabled;
    $("btn-sound").classList.toggle("off", !soundEnabled);
    $("btn-voice").classList.toggle("off", !voiceEnabled);

    // Status Banner
    const banner = $("status-banner");
    banner.className = `status-banner color-${snap.status_color}`;
    $("status-icon").textContent = STATE_ICONS[snap.state] || "🤖";
    $("status-title").textContent = snap.status_title;
    $("status-subtitle").textContent = snap.status_subtitle;

    const barWrap = $("confirm-bar-wrap");
    if (snap.state === "CONFIRMING_MOVE") {
      barWrap.classList.add("visible");
      $("confirm-bar-fill").style.width = `${Math.round((snap.confirm_progress || 0) * 100)}%`;
    } else {
      barWrap.classList.remove("visible");
    }

    $("btn-resume").classList.toggle("hidden", snap.state !== "PAUSED_ERROR");
    $("btn-new-game").disabled = snap.state === "ROBOT_MOVING";

    // Connection Pills
    const robOk = !!snap.robot_state?.connected;
    const camOk = !!snap.camera_state?.connected;
    $("pill-ur").textContent = `UR${snap.robot_state?.simulated ? " (Sim)" : ""}: ${robOk ? "Připojeno" : "Odpojeno"}`;
    $("pill-ur").className = `conn-pill ${robOk ? "ok" : "err"}`;
    $("pill-cam").textContent = `D435i${snap.camera_state?.simulated ? " (Sim)" : ""}: ${camOk ? `${snap.camera_state.fps} fps` : "Odpojeno"}`;
    $("pill-cam").className = `conn-pill ${camOk ? "ok" : "err"}`;

    // Badges & Board
    const mCount = (snap.markers_found || []).length;
    $("badge-markers").textContent = `${mCount}/4 markery`;
    $("badge-markers").className = `badge ${mCount === 4 ? "ok" : "warn"}`;

    $("badge-hand").textContent = snap.hand_detected ? "✋ Ruka nad deskou" : "✓ Prostor volný";
    $("badge-hand").className = `badge ${snap.hand_detected ? "warn" : "ok"}`;
    $("last-action-info").textContent = snap.last_action_info || "";

    $("pill-human-sym").textContent = `Hráč: ${snap.human_symbol || "?"}`;
    $("pill-robot-sym").textContent = `Robot: ${snap.robot_symbol || "?"}`;

    const nonEmptyCount = (snap.board || []).filter((x) => x !== null).length;
    $("btn-swap-sym").classList.toggle("hidden", !(snap.human_symbol && nonEmptyCount <= 2));

    const winSet = new Set(snap.winning_line || []);
    const canSimClick = !!snap.camera_state?.simulated;
    for (let i = 0; i < 9; i++) {
      const val = snap.board[i];
      const el = cellEls[i];
      el.className = "ttt-cell";
      if (val) el.classList.add(`sym-${val}`);
      if (winSet.has(i)) el.classList.add("win-cell");
      if (canSimClick && val === null) el.classList.add("clickable");
      el.querySelector(".cell-sym").textContent = val || "";
    }

    $("stat-games").textContent = snap.stats?.games_played ?? 0;
    $("stat-draws").textContent = snap.stats?.draws ?? 0;
    $("stat-robot-wins").textContent = snap.stats?.robot_wins ?? 0;
    $("sim-controls").classList.toggle("hidden", !canSimClick);

    // Telemetry & Calibration Tab
    const rs = snap.robot_state || {};
    const cs = snap.camera_state || {};
    $("tel-tcp").textContent = (rs.actual_tcp_pose || []).map((v) => Number(v).toFixed(4)).join(", ");
    $("tel-joints").textContent = (rs.actual_q || []).map((v) => Number(v).toFixed(3)).join(", ");
    $("tel-mode").textContent = `${rs.robot_mode_name || "-"} / ${rs.safety_mode_name || "-"} (${rs.runtime_state_name || "-"})`;
    const errs = [];
    if (rs.last_error) errs.push(`UR: ${rs.last_error}`);
    if (cs.last_error) errs.push(`D435i: ${cs.last_error}`);
    $("tel-errors").textContent = errs.join(" | ");

    const cal = snap.calibration || {};
    $("cal-status-badge").textContent = cal.is_calibrated ? "Zkalibrováno ✓" : "Nekalibrováno";
    $("cal-status-badge").className = `badge ${cal.is_calibrated ? "ok" : "warn"}`;
    $("cal-look-ok").textContent = cal.has_look_pose ? "Uloženo ✓" : "Neuloženo";
    $("cal-look-ok").className = `cal-check ${cal.has_look_pose ? "ok" : ""}`;

    const savedSet = new Set(cal.touch_saved_ids || []);
    [0, 1, 2, 3].forEach((id) => {
      $(`btn-touch-${id}`).classList.toggle("saved", savedSet.has(id));
    });
    $("cal-err-mm").textContent = cal.calibration_error_mm ?? "-";
    $("cal-plane-mm").textContent = cal.table_plane_residual_mm ?? "-";
    $("btn-cal-autofill").classList.toggle("hidden", !snap.robot_state?.simulated);

    for (let i = 0; i < 9; i++) {
      const pct = ((snap.cell_fills?.[i] || 0) * 100).toFixed(1);
      fillEls[i].querySelector("strong").textContent = `${pct}%`;
    }

    if (!syncedInputsOnce && snap.settings) {
      syncedInputsOnce = true;
      $("cfg-ur-ip").value = snap.settings.ur_ip;
      $("cfg-sim-ur").checked = !!snap.settings.simulate_ur;
      $("cfg-sim-cam").checked = !!snap.settings.simulate_camera;
      $("cfg-draw-winline").checked = !!snap.settings.draw_winning_line;
      document.querySelectorAll(".cfg-slider").forEach((sl) => {
        const key = sl.dataset.key;
        const scale = Number(sl.dataset.scale || 1);
        const val = snap.settings[key];
        if (val !== undefined) {
          const disp = Number((val * scale).toFixed(2));
          sl.value = disp;
          $(`val-${key}`).textContent = disp;
        }
      });
    }
  }

  // ---------- WebSocket Connection ----------
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/state`);
    ws.onmessage = (ev) => {
      try {
        render(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      setTimeout(connectWs, 1000);
    };
  }
  connectWs();
})();
