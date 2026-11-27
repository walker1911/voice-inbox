(() => {
  "use strict";

  const engines = { qwen: "千问 Qwen3-ASR", whisper: "Whisper", stream: "实时模型" };
  const endpoint = "/api/asr-settings";
  const styles = `
    .asr-panel { width: min(540px, calc(100% - 24px)); max-height: min(830px,calc(100dvh - 28px)); margin: auto; overflow: hidden; border: 1px solid #414841; border-radius: 16px; padding: 0; background: #202423; color: #e3e9e4; font: 14px/1.5 var(--sans,system-ui); color-scheme: dark; box-shadow: 0 22px 100px #0008; }
    .asr-panel::backdrop { background: #080a09b8; }
    .asr-panel *, .asr-panel *::before, .asr-panel *::after { box-sizing: border-box; }
    .asr-panel form { display: flex; flex-direction: column; max-height: inherit; margin: 0; }
    .asr-top,.asr-actions { flex: none; display:flex; align-items:center; gap:12px; padding: 14px 22px; }
    .asr-top { justify-content: space-between; border-bottom: 1px solid #373d38; }
    .asr-top h2 { font-size: 20px; line-height: 1.2; font-weight: 620; margin: 0; }
    .asr-panel button { font: inherit; cursor: pointer; }
    .asr-x { color: #bac4bd; background: none; border: 0; border-radius: 8px; font: 26px/1 system-ui !important; width: 36px; height: 36px; }
    .asr-x:hover,.asr-tertiary:hover { background: #333b35; }
    .asr-scroll { padding: 0 22px 18px; min-height: 0; overflow-y: auto; scrollbar-gutter: stable; }
    .asr-fields { padding:0; margin:0; border:0; min-width:0; }
    .asr-option,.asr-field { display:grid; gap:6px; margin-top: 18px; }
    .asr-option { grid-template-columns:minmax(0,1fr) auto; align-items:center; }
    .asr-label { display:block; color:#e0e7e2; font-weight:600; }
    .asr-hint,.asr-statusline { margin:0; color:#aeb8b1; font-size:12px; line-height:1.6; }
    .asr-switch { position:relative; cursor:pointer; }
    .asr-switch input { position:absolute; inset:0; margin:0; width:100%; height:100%; opacity:0; }
    .asr-switch span { display:block; width:40px; height:24px; border:1px solid #859087; border-radius:999px; background:#414a43; pointer-events:none; }
    .asr-switch span::after { content:""; position:absolute; left:4px; top:4px; width:16px; height:16px; border-radius:50%; background:#d9e2dc; }
    .asr-switch input:checked+span { background:#a3dbb6; border-color:#a3dbb6; }
    .asr-switch input:checked+span::after { left:20px; background:#1b3020; }
    .asr-panel :focus-visible,.asr-switch input:focus-visible+span { outline:2px solid #a3dbb6; outline-offset:3px; }
    .asr-panel select,.asr-panel textarea { width:100%; margin:0; padding:9px 11px; border:1px solid #475048; border-radius:8px; color:#e4eae5; background:#171c19; font:inherit; }
    .asr-panel textarea { resize:vertical; min-height:56px; }
    .asr-panel textarea::placeholder { color:#8d9991; }
    .asr-panel :disabled { cursor:default; }
    .asr-panel select:disabled,.asr-panel button:disabled { opacity:.55; }
    .asr-fieldhead { display:flex; align-items:baseline; justify-content:space-between; gap:12px; }
    .asr-count { font-size:12px; color:#aeb8b1; font-variant-numeric:tabular-nums; }
    .asr-health { padding-top:14px; margin-top:18px; border-top:1px solid #373d38; }
    .asr-health summary { cursor:pointer; color:#cbd5ce; font-size:13px; }
    .asr-model { display:grid; grid-template-columns:1fr auto; align-items:baseline; gap:3px 12px; margin:8px 0; font-size:13px; }
    .asr-badge { color:#b5c0b8; }
    .asr-badge[data-state=ready] { color:#a3dbb6; }
    .asr-badge[data-state=unavailable] { color:#e1be96; }
    .asr-detail { grid-column:1/-1; font-size:12px; color:#c7b6a7; overflow-wrap:anywhere; white-space:pre-wrap; }
    .asr-actions { justify-content:flex-end; border-top:1px solid #373d38; }
    .asr-tertiary,.asr-primary { padding:8px 16px; border-radius:8px; border:1px solid #49524b; background:transparent; color:#d3ddd6; }
    .asr-primary { border-color:#a3dbb6; background:#a3dbb6; color:#15271a; font-weight:650 !important; }
    .asr-primary:enabled:hover { background:#bee9c9; }
    .asr-feedback { margin:14px 0 0; font-size:13px; line-height:1.65; color:#a3dbb6; overflow-wrap:anywhere; }
    .asr-feedback[data-error=true] { color:#f0c3a2; }
    .asr-feedback:empty { display:none; }
    .asr-panel [hidden] { display:none !important; }
    @media(max-width:440px) { .asr-top,.asr-actions {padding:12px 16px} .asr-scroll {padding:0 16px 16px} }
  `;

  function buildPanel() {
    const style = document.createElement("style");
    style.textContent = styles;
    document.head.append(style);
    const panel = document.createElement("dialog");
    panel.className = "asr-panel";
    panel.id = "asr-settings-dialog";
    panel.setAttribute("aria-labelledby", "asr-title");
    panel.innerHTML = `
      <form>
        <header class="asr-top">
          <h2 id="asr-title">语音识别设置</h2>
          <button class="asr-x" type="button" aria-label="关闭设置" data-close autofocus>×</button>
        </header>
        <div class="asr-scroll">
          <p class="asr-feedback" id="asr-feedback" role="status" aria-live="polite"></p>
          <fieldset class="asr-fields" disabled>
            <div class="asr-option">
              <div><label class="asr-label" id="asr-enabled-label" for="asr-enabled">松手后整段复核</label>
                <p class="asr-hint" id="asr-enabled-hint">关闭时，实时模型仍会从头转写整段录音。</p></div>
              <label class="asr-switch"><input type="checkbox" id="asr-enabled" role="switch" aria-labelledby="asr-enabled-label" aria-describedby="asr-enabled-hint"><span aria-hidden="true"></span></label>
            </div>
            <div class="asr-field">
              <label class="asr-label" for="asr-engine">复核引擎</label>
              <select id="asr-engine" aria-describedby="asr-engine-hint">
                <option value="auto">自动选择</option><option value="qwen">千问 Qwen3-ASR</option>
                <option value="whisper">Whisper</option><option value="stream">实时模型</option>
              </select>
              <p class="asr-hint" id="asr-engine-hint"></p>
            </div>
            <div class="asr-field">
              <label class="asr-label" for="asr-words">关键词与专名</label>
              <textarea id="asr-words" rows="2" placeholder="每行一个人名、品牌或术语" aria-describedby="asr-words-hint"></textarea>
              <p class="asr-hint" id="asr-words-hint"></p>
            </div>
            <div class="asr-field">
              <div class="asr-fieldhead"><label class="asr-label" for="asr-context">本次口述背景</label><span class="asr-count" id="asr-count"></span></div>
              <textarea id="asr-context" rows="2" placeholder="例如，这次在讨论播客嘉宾与节目名称。" aria-describedby="asr-context-hint asr-count"></textarea>
              <p class="asr-hint" id="asr-context-hint">千问复核和词级 AI 校对会参考这段背景。可填写主题、人物或术语的使用场景。</p>
            </div>
          </fieldset>
          <details class="asr-health"><summary>本机引擎状态</summary><div id="asr-models"></div><p class="asr-statusline" id="asr-last"></p></details>
        </div>
        <footer class="asr-actions">
          <button class="asr-tertiary" type="button" data-close>关闭</button>
          <button class="asr-tertiary" type="button" id="asr-reload" hidden>重新读取</button>
          <button class="asr-primary" type="submit" disabled>保存设置</button>
        </footer>
      </form>`;
    document.body.append(panel);
    return panel;
  }

  async function request(body) {
    const options = { cache: "no-store" };
    if (body) Object.assign(options, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    let response;
    try { response = await fetch(endpoint, options); }
    catch { throw new Error("连接本机收件箱失败，请检查服务是否正在运行。"); }
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || ("本机服务返回错误（HTTP " + response.status + "）。"));
    return result;
  }

  function createController() {
    const panel = buildPanel();
    const find = (query) => panel.querySelector(query);
    const form = find("form"), fields = find("fieldset"), submit = find("[type=submit]");
    const enabled = find("#asr-enabled"), engine = find("#asr-engine"), words = find("#asr-words");
    const context = find("#asr-context"), message = find("#asr-feedback"), reload = find("#asr-reload");
    const health = find(".asr-health"), models = find("#asr-models");
    let version = 0, opener, lastHealth, saving = false;

    function feedback(text, error = false) {
      message.dataset.error = String(error);
      message.textContent = text;
      if (text) message.scrollIntoView({ block: "nearest" });
    }

    function updateChoices() {
      engine.disabled = !enabled.checked;
      const help = { auto: "依次尝试千问、Whisper 和实时模型。", qwen: "使用千问整段复核，可参考常用专名和口述背景。",
        whisper: "使用本机 Whisper 模型进行整段复核。", stream: "使用实时模型重新读取整段录音。" };
      find("#asr-engine-hint").textContent = enabled.checked ? help[engine.value] : "当前使用实时模型。";
    }

    function count() {
      const n = Array.from(context.value).length;
      find("#asr-count").textContent = n + " / 500";
      context.setCustomValidity(n > 500 ? "口述背景最多可填写 500 个字。" : "");
    }

    function showEngines(settings) {
      const states = settings.engines || {};
      const signature = JSON.stringify([states, settings.last_final_engine]);
      if (signature === lastHealth) return;
      lastHealth = signature;
      const fragment = document.createDocumentFragment();
      for (const [name, label] of Object.entries(engines)) {
        const info = states[name] || {};
        const row = document.createElement("div");
        row.className = "asr-model";
        const title = document.createElement("span"), badge = document.createElement("span");
        title.textContent = info.name || label;
        if (name === "stream") {
          const model = { "zipformer": "Zipformer", "paraformer-windowed": "Paraformer 分窗",
            "paraformer-streaming": "Paraformer 流式" }[info.backend];
          if (model) title.textContent = "实时 · " + model;
        }
        badge.className = "asr-badge";
        badge.dataset.state = info.state || "unknown";
        badge.textContent = info.state === "ready" ? "已就绪" : info.state === "unavailable" ? "不可用" :
          info.preloaded ? "已预热" : info.state === "detected" ? "已找到模型" : "待检测";
        row.append(title, badge);
        if (info.detail) {
          const detail = document.createElement("p");
          detail.className = "asr-detail";
          detail.textContent = info.detail;
          row.append(detail);
        }
        fragment.append(row);
      }
      models.replaceChildren(fragment);
      const previous = engines[settings.last_final_engine];
      find("#asr-last").textContent = previous ? "最近一次整段识别使用了" + previous + "。" : "";
      find("#asr-words-hint").textContent = states.stream?.supports_hotwords ?
          "实时识别、整段复核和 AI 校对会参考这些词。校对时会尽量把完整专名分成一个词。" : "千问、Whisper 和 AI 校对会参考这些词。校对时会尽量把完整专名分成一个词。";
    }

    async function load() {
      const turn = ++version;
      fields.disabled = true;
      submit.disabled = true;
      reload.hidden = true;
      health.hidden = true;
      feedback("正在读取本机设置…");
      try {
        const settings = await request();
        if (version !== turn || !panel.open) return;
        enabled.checked = settings.final_enabled !== false;
        engine.value = settings.final_engine || "auto";
        words.value = (settings.hotwords || []).join("\n");
        context.value = settings.context || "";
        updateChoices(); count(); showEngines(settings);
        fields.disabled = false;
        submit.disabled = false;
        health.hidden = false;
        feedback("");
      } catch (error) {
        if (version !== turn || !panel.open) return;
        reload.hidden = false;
        feedback(error.message, true);
      }
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (saving || fields.disabled || !form.reportValidity()) return;
      const turn = version;
      const data = { final_enabled: enabled.checked, final_engine: engine.value, hotwords: words.value, context: context.value };
      saving = true;
      fields.disabled = true; submit.disabled = true;
      feedback("正在保存…");
      try {
        const reply = await request(data);
        if (turn !== version || !panel.open) return;
        if (reply.asr_settings) {
          showEngines(reply.asr_settings);
          words.value = (reply.asr_settings.hotwords || []).join("\n");
          context.value = reply.asr_settings.context || "";
          count();
        }
        feedback("设置已保存。");
      } catch (error) {
        if (turn === version && panel.open) feedback(error.message, true);
      } finally {
        if (turn === version && panel.open) { fields.disabled = false; submit.disabled = false; }
        saving = false;
      }
    });
    for (const button of panel.querySelectorAll("[data-close]")) button.addEventListener("click", () => panel.close());
    panel.addEventListener("close", () => { ++version; opener?.focus(); });
    window.addEventListener("asr-settings-state", (event) => {
      if (panel.open && event.detail) showEngines(event.detail);
    });
    reload.addEventListener("click", load);
    enabled.addEventListener("change", updateChoices);
    engine.addEventListener("change", updateChoices);
    context.addEventListener("input", count);
    form.addEventListener("input", () => { if (!saving) feedback(""); });
    return (trigger) => {
      if (panel.open) return;
      opener = trigger;
      panel.showModal();
      find(".asr-scroll").scrollTop = 0;
      load();
    };
  }

  let open;
  document.addEventListener("click", (event) => {
    const trigger = event.target.closest?.("[data-asr-settings],#asr-settings-open");
    if (trigger) { open ||= createController(); open(trigger); }
  });
})();
