"use strict";
/* Manage view (manage.js): the delete card renders before its plan arrives (it used to throw and the request never
   went out), the two asks walk in order, the confirm deletes, and a pack's quant is shown on its row. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function makeEl(id = "") {
  const listeners = {};
  const el = {
    id, textContent: "", innerHTML: "", hidden: false, disabled: false,
    scrollTop: 0, dataset: {}, style: {},
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    dispatch(type, e) { for (const fn of listeners[type] || []) fn(e); },
    setAttribute(k, v) { this.dataset[k] = String(v); },
    querySelector: () => null,
    querySelectorAll: () => [],
    focus() {},
  };
  // a select's value is its first option until something sets it: the stub keeps innerHTML as the source
  let own = "";
  Object.defineProperty(el, "value", {
    get() {
      if (own) return own;
      const m = /<option value="([^"]*)"/.exec(el.innerHTML);
      return m ? m[1] : "";
    },
    set(v) { own = String(v); },
  });
  return el;
}

function bootManage({ posts, models } = {}) {
  const els = new Map();
  const getEl = sel => {
    if (!els.has(sel)) els.set(sel, makeEl(sel));
    return els.get(sel);
  };
  const docListeners = {};
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  const sent = [];                                       // every POST's [path, body]
  const ctx = {
    console, Date, encodeURIComponent,
    setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
    fetch: async (_url, opts = {}) => {
      const body = opts.body ? JSON.parse(opts.body) : {};
      if (opts.method !== "POST") {
        if (_url === "api/manage/catalog")
          return ok({ packs: [{ repo: "jesdga/Q-Basalt", file: "Q-NVFP4.basalt", files: [{ name: "Q-NVFP4.basalt", size: 5, sha256: "0" }],
            bytes: 5, quant: "NVFP4", official: true, model: "Q", model_id: "Q", max_context: 4096, input: [], guide: "",
            part_count: 1, installed: true, path: "/m/Q-NVFP4.basalt", alias: null },
            { repo: "", file: "Converted-2-Mini-NVFP4-MX8.basalt", files: [{ name: "Converted-2-Mini-NVFP4-MX8.basalt", size: 9, sha256: "" }],
            bytes: 9, quant: "NVFP4", official: false, model: "", model_id: "", max_context: null, input: [], guide: "",
            part_count: 1, local: true, installed: true, path: "/m/Converted-2-Mini-NVFP4-MX8.basalt", alias: "caveling" }], read_at: 0, owners: ["jesdga"] });
        if (_url === "api/manage/pull/status") return ok({ job: null });
        if (_url.startsWith("api/manage/probe"))
          return ok({ modes: { peer: { ok: false, reason: "gpu-mode peer: this model does not run it" },
                                split: { ok: true, reason: null } },
                      kv_supported: ["fp8", "int8"], kv_default: "fp8", spec_default: 4, max_context: 32768,
                      arch: "mistral5" });
        if (_url === "api/manage/config")
          return ok({ config: { version: 2, server: {}, engine: {}, models: [{ alias: "m1", model: "models/m1.basalt", "gpu-mode": "peer", kv: "fp8", vision: "dynamic" }] },
                      path: "/m/basalt_config.json",
                      options: { entry: [{ key: "alias", type: "", choices: null, default: "", action: null },
                                         { key: "temperature", type: "sampling", choices: null, default: "", action: null }],
                                 engine: [{ key: "kv", type: "", choices: ["fp8", "int8"], default: "fp8", action: null },
                                          { key: "max-context", type: "count", choices: null, default: null, action: null }],
                                 server: [{ key: "port", type: "int", choices: null, default: 8080, action: null }] } });
      }
      sent.push([_url, body]);
      if (_url === "api/manage/restart") return { ok: false, status: 409, json: async () => ({ error: { message: "a request is running or a model is loading; try again when it is done" } }) };
      if (_url === "api/manage/delete" && !body.confirm) return ok({ file: body.file, files: [body.file], bytes: 5, alias: null, totals: null });
      if (_url === "api/manage/delete") return ok({ status: "deleted", file: body.file, alias: null, files: [body.file], bytes: 5, changed: [] });
      return ok({ status: "ok" });
    },
    BTLock: { key: () => "k", show() {}, hide() {} },
    BTBar: { snapshot: () => ({ models: models || [{ id: "m1", status: { value: "loaded" }, basalt: {}, context_length: 8192 }] }),
             control() {} },
    BTI18N: {
      onChange() {}, apply() {},
      t: (key, params) => {
        let s = en.strings[key] || key;
        if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (params[k] != null ? params[k] : m));
        return s;
      },
      stateLabel: s => s, num: v => v.toLocaleString("en-US"), tag: "en-US", lang: "en",
    },
    document: {
      body: { append() {} },
      querySelector: getEl,
      querySelectorAll: () => [],
      createElement: () => makeEl(""),
      addEventListener(type, fn) { (docListeners[type] ||= []).push(fn); },
      removeEventListener() {},
    },
  };
  const source = web("manage.js")
    .replace("return { start, stop, unlocked, state };", `
    globalThis.mgr = { drawCatalog, deleteCard, drawSettings, setDeleting: d => { deleting = d; }, deleting: () => deleting, setCaps: (a, c) => { caps[a] = c; }, setPending: c => { pending = c; } };
    return { start, stop, unlocked, state };`);
  vm.runInNewContext(source, ctx);
  const view = ctx.BTViews.manage;
  const click = dataset => {
    const btn = { dataset, closest: sel => (sel.startsWith("[data-do],[data-t],[data-ddopen],[data-ddpick],[data-ddpickadd]") ? btn : null) };
    for (const fn of [...(docListeners.click || [])]) fn({ target: btn });
  };
  const settle = () => new Promise(resolve => setImmediate(resolve));
  return { ctx, view, getEl, click, settle, sent };
}

const ok = body => ({ ok: true, status: 200, json: async () => body });

async function main() {
  // ---- a card whose plan has not arrived yet renders without throwing (it used to, and the delete never went out)
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.ctx.mgr.setDeleting({ file: "Q-NVFP4.basalt", step: 1, plan: null });
    t.ctx.mgr.drawCatalog();                               // the regression: this threw on the null plan
    assert.ok(t.getEl("#mgr-catalog").innerHTML.includes("Q-NVFP4.basalt"), "the waiting card names the pack");
    assert.ok(!t.getEl("#mgr-catalog").innerHTML.includes("data-do=\"del-yes\""), "no confirm while the plan is missing");
  }

  // ---- the whole walk over the real click handlers: ask, second ask, confirm
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    const row = t.getEl("#mgr-catalog").innerHTML;
    assert.ok(row.includes('data-do="del"'), "an installed pack offers Delete");
    assert.ok(row.includes(">NVFP4<"), "the pack's quant is shown on its row");
    assert.ok(row.includes("On this machine"), "local-only packs get their own section");
    assert.ok(row.includes("Converted-2-Mini-NVFP4-MX8"), "the local pack is listed by its name");
    assert.ok(row.indexOf("On this machine") > row.indexOf("jesdga"), "the local section follows the repos");
    t.click({ do: "del", file: "Q-NVFP4.basalt" });
    await t.settle(); await t.settle(); await t.settle();
    const card = t.getEl("#mgr-catalog").innerHTML;
    assert.ok(card.includes("data-do=\"del-yes\""), "the first ask offers the delete");
    assert.ok(card.includes("1 file(s)"), "the first ask says what goes");
    t.click({ do: "del-yes" });
    assert.ok(t.getEl("#mgr-catalog").innerHTML.includes("data-do=\"del-yes\""), "the second ask offers it again");
    assert.ok(t.getEl("#mgr-catalog").innerHTML.toLowerCase().includes("cannot be undone"), "the second ask warns");
    t.click({ do: "del-yes" });
    await t.settle(); await t.settle();
    const del = t.sent.find(([p, b]) => p === "api/manage/delete" && b.confirm);
    assert.ok(del, "the confirm went out");
    assert.equal(del[1].file, "Q-NVFP4.basalt");
    assert.ok(!t.ctx.mgr.deleting(), "the walk is done: the card is gone");
  }

  // ---- keeping at the first ask cancels without a request
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.click({ do: "del", file: "Q-NVFP4.basalt" });
    await t.settle(); await t.settle(); await t.settle();
    t.click({ do: "del-no" });
    await t.settle();
    assert.equal(t.ctx.mgr.deleting(), null, "keep clears the walk");
    assert.ok(!t.sent.some(([p, b]) => p === "api/manage/delete" && b.confirm), "keep deletes nothing");
  }

  // ---- Register on an unregistered on-disk pack shows its card (it used to render nothing at all)
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.click({ do: "reg", file: "Q-NVFP4.basalt" });
    await t.settle();
    const html = t.getEl("#mgr-catalog").innerHTML;
    assert.ok(html.includes('id="mgr-alias"'), "the register card is on the pane");
    assert.ok(html.indexOf('id="mgr-alias"') < html.indexOf(">Q-Basalt<"), "the card sits at the top, not below the list");
    t.click({ do: "dismiss" });
    assert.ok(!t.getEl("#mgr-catalog").innerHTML.includes('id="mgr-alias"'), "later clears the card");
  }

  // ---- adding a setting lands on the entry itself (it used to drift into a stray sub-object and vanish)
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    // a real browser parses the pane's markup, so the drawn select's options exist; the stub needs them by hand
    t.getEl("#mgr-add-models-0").innerHTML = '<option value="kv">kv</option><option value="max-context">max-context</option>';
    t.click({ do: "add-setting", sector: "models", path: "0" });
    await t.settle();
    await t.settle();
    const html = t.getEl("#mgr-settings").innerHTML;
    assert.ok(html.includes('data-key="models[0].kv"'), "the added setting is a row of its own");
    assert.ok(html.includes('value="fp8"'), "it starts at the flag table's default");
    assert.ok(!html.includes('data-key="models[0].0"'), "no stray sub-object takes the key");
  }

  // ---- removing a setting drops the key from the entry (the alias keeps its place)
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.getEl("#mgr-add-models-0").innerHTML = '<option value="kv">kv</option>';
    t.click({ do: "add-setting", sector: "models", path: "0" });
    await t.settle();
    assert.ok(t.getEl("#mgr-settings").innerHTML.includes('data-key="models[0].kv"'), "kv is on the entry");
    t.click({ do: "rm-setting", key: "models[0].kv" });
    await t.settle();
    assert.ok(!t.getEl("#mgr-settings").innerHTML.includes('data-key="models[0].kv"'), "the removed key is off the entry");
    assert.ok(t.getEl("#mgr-settings").innerHTML.includes('data-key="models[0].alias"'), "the alias stays");
  }

  // ---- the engine's probe turns gpu-mode into a select of the modes it accepted, with the refused one named
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.ctx.mgr.setCaps("m1", { modes: { peer: { ok: false, reason: "gpu-mode peer: this model does not run it" },
                                       split: { ok: true, reason: null } },
                              kv_supported: ["fp8", "int8"], kv_default: "fp8" });
    t.click({ do: "settings", t: "settings" });          // open the Settings tab: its rows draw from the caps
    await t.settle(); await t.settle();
    let html = t.getEl("#mgr-settings").innerHTML;
    assert.ok(html.includes('data-ddopen="models[0].gpu-mode"'), "the gpu-mode row is a dropdown");
    assert.ok(html.includes("this model does not run it"), "the refused current value keeps the engine's reason beside it");
    t.click({ ddopen: "models[0].gpu-mode" });          // open the list: the modes it accepted are the options
    await t.settle();
    html = t.getEl("#mgr-settings").innerHTML;
    assert.ok(html.includes("mgr-dd-list"), "the open list renders");
    assert.ok(html.includes(">split<"), "the accepted mode is an option");
    assert.ok(html.includes(">peer<"), "the refused current value stays visible");
    assert.ok(html.includes('data-ddopen="models[0].kv"'), "kv drawn as a dropdown too");
  }

  // ---- a failed model's own refusal is on its row, not behind a blanket word
  {
    const models = [{ id: "muse", status: { value: "failed", error: "gpu-mode peer: Muse-Glimmer-1.5-30B does not run it; it runs split" }, basalt: {}, context_length: 0 }];
    const t = bootManage({ models });
    t.view.start();
    await t.settle();
    const html = t.getEl("#mgr-installed").innerHTML;
    assert.ok(html.includes("it runs split"), "the refusal names the mode it wanted");
    assert.ok(html.includes("mgr-err"), "the refusal is marked as an error");
  }

  // ---- a pack whose modalities read text-only pins vision to off beside the note
  {
    const models = [{ id: "m1", status: { value: "loaded" }, basalt: {}, context_length: 8192,
                      architecture: { input_modalities: ["text"] } }];
    const t = bootManage({ models });
    t.view.start();
    await t.settle(); await t.settle();
    t.click({ do: "settings", t: "settings" });
    await t.settle(); await t.settle();
    let html = t.getEl("#mgr-settings").innerHTML;
    t.click({ ddopen: "models[0].vision" });             // open the list
    await t.settle(); await t.settle();
    html = t.getEl("#mgr-settings").innerHTML;
    const at = html.indexOf('data-ddopen="models[0].vision"');
    assert.ok(at >= 0, "the vision dropdown opened");
    const listHead = html.slice(at, at + 600);
    assert.ok(listHead.includes("mgr-dd-list"), "the open list renders");
    assert.ok(listHead.includes(">dynamic<") && listHead.includes(">off<"), "both settings are offered");
    assert.ok(html.includes("ships no vision"), "the note says the pack reads no images");
  }

  // ---- unregister: armed, then the entry-only post goes out
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.getEl("#mgr-catalog").innerHTML = "";      // drawCatalog shows its own buttons; drive them from here on
    t.click({ do: "unreg", alias: "m1" });
    await t.settle();
    t.click({ do: "unreg", alias: "m1" });
    await t.settle(); await t.settle();
    const un = t.sent.find(([p, b]) => p === "api/manage/delete" && b.unregister);
    assert.ok(un, "the unregister post goes out");
    assert.deepEqual(un[1], { alias: "m1", unregister: true, confirm: true });
  }

  // ---- the restart callout names the changes in words, not the server's config paths
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.ctx.mgr.setPending(["models[4] added (deepseek-v4-1-flash-1214-ud-iq1_m)", "models[4].alias", "models[4].gpu", "models[4].gpu-mode", "engine.prefill-cpu-share"]);
    t.ctx.mgr.drawSettings();
    const html = t.getEl("#mgr-settings").innerHTML;
    assert.ok(html.includes("added deepseek-v4-1-flash-1214-ud-iq1_m"), "the new entry reads as added, by name");
    assert.ok(html.includes("alias, gpu, gpu-mode"), "the entry's changed settings are grouped on one line");
    assert.ok(html.includes("engine: prefill-cpu-share"), "engine keys read as section: key");
    assert.ok(!html.includes("models[4]"), "no raw config index reaches the callout");
  }

  // ---- a restart the server refuses names the refusal inside the callout, beside its button
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    t.ctx.mgr.setPending(["models[0].kv"]);
    t.click({ do: "restart" });
    await t.settle(); await t.settle();
    const html = t.getEl("#mgr-settings").innerHTML;
    assert.ok(t.sent.some(([p]) => p === "api/manage/restart"), "the restart went out");
    assert.ok(html.includes("a request is running or a model is loading"), "the refusal is on the page");
    const at = html.indexOf("mgr-callout");
    assert.ok(at >= 0 && html.slice(at, at + 700).includes("a request is running"), "the refusal sits inside the callout, beside the button");
    assert.ok(html.includes("data-do=\"restart\""), "the button stays for the retry");
  }

  // ---- a delete the server refuses keeps the card and reads the refusal inside it (it used to vanish with the pane)
  {
    const t = bootManage();
    t.view.start();
    await t.settle(); await t.settle();
    const orig = t.ctx.fetch;
    t.ctx.fetch = async (url, opts = {}) => {
      if (url === "api/manage/delete" && opts.body && JSON.parse(opts.body).confirm)
        return { ok: false, status: 409, json: async () => ({ error: { message: "qwen4-35b-a3b is loaded or parked; unload it first, then delete" } }) };
      return orig(url, opts);
    };
    t.click({ do: "del", file: "Q-NVFP4.basalt" });
    await t.settle(); await t.settle(); await t.settle();
    t.click({ do: "del-yes" });
    await t.settle();
    t.click({ do: "del-yes" });
    await t.settle(); await t.settle(); await t.settle();
    const html = t.getEl("#mgr-catalog").innerHTML;
    assert.ok(html.includes("loaded or parked"), "the refusal reads inside the card");
    assert.ok(html.includes('data-do="del-yes"'), "the card stays for the retry");
    assert.ok(t.ctx.mgr.deleting(), "the walk is not silently dropped");
    t.ctx.fetch = orig;                                  // the condition clears: the retry goes out
    t.click({ do: "del-yes" });
    await t.settle(); await t.settle(); await t.settle();
    assert.ok(t.sent.some(([p, b]) => p === "api/manage/delete" && b.confirm), "the retry's confirm went out");
    assert.ok(!t.ctx.mgr.deleting(), "the walk completes once the server allows it");
  }

  console.log("Web manage view: passed");
}

main().catch(e => { console.error(e); process.exit(1); });
