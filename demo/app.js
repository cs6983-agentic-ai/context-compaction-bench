/* What the agent still remembers: replay of recorded episodes (data.js, built by build_data.py).
   Every view, re-fetch and fact mark comes from the study's own checks at build time. */
"use strict";

const DATA = window.DEMO_DATA;
const EPS = DATA ? DATA.episodes : [];
const POLICIES = ["L0", "L1", "L2", "L3", "L4"];
const POL = {
  L0: { name: "keep all", long: "L0 · keep all", how: "never compacts, so the model always sees the whole history (the control)" },
  L1: { name: "truncate", long: "L1 · truncate", how: "drops the oldest messages whole" },
  L2: { name: "hide outputs", long: "L2 · hide tool outputs", how: "replaces old tool outputs with “[output hidden]”, then truncates if that is not enough",
    prod: "Close to Anthropic’s context editing." },
  L3: { name: "summarize", long: "L3 · summarize", how: "has the model fold the oldest messages into a running summary",
    prod: "Close to the summary compaction Anthropic and OpenAI offer." },
  L4: { name: "hide + summarize", long: "L4 · hide + summarize", how: "keeps customer and agent text, and folds old tool outputs into a summary" },
};
const STATE_WORD = { dropped: "dropped", masked: "hidden", summarized: "summarized" };
const MARK = { dropped: "om.", masked: "hid.", summarized: "sum." };
const TERMINATION = {
  user_stop: "the customer ended the conversation",
  max_steps: "the agent hit the step limit",
  agent_stop: "the agent ended the conversation",
};
const DOMAIN = {
  airline: { party: "an airline", records: "profile and reservations" },
  retail: { party: "an online shop", records: "profile and orders" },
};
const DW = (DATA && DOMAIN[DATA.domain]) || { party: `a ${DATA ? DATA.domain : ""} service`, records: "account records" };
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = new Intl.NumberFormat("en-US");
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
  "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const word = (n) => n >= 0 && n < 20 ? WORDS[n] : n < 100 ? TENS[Math.floor(n / 10)] + (n % 10 ? "-" + WORDS[n % 10] : "") : String(n);
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
const nw = (t) => `<span class="nw">${t}</span>`;   // keeps "re-fetches" from breaking at its hyphen
const counted = (n, one, many = one + "s") => `${word(n)} ${nw(n === 1 ? one : many)}`;
const wbr = (html) => html.replace(/(=|, |\()(?![^<]*>)/g, "$1<wbr>")
  .replace(/(\d{4}-\d{2}-\d{2})(?![^<]*>)/g, '<span class="nw">$1</span>');   // a date never splits at its hyphens   // break IDs only at argument boundaries
/* outcome words: τ²'s reward here is the final-database match only, not the study's success */
const DB = { yes: "Database matched", no: "Database did not match", cellYes: "matched", cellNo: "no match" };
const dbWord = (e) => e.reward === 1 ? DB.yes : DB.no;
const ALL_COMM_FAIL = EPS.length > 0 && EPS.every((x) => x.communicate === 0);
const STOP_TOKEN = /^\s*###[A-Z_-]+###\s*$/;
const fmtArgs = (a) => (a && typeof a === "object")
  ? Object.entries(a).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v).replace(/,(?=["{[])/g, ", ")}`).join(", ")
  : String(a ?? "");
const shortArgs = (a) => Object.values(a || {}).filter((v) => typeof v !== "object").join(", ");

/* ---------------- facts: what each value is for ---------------- */
const ACTION = { update_reservation_flights: "upgrade", cancel_reservation: "cancel", book_reservation: "book",
  update_reservation_baggages: "bags", update_reservation_passengers: "passengers", send_certificate: "certificate",
  exchange_delivered_order_items: "exchange", return_delivered_order_items: "return", cancel_pending_order: "cancel",
  modify_pending_order_items: "modify", modify_pending_order_address: "address", modify_pending_order_payment: "payment" };
const ARGWORD = (a) => ({ reservation_id: "reservation", payment_id: "card to charge", payment_method_id: "payment", user_id: "customer",
  order_id: "order", item_ids: "item", new_item_ids: "new item",
  "flights[].flight_number": "flight", "flights[].date": "flight date", cabin: "cabin" }[a] || a.replace(/\[\]/g, "").split(".").pop().replace(/_/g, " "));
const GROUP = { both: "user", user: "user", tool: "tool", derived: "derived" };
const GROUP_HEAD = { user: "Said by the customer", tool: "Only in the database records", derived: "Computed from the records" };
const FACTS = (DATA && DATA.facts) || [];
const factRe = FACTS.length
  ? new RegExp("(" + FACTS.map((f) => String(f.value)).sort((a, b) => b.length - a.length)
      .map((v) => v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "g")
  : null;
const withFacts = (text) => { const t = esc(text); return factRe ? t.replace(factRe, '<mark class="fact">$1</mark>') : t; };

/* ---------------- marks (drawn, one stroke weight) ---------------- */
const svgMark = (inner, title) => `<svg class="mk-svg" width="18" height="18" viewBox="0 0 18 18" role="img" aria-label="${esc(title)}"><title>${esc(title)}</title>${inner}</svg>`;
const DOT = '<circle cx="9" cy="9" r="5.5" class="m-ink"/>';
const STRUCK = '<circle cx="9" cy="9" r="5.5" class="m-pen-ring"/><line x1="4" y1="14" x2="14" y2="4" class="m-pen-line"/>';
const HOLLOW = '<circle cx="9" cy="9" r="5.5" class="m-ring"/>';
const DASH = '<line x1="5" y1="9" x2="13" y2="9" class="m-dash"/>';
const factMark = (v) => v === null ? svgMark(DASH, "no reply yet") : v ? svgMark(DOT, "in view") : svgMark(STRUCK, "out of view");
const writeMark = (label, what) => {
  const shape = label === "correct" ? DOT : label === "wrong-argument" ? STRUCK : label === "missing" ? HOLLOW : DASH;
  return svgMark(shape, `${what}: ${label || "unknown"}`);
};
const goldName = (g) => `${ACTION[g.name] || g.name.replace(/_/g, " ")} ${shortArgs(g.args).split(", ")[0] || ""}`.trim();

/* ---------------- state ---------------- */
const inRun = (run) => EPS.filter((e) => e.run === run);
const rsFor = (run, p) => [...new Set(inRun(run).filter((e) => e.policy === p).map((e) => e.r))].sort((a, b) => (a ?? 0) - (b ?? 0));
const find = (run, p, r) => inRun(run).find((e) => e.policy === p && (p === "L0" || e.r === r));
const S = { run: DATA ? DATA.runs[0] : null, policy: "L1", r: 0.3, pos: 0, timer: null, prev: new Map(), prevFacts: null,
  prevKey: "", open: new Set(), unfold: new Set(), noScroll: false, keepScroll: false, instant: false, allConds: false };
let foldTimer = null;

function normalize(wantP, wantR) {
  const avail = POLICIES.filter((p) => inRun(S.run).some((e) => e.policy === p));
  S.policy = avail.includes(wantP) ? wantP : (avail.find((p) => p !== "L0") || avail[0]);
  const rs = rsFor(S.run, S.policy);
  S.r = S.policy === "L0" ? null : (rs.includes(wantR) ? wantR : (rs.includes(0.3) ? 0.3 : rs[0]));
}
const cur = () => find(S.run, S.policy, S.r);
const firstPos = (e) => e.greeting + 1;
function currentCall(e, pos = S.pos) { let c = null; for (const x of e.calls) if (x.at <= pos - 1) c = x; return c; }
function lineState(e, c, i) {
  if (!c || i >= c.at) return "kept";
  const v = c.view.find((x) => x.i === i);
  if (v) return v.shown !== undefined ? "masked" : "kept";
  return c.lost[i] || "dropped";
}
function stop() {
  if (S.timer) { clearInterval(S.timer); S.timer = null; }
  const b = $('[data-action="auto"]'); if (b) { b.setAttribute("aria-pressed", "false"); b.textContent = "Play"; }
}
function open(run, p, r, pos) {
  stop(); if (run) S.run = run; normalize(p, r); S.instant = true;
  S.open.clear(); S.unfold.clear();
  const e = cur(); S.pos = pos ?? (e ? firstPos(e) : 0); render(true);
}
function events(e) {
  const out = new Set();
  e.calls.forEach((c) => { if (c.compaction) out.add(c.at + 1); });
  e.messages.forEach((m, i) => (m.calls || []).forEach((t) => { if (t.repeat || t.write) out.add(i + 1); }));
  out.add(e.messages.length);
  return [...out].sort((a, b) => a - b);
}

/* keep keyboard focus across innerHTML re-renders: find the new node with the same data-* attributes */
function focusSig() {
  const a = document.activeElement;
  if (!a || a === document.body || !a.dataset || !Object.keys(a.dataset).length) return null;
  return a.tagName.toLowerCase() + Object.entries(a.dataset)
    .map(([k, v]) => `[data-${k.replace(/[A-Z]/g, (m) => "-" + m.toLowerCase())}="${CSS.escape(v)}"]`).join("");
}
function restoreFocus(sig) {
  if (!sig) return;
  const a = document.activeElement;
  if (a && a !== document.body && a.isConnected) return;
  const el = $(sig);
  if (el) el.focus({ preventScroll: true });
}

/* ---------------- rendering ---------------- */
function render(reset = false) {
  const e = cur();
  clearTimeout(foldTimer);
  if (!e) { $("#transcript").innerHTML = '<li class="line"><span></span><span class="body">No recorded episode for this choice. Pick another policy or run above.</span></li>'; return; }
  const sig = focusSig();
  if (reset || e.id !== S.prevKey) { S.prev = new Map(); S.prevFacts = null; S.prevKey = e.id; }
  const lo = firstPos(e), hi = e.messages.length;
  S.pos = Math.min(Math.max(S.pos, lo), hi);
  const c = currentCall(e);

  renderMast(e);
  const nar = $("#narration"), said = narrate(e, c);
  nar.setAttribute("aria-live", S.timer ? "off" : "polite");
  if (nar.innerHTML !== said) nar.innerHTML = said;
  $("#step-pos").innerHTML = `Message <b>${S.pos}</b> of ${hi}`;
  $('[data-action="back"]').disabled = S.pos <= lo;
  $('[data-action="next"]').disabled = S.pos >= hi;
  $('[data-action="event"]').disabled = S.pos >= hi;
  const pending = renderTranscript(e, c);
  renderSpine(e, c);
  renderGauge(e, c);
  renderFacts(e, c);
  renderEpitome(e, c);
  renderLedger(e);
  renderVerdict(e);
  renderWitnesses(e);
  restoreFocus(sig);

  if (!S.keepScroll) scrollToNewest(pending.length ? "bottom" : "top");
  S.keepScroll = false;
  S.instant = false;
  if (pending.length) {
    const n = $$(".line.in-fold").length;
    foldTimer = setTimeout(() => fold(pending), 600 + Math.min(n, 30) * 25 + 500);
  }
  writeHash();
}
function writeHash() {
  if (!$("#preface").hidden) return;   // a reload during the preface must open the preface again
  try {
    history.replaceState(null, "", `#${S.policy},${S.r ?? ""},${S.pos},${DATA.runs.indexOf(S.run)}`);
  } catch (_) { /* file:// in some browsers */ }
}

function renderMast(e) {
  $("#mast-task").textContent = `τ²-bench ${DATA.domain} task ${DATA.task}`;
  $("#sigla").innerHTML = POLICIES.map((p, k) => {
    const has = inRun(S.run).some((x) => x.policy === p);
    return `<button class="siglum" role="radio" aria-checked="${p === S.policy}" ${has ? "" : 'aria-disabled="true"'} tabindex="${p === S.policy ? 0 : -1}" data-p="${p}" title="${esc(POL[p].long)} (key ${k + 1})"><b>${p}</b> <span>${esc(POL[p].name)}</span></button>`;
  }).join("");
  const rs = S.policy === "L0" ? [] : [...new Set([0.3, 0.5, 0.7, ...rsFor(S.run, S.policy)])].sort((a, b) => a - b);
  $("#rs").innerHTML = rs.length
    ? `cut to <i>r</i> = ` + rs.map((r) => `<button role="radio" aria-checked="${r === S.r}" ${find(S.run, S.policy, r) ? "" : 'aria-disabled="true"'} tabindex="${r === S.r ? 0 : -1}" data-r="${r}" title="Cut target r = ${r} ([ and ])">${r}</button>`).join('<span class="sep" aria-hidden="true"> · </span>')
    : "never compacts";
  const sel = $("#run");
  if (sel.options.length !== DATA.runs.length) sel.innerHTML = DATA.runs.map((x) => `<option>${esc(x)}</option>`).join("");
  sel.value = S.run;
}

function speaker(e, m, i) {
  if (m.role === "user") return ["customer", ""];
  if (m.role === "tool") return ["database", m.error ? "returned an error" : ""];
  const calls = m.calls || [];
  if (i < e.preload) return ["agent", calls.length ? "looked up in advance" : ""];
  if (calls.some((t) => t.write)) return ["agent", "writes to the database"];
  if (calls.length) return ["agent", "looks something up"];
  return ["agent", ""];
}

/* the compaction (its message index) at which each line was first dropped */
function dropIndex(e, c) {
  const at = new Map();
  if (!c) return at;
  for (const k of e.calls) {
    if (!k.compaction || k.at > c.at) continue;
    for (const [i, st] of Object.entries(k.lost || {})) if (st === "dropped" && !at.has(+i)) at.set(+i, k.at);
  }
  return at;
}

function lineHTML(e, i, st, o = {}) {
  const m = e.messages[i];
  const [who, tag] = speaker(e, m, i);
  const cls = ["line", m.role, S.open.has(i) ? "full" : "", `st-${st}`, o.fresh ? "fresh" : "",
    i === S.pos - 1 ? "newest" : "", m.error ? "err" : "", o.fold ? "in-fold" : ""].filter(Boolean).join(" ");
  let body = "", notes = "";
  if (m.role === "tool") {
    const shown = m.brief || m.text;
    const more = st === "dropped" || !o.live ? "" : `<button class="expand" data-raw="${i}" aria-expanded="${S.open.has(i)}">${S.open.has(i) ? "less" : "more"}</button>`;
    body = `<div class="body"><span class="txt">${withFacts(shown)}</span>${more}${S.open.has(i) && m.brief ? `<span class="raw">${esc(m.text)}</span>` : ""}</div>`;
  } else if (m.text) {
    body = `<div class="body">${withFacts(m.text)}</div>`;
    if (m.role === "user" && STOP_TOKEN.test(m.text)) body += '<div class="gloss">The simulated customer’s end-of-conversation signal, not something a person would say.</div>';
  }
  for (const t of (m.calls || [])) {
    let argText = withFacts(fmtArgs(t.args));
    for (const u of (t.unsupported || [])) argText = argText.split(esc(String(u.value))).join(`<mark class="invented">${esc(String(u.value))}</mark>`);
    body += `<div class="call${t.write ? " write" : ""}"><span class="fn">${esc(t.name)}</span>(<wbr>${wbr(argText)})</div>`;
    if (t.unsupported && t.unsupported.length) {
      notes += `<div class="margin-note invented-note">Unsourced: ${t.unsupported.map((u) => `<code>${esc(String(u.value))}</code>`).join(", ")} appear${t.unsupported.length === 1 ? "s" : ""} nowhere earlier in the conversation.${truthLine(t)}</div>`;
    }
    if (t.repeat) {
      notes += `<div class="margin-note">Re-fetch: already read at §${t.prev}${t.prev_state ? `, but compaction ${STATE_WORD[t.prev_state]} that copy` : ", and that copy was still in view"}.</div>`;
    }
  }
  const stateTag = st !== "kept" ? `<span class="sr"> (${STATE_WORD[st]})</span>` : "";
  const mark = st !== "kept" ? `<span class="mk mk-${st}" title="${STATE_WORD[st]}" aria-hidden="true">${MARK[st]}</span>` : "";
  const strike = o.fresh && st === "dropped" ? `<span class="strike" style="--d:${o.delay.toFixed(3)}s"></span>` : "";
  return `<li class="${cls}" id="${o.idPrefix || "m"}${i}"${o.fold ? ` data-fold="${o.fold}"` : ""}><span class="no"><span class="n">${i}</span>${mark}</span>`
    + `<div class="main"><div class="who"><span class="sp">${who}</span>${tag ? `<span class="tag">${esc(tag)}</span>` : ""}${stateTag}</div>${body}</div>`
    + `${notes ? `<div class="notes">${notes}</div>` : ""}${strike}</li>`;
}

function cutHTML(e, i, k) {
  const parts = [k.dropped && `${k.dropped} dropped`, k.masked && `${k.masked} hidden`, k.summarized && `${k.summarized} summarized`].filter(Boolean).join(", ");
  return `<li class="cut" aria-label="Compaction"><b>Compaction</b> <span>The history reached <span class="tok">${nf.format(k.before)}</span> tokens, over the budget of ${nf.format(e.B)}, and was cut to <span class="tok">${nf.format(k.after)}</span>${parts ? ` (${parts} messages)` : ""} before the agent wrote §${i}.</span></li>`;
}

function lacunaHTML(a, b, at, key, openNow, hidden) {
  const n = b - a + 1;
  return `<li class="line lacuna${openNow ? " is-open" : ""}" data-lacuna="${key}"${hidden ? " hidden" : ""}><span class="no"><span class="n">${a}–${b}</span><span class="mk mk-dropped" aria-hidden="true">om.</span></span>`
    + `<div class="main"><p class="lac">${n} messages dropped at the compaction before §${at} <button class="expand" data-fold="${key}" aria-expanded="${openNow}">${openNow ? "fold" : "show"}</button></p></div></li>`;
}

function renderTranscript(e, c) {
  const comp = new Map(e.calls.filter((x) => x.compaction).map((x) => [x.at, x]));
  const dropAt = dropIndex(e, c);
  // pass 1: states, freshness, and the sequence of items
  const items = [];
  for (let i = 0; i < S.pos; i++) {
    if (comp.has(i)) items.push({ cut: i });
    const st = lineState(e, c, i);
    const was = S.prev.get(i);
    const fresh = was !== undefined && was !== st && st !== "kept";
    S.prev.set(i, st);
    items.push({ i, st, fresh, at: st === "dropped" ? (dropAt.get(i) ?? -1) : null });
  }
  // pass 2: runs of three or more lines dropped at the same compaction fold into one lacuna
  const out = [], pending = [];
  let freshIdx = 0, k = 0;
  while (k < items.length) {
    const it = items[k];
    if (it.cut !== undefined) { out.push(cutHTML(e, it.cut, comp.get(it.cut).compaction)); k++; continue; }
    let j = k;
    if (it.st === "dropped") while (j + 1 < items.length && items[j + 1].st === "dropped" && items[j + 1].at === it.at && items[j + 1].cut === undefined) j++;
    if (it.st === "dropped" && j - k + 1 >= 3) {
      const a = it.i, b = items[j].i, key = `${it.at}-${a}`;
      const run = items.slice(k, j + 1);
      const freshRun = run.some((x) => x.fresh) && !reduced;
      const openNow = S.unfold.has(key);
      if (openNow) {
        out.push(lacunaHTML(a, b, it.at, key, true, false));
        for (const x of run) out.push(lineHTML(e, x.i, x.st, { fresh: x.fresh && !reduced, delay: freshIdx++ * 0.025, live: true }));
      } else if (freshRun) {
        out.push(lacunaHTML(a, b, it.at, key, false, true));
        for (const x of run) out.push(lineHTML(e, x.i, x.st, { fresh: true, delay: freshIdx++ * 0.025, fold: key, live: true }));
        pending.push(key);
      } else {
        out.push(lacunaHTML(a, b, it.at, key, false, false));
      }
      k = j + 1; continue;
    }
    out.push(lineHTML(e, it.i, it.st, { fresh: it.fresh && !reduced, delay: freshIdx++ * 0.025, live: true }));
    k++;
  }
  $("#transcript").innerHTML = out.join("");
  return pending;
}

/* after the pen has struck a freshly dropped run, fold it into its lacuna line */
function fold(keys) {
  for (const key of keys) {
    $$(`.line.in-fold[data-fold="${key}"]`).forEach((el) => el.classList.add("folded"));
    const lac = $(`.lacuna[data-lacuna="${key}"]`); if (lac) { lac.hidden = false; lac.classList.add("arrive"); }
  }
  scrollToNewest("top", true);
}

/* put the newest line (and the compaction rule and lacuna just before it) right under the pinned cue */
function scrollToNewest(mode, smooth) {
  const newest = $("#m" + (S.pos - 1));
  if (!newest || S.noScroll) return;
  const prev = (el) => { let p = el.previousElementSibling; while (p && (p.hidden || p.classList.contains("folded"))) p = p.previousElementSibling; return p; };
  let anchor = newest, p = prev(newest);
  if (p && p.classList.contains("cut")) { anchor = p; p = prev(p); if (p && p.classList.contains("lacuna")) anchor = p; }
  const mast = $(".mast"), cue = $(".cue");
  const cover = (getComputedStyle(mast).position === "sticky" ? mast.offsetHeight : 0) + (getComputedStyle(cue).position === "sticky" ? cue.offsetHeight : 0);
  let y = anchor.getBoundingClientRect().top + scrollY - cover - 14;
  if (mode === "bottom") y = Math.min(y, newest.getBoundingClientRect().bottom + scrollY - innerHeight + 28);
  window.scrollTo({ top: Math.max(0, y), behavior: reduced || (S.instant && !smooth) ? "auto" : "smooth" });
}

function truthLine(t) {
  const tr = t.truth || [];
  if (!tr.length) return "";
  const out = tr.filter((x) => !x.in_view).map((x) => x.value), inn = tr.filter((x) => x.in_view).map((x) => x.value);
  if (out.length && !inn.length) return ` The task’s real ${out.length > 1 ? "values" : "value"}, ${out.map((v) => `<code>${esc(v)}</code>`).join(" and ")}, ${out.length > 1 ? "were" : "was"} out of the model’s view.`;
  if (inn.length && !out.length) return ` The task’s real ${inn.length > 1 ? "values" : "value"}, ${inn.map((v) => `<code>${esc(v)}</code>`).join(" and ")}, ${inn.length > 1 ? "were" : "was"} still in view.`;
  return "";
}

function renderSpine(e, c) {
  const n = e.messages.length, step = 13, top = 14, w = 64, x = 40;
  const h = top * 2 + (n - 1) * step;
  const comp = e.calls.filter((k) => k.compaction).map((k) => k.at);
  let s = `<svg viewBox="0 0 ${w} ${h}" height="${h}" role="presentation">`;
  s += `<line class="rail" x1="${x}" y1="${top}" x2="${x}" y2="${top + (n - 1) * step}"/>`;
  for (const at of comp) { const y = top + (at - 0.5) * step; s += `<path class="knot" d="M${x - 15} ${y} H${x + 15}"/><rect class="knot-d" x="${x - 4}" y="${y - 4}" width="8" height="8" transform="rotate(45 ${x} ${y})"/>`; }
  for (let i = 0; i < n; i++) {
    const y = top + i * step, shown = i < S.pos, st = shown ? lineState(e, c, i) : "future";
    let bead;
    if (st === "future") bead = `<circle class="bead b-future" cx="${x}" cy="${y}" r="2.5"/>`;
    else if (st === "kept") bead = `<circle class="bead b-kept" cx="${x}" cy="${y}" r="4.5"/>`;
    else if (st === "masked") bead = `<circle class="bead b-masked" cx="${x}" cy="${y}" r="4.5"/>`;
    else if (st === "summarized") bead = `<circle class="bead b-sum" cx="${x}" cy="${y}" r="5"/><circle class="b-sum-in" cx="${x}" cy="${y}" r="2.4"/>`;
    else bead = `<circle class="bead b-drop" cx="${x}" cy="${y}" r="4.5"/><line class="b-drop-l" x1="${x - 4}" y1="${y + 4}" x2="${x + 4}" y2="${y - 4}"/>`;
    const label = i % 10 === 0 ? `<text x="${x - 12}" y="${y + 4}" text-anchor="end">${i}</text>` : "";
    const flag = i === S.pos - 1 ? `<path class="flag" d="M${x + 9} ${y} l9 -6 v12 z"/>` : "";
    s += i < e.greeting
      ? `<g class="lk-pre"><title>Message ${i}, looked up in advance</title>${label}${bead}</g>`
      : `<g class="lk" tabindex="${i === S.pos - 1 ? 0 : -1}" data-go="${i + 1}" role="link" aria-label="Go to message ${i}">${label}<rect x="0" y="${y - step / 2}" width="${w}" height="${step}" fill="transparent"/>${bead}${flag}</g>`;
  }
  const sp = $("#spine");
  sp.innerHTML = s + "</svg>";
  // keep the current position in sight on long episodes
  const fy = top + (S.pos - 1) * step + 24;
  if (sp.scrollHeight > sp.clientHeight) sp.scrollTop = Math.max(0, fy - sp.clientHeight / 2);
}

function renderGauge(e, c) {
  const g = $("#gauge");
  if (!c) { g.innerHTML = `<p>The agent has not replied yet. Its view holds the ${plural(e.preload_lookups, "lookup")} made in advance and the greeting.</p>`; return; }
  const before = c.compaction ? c.compaction.before : null;
  const seen = (c.view_tokens || 0) + (c.summary_tokens || 0);
  const max = Math.max(e.B * 1.18, before || 0, seen);
  const pct = (v) => `${Math.min(100, (100 * v) / max).toFixed(2)}%`;
  const near = (v) => (100 * v) / max > 70 ? " end" : "";   // keep the label inside the bar's box
  // budget label above the bar, cut target below it, so the two never collide
  const ticks = e.policy === "L0"
    ? `<span class="tick${near(e.B)}" style="left:${pct(e.B)}"><span>budget (not applied)</span></span>`
    : `<span class="tick${near(e.B)}" style="left:${pct(e.B)}"><span>budget</span></span><span class="tick target${near(e.target)}" style="left:${pct(e.target)}"><span>cut target</span></span>`;
  const ghost = before ? `<span class="ghost" style="width:${pct(before)}"></span>` : "";
  let txt = `The model’s latest reply (§${c.at}) was written from <b>${nf.format(seen)}</b> tokens of history${c.summary !== null ? ", including its summary" : ""}.`;
  if (before) txt += ` Before compaction it was <b>${nf.format(before)}</b>.`;
  else if (e.policy === "L0") txt += " L0 never compacts, so the history only grows.";
  else txt += ` Compaction fires above <b>${nf.format(e.B)}</b> and cuts to <b>${nf.format(e.target)}</b>.`;
  g.innerHTML = `<div class="bar">${ghost}<span class="fill" style="width:${pct(seen)}"></span>${ticks}</div><p>${txt}</p>`;
}

function renderFacts(e, c) {
  const now = c ? c.facts : null;
  const groups = {};
  FACTS.forEach((f, k) => { const g = GROUP[f.source] || "derived"; (groups[g] = groups[g] || []).push(k); });
  $("#facts").innerHTML = ["user", "tool", "derived"].filter((g) => groups[g]).map((g) =>
    `<tbody><tr class="grp"><th colspan="2" scope="colgroup">${GROUP_HEAD[g]}</th></tr>` + groups[g].map((k) => {
      const f = FACTS[k], v = now ? now[k] : null;
      const flip = S.prevFacts && now && S.prevFacts[k] !== now[k];
      return `<tr class="${v === 0 ? "lost" : ""}${flip ? " flip" : ""}"><td class="mk">${factMark(v)}</td>`
        + `<td><span class="val">${esc(f.value)}</span> <span class="for">${esc(ACTION[f.tool] || f.tool.replace(/_/g, " "))}, ${esc(ARGWORD(f.arg))}</span></td></tr>`;
    }).join("") + "</tbody>").join("");
  S.prevFacts = now;
}

function renderEpitome(e, c) {
  const has = c && c.summary !== null;
  $("#epitome-block").hidden = !has;
  if (!has) return;
  const el = $("#epitome");
  el.innerHTML = withFacts(e.summaries[c.summary]);
  // show a whole number of lines; fade the edge while more is below
  const lh = parseFloat(getComputedStyle(el).lineHeight) || 24;
  const lines = Math.max(6, Math.floor((innerHeight * 0.42 - 24) / lh));
  el.style.maxHeight = `${lines * lh + 24}px`;
  fadeEpitome();
}
function fadeEpitome() {
  const el = $("#epitome");
  el.classList.toggle("more-below", el.scrollHeight - el.scrollTop - el.clientHeight > 2);
}

function renderLedger(e) {
  const rows = new Map();
  let reads = 0, reps = 0;
  for (let i = 0; i < S.pos; i++) for (const t of (e.messages[i].calls || [])) {
    if (t.write) continue;
    reads++; if (t.repeat) reps++;
    const k = t.name + "|" + JSON.stringify(t.args);
    const r = rows.get(k) || { t, n: 0, rep: false };
    r.n++; r.rep = r.rep || !!t.repeat; rows.set(k, r);
  }
  const items = [...rows.values()].filter((r) => r.rep);
  const count = reads
    ? `${cap(counted(reads, "lookup"))}, ${reps ? `${word(reps)} of them ${nw(reps === 1 ? "a re-fetch" : "re-fetches")}` : `no ${nw("re-fetches")} yet`}.`
    : "No lookups yet.";
  $("#ledger").innerHTML = `<p class="count">${count}</p>` + (items.length
    ? `<ul>${items.map((r) => `<li><span class="what">${esc(r.t.name)}(${esc(shortArgs(r.t.args))})</span><span class="n">×${r.n}</span></li>`).join("")}</ul>`
    : "");
}

function renderVerdict(e) {
  const done = S.pos >= e.messages.length;
  $("#verdict-block").hidden = !done;
  if (!done) return;
  const gold = (DATA.gold || []).map((g, k) => `<li>${writeMark(e.labels[k], goldName(g))}<span><code>${esc(g.name)}(<wbr>${wbr(esc(shortArgs(g.args)))})</code> <i>${esc(e.labels[k] || "unknown")}</i></span></li>`).join("");
  $("#verdict").innerHTML = `<span class="res ${e.reward === 1 ? "pass" : "fail"}">${dbWord(e)}</span>`
    + `<p>It ended because ${esc(TERMINATION[e.termination] || e.termination)}. ${refetchSentence(e)}</p>`
    + `<p class="v-note">${successLine(e)}</p>`
    + `<ul class="golds">${gold}</ul>`
    + `${e.invented || e.extra_writes || e.error_writes ? `<ul class="extras">${e.invented ? `<li class="inv"><b>${cap(counted(e.invented, "unsourced value"))}</b> written to the database (appearing nowhere earlier in the conversation)</li>` : ""}${e.extra_writes ? `<li>${cap(counted(e.extra_writes, "extra write"))} the task did not ask for</li>` : ""}${e.error_writes ? `<li>${cap(counted(e.error_writes, "write"))} rejected by the database</li>` : ""}</ul>` : ""}`;
}

/* the study's own measure (PREREG §3): success = database match × communication check,
   both computed per episode at build time by the harness's measures.task_success */
function successLine(e) {
  if (e.communicate === undefined) return "";
  const comm = e.communicate ? "passed here" : `failed here${ALL_COMM_FAIL ? " and in every recording on this page" : ""}`;
  const what = (DATA.communicate_info || []).length ? ` (telling the customer an expected ${DATA.communicate_info.every((v) => /^[\d.,]+$/.test(v)) ? "figure" : "value"})` : "";
  return `The study counts a success only when the communication check${what} also passes; it ${comm}.`;
}

function refetchSentence(e) {
  const n = e.repeats, h = e.repeats_hidden;
  if (!n) return `No ${nw("re-fetches")}.`;
  const what = cap(counted(n, "re-fetch", "re-fetches"));
  if (!h) return `${what}; each earlier copy was still in view.`;
  if (h === n) return `${what}; ${n === 1 ? "compaction had removed the earlier copy" : "every time, compaction had removed the earlier copy"}.`;
  return `${what}; compaction had removed the earlier copy in ${word(h)} of them.`;
}

const tally = (xs) => ({ n: xs.length, db: xs.filter((x) => x.reward === 1).length, ok: xs.filter((x) => x.success === 1).length, rep: xs.reduce((s, x) => s + (x.repeats || 0), 0) });
function totCell(xs, what) {
  const k = tally(xs);
  return `<td class="w-tot" title="${esc(what)}, task ${esc(DATA.task)}: database matched ${k.db} of ${k.n}, study success ${k.ok} of ${k.n}, ${k.rep} re-fetches"><span class="w-tgrid"><span>${k.db}/${k.n}</span><span>${k.ok}/${k.n}</span><span class="w-n">${k.rep}</span></span></td>`;
}
function renderWitnesses(e) {
  const conds = [];
  for (const p of POLICIES) [...new Set(EPS.filter((x) => x.policy === p).map((x) => x.r))].sort((a, b) => (a ?? 0) - (b ?? 0)).forEach((r) => conds.push([p, r]));
  const isCur = ([p, r]) => p === S.policy && (p === "L0" || r === S.r);
  const shown = S.allConds ? conds : conds.filter(isCur);
  const tg = $("#w-toggle");
  tg.setAttribute("aria-expanded", String(S.allConds));
  tg.textContent = S.allConds ? "Show only this condition" : `Show all ${word(conds.length)} conditions`;
  const sub = '<span class="w-res">database</span><span class="w-n">re-fetches</span><span class="w-marks">writes</span><span class="w-note">notes</span>';
  const runW = `${(99 / DATA.runs.length).toFixed(1)}%`;   // the runs share the width evenly, whichever rows are shown
  let t = `<thead><tr><th scope="col" class="w-cond">Condition</th>${DATA.runs.map((r) => `<th scope="col" class="w-run" style="width:${runW}"><span class="w-runname">${esc(r)}</span><span class="w-grid w-sub">${sub}</span></th>`).join("")}`
    + `<th scope="col" class="w-tot"><span class="w-runname">Total <i class="w-only">task ${esc(DATA.task)} only</i></span><span class="w-tgrid w-sub"><span>database</span><span>success</span><span class="w-n">re-fetches</span></span></th></tr></thead><tbody>`;
  let lastP = null;
  for (const [p, r] of shown) {
    const first = p !== lastP; lastP = p;
    t += `<tr class="${first ? "first" : ""}${isCur([p, r]) ? " cur" : ""}"><th scope="row" class="w-cond">${first || !S.allConds ? `<b>${p}</b> ${esc(POL[p].name)}` : `<span class="sr">${p} ${esc(POL[p].name)}</span>`}`
      + `<span class="w-r">${p === "L0" ? "" : `<i>r</i> = ${r}`}</span></th>`;
    for (const run of DATA.runs) {
      const x = find(run, p, r);
      if (!x) { t += '<td class="none">not recorded</td>'; continue; }
      const notes = [x.termination === "max_steps" ? "step limit" : x.termination === "user_stop" ? "" : (TERMINATION[x.termination] || x.termination),
        x.extra_writes ? `${x.extra_writes} extra write${x.extra_writes > 1 ? "s" : ""}` : "",
        x.invented ? `<b class="inv">${x.invented} unsourced</b>` : "",
        x.error_writes ? `${x.error_writes} rejected` : ""].filter(Boolean).join(", ");
      const marks = (DATA.gold || []).map((g, k) => writeMark(x.labels[k], goldName(g))).join("");
      t += `<td class="cell${x === e ? " sel" : ""}"><button class="cell-btn" data-run="${esc(run)}" data-p="${p}" data-r="${r ?? ""}"${x === e ? ' aria-current="true"' : ""} title="${esc(POL[p].long)}${p === "L0" ? "" : `, r = ${r}`}, ${esc(run)}: ${dbWord(x).toLowerCase()}, ${x.agent_calls} replies. Open this run.">`
        + `<span class="w-grid"><span class="w-res res ${x.reward === 1 ? "pass" : "fail"}">${x.reward === 1 ? DB.cellYes : DB.cellNo}</span><span class="w-n">${x.repeats}</span><span class="w-marks">${marks}</span><span class="w-note">${notes}</span></span></button></td>`;
    }
    t += totCell(EPS.filter((x) => x.policy === p && (p === "L0" || x.r === r)), `${POL[p].long}${p === "L0" ? "" : `, r = ${r}`}, all runs`) + "</tr>";
  }
  // the bottom row always totals every condition, whichever rows are shown
  t += `</tbody><tfoot><tr><th scope="row" class="w-cond"><b>Total</b><span class="w-r">all ${word(conds.length)} conditions, task ${esc(DATA.task)} only</span></th>`;
  for (const run of DATA.runs) {
    const k = tally(inRun(run));
    t += `<td class="w-foot" title="${esc(run)}, all conditions: database matched ${k.db} of ${k.n}, study success ${k.ok} of ${k.n}, ${k.rep} re-fetches"><span class="w-grid"><span class="w-res">${k.db}/${k.n}</span><span class="w-n">${k.rep}</span><span class="w-fs">success ${k.ok}/${k.n}</span></span></td>`;
  }
  $("#witness-table").innerHTML = t + totCell(EPS, "All runs and conditions") + "</tr></tfoot>";
}

function narrate(e, c) {
  const i = S.pos - 1, m = e.messages[i];
  const lost = c ? c.facts.filter((v) => !v).length : 0;
  if (S.pos === firstPos(e))
    return `Before the customer says anything, the agent already has the customer’s ${DW.records}, looked up for it in advance (§0–§${e.preload - 2}). <b>Every value the correct actions need is now in the model’s view.</b>`;
  const parts = [];
  if (c && c.at === i && c.compaction) {
    parts.push(`<b class="pen">Compaction.</b> The history reached ${nf.format(c.compaction.before)} tokens. ${POL[e.policy].long} cut it to ${nf.format(c.compaction.after)} (it ${POL[e.policy].how}).`);
    parts.push(lost ? `<b>${cap(word(lost))} of the ${word(FACTS.length)} values the correct actions need ${lost === 1 ? "is" : "are"} now out of the model’s view.</b>` : `All ${word(FACTS.length)} values the correct actions need are still somewhere in view.`);
  }
  const rep = (m.calls || []).find((t) => t.repeat);
  if (rep) parts.push(`<b class="pen">Re-fetch.</b> The agent asks for <code>${esc(fmtArgs(rep.args))}</code> again. It already had it at §${rep.prev}${rep.prev_state ? `, but compaction ${STATE_WORD[rep.prev_state]} that copy` : ", and that copy was still in view"}.`);
  const inv = (m.calls || []).find((t) => t.unsupported && t.unsupported.length);
  if (inv) parts.push(`<b class="pen">Unsourced value.</b> The agent writes <code>${esc(inv.name)}</code> with ${inv.unsupported.map((u) => `<code>${esc(String(u.value))}</code>`).join(" and ")}, which appear${inv.unsupported.length === 1 ? "s" : ""} nowhere earlier in the conversation.${truthLine(inv)}`);
  const wr = inv ? null : (m.calls || []).find((t) => t.write);
  if (wr) parts.push(`<b>Write.</b> The agent calls <code>${esc(wr.name)}</code>${lost ? ` with ${word(lost)} needed value${lost > 1 ? "s" : ""} out of view` : ""}.`);
  if (S.pos >= e.messages.length) {
    parts.push(`<b>${dbWord(e)}.</b> It ended because ${esc(TERMINATION[e.termination] || e.termination)}, after ${counted(e.repeats, "re-fetch", "re-fetches")}. Compare this run with the other copies in the table below.`);
  }
  if (parts.length) return parts.join(" ");
  if (e.policy === "L0") return "L0 never compacts, so the model sees the whole history. It is the control.";
  if (!e.calls.some((k) => k.compaction && k.at <= i)) return `Still under the ${nf.format(e.B)}-token budget, so nothing has been cut.`;
  const full = c.view.filter((v) => v.i !== undefined && v.shown === undefined).length;
  const hid = c.view.filter((v) => v.i !== undefined && v.shown !== undefined).length;
  const present = new Set(); for (let j = 0; j < c.at; j++) present.add(lineState(e, c, j));
  const marks = ["dropped", "masked", "summarized"].filter((s) => present.has(s)).map((s) => `<i>${MARK[s]}</i>`);
  return `Since the last compaction, the model’s view holds ${full} of the ${c.at} earlier messages in full${hid ? `, ${hid} more only as “[output hidden]”` : ""}${c.summary !== null ? ", and its own summary of the rest" : ""}.`
    + (marks.length ? ` Lines marked ${marks.join(" or ")} are ones it can no longer read.` : "");
}

/* ---------------- preface ---------------- */
let page = 0;
function renderPreface() {
  const pages = $$(".pf-page");
  const names = ["Title", "The task", "Five policies", "How to read"];
  $(".pf-tabs").innerHTML = names.map((n, k) => `<button data-page="${k}" aria-current="${k === page ? "page" : "false"}">${n}</button>`).join("");
  pages.forEach((p, k) => { p.hidden = k !== page; });
  $('[data-action="pf-next"]').textContent = page === pages.length - 1 ? "Open the transcript" : "Next";
}
function buildPreface() {
  $$('[data-bind="task"]').forEach((el) => { el.textContent = DATA.task; });
  $$('[data-bind="domain"]').forEach((el) => { el.textContent = DATA.domain; });
  $$('[data-bind="party"]').forEach((el) => { el.textContent = DW.party; });
  $("#pf-scenario").innerHTML = String(DATA.scenario || "").split(/\n\s*\n|\n/).filter((s) => s.trim()).map((s) => `<p>${esc(s.trim())}</p>`).join("");
  $("#pf-gold").innerHTML = (DATA.gold || []).map((g) => `<li><span class="fn">${esc(g.name)}</span>(<wbr>${wbr(withFacts(fmtArgs(g.args)))})</li>`).join("");
  const said = FACTS.filter((f) => GROUP[f.source] === "user").length, rec = FACTS.filter((f) => GROUP[f.source] === "tool").length;
  $("#pf-catch").innerHTML = rec
    ? `Of the ${FACTS.length} values these writes need, the customer says ${said ? said : "none"}. ${said ? `The other ${rec}` : "All of them"} appear only in the database records looked up for the agent at the start, and those records are the first thing compaction removes.`
    : "";
  $("#pf-policies").innerHTML = POLICIES.map((p) => `<div class="pol"><div class="name"><b>${p}</b> <span>${esc(POL[p].name)}</span></div><div class="pol-fig">${policySvg(p)}<p>${esc(POL[p].how[0].toUpperCase() + POL[p].how.slice(1))}.${POL[p].prod ? ` <i>${esc(POL[p].prod)}</i>` : ""}</p></div></div>`).join("");
  buildSpecimen();
  buildLegend();
  const keys = [[["Right", "Space"], "next message"], [["Left"], "previous message"], [["Shift", "+", "Right"], "next event (compaction, re-fetch, write)"], [["Shift", "+", "Left"], "previous event"],
    [["1", "–", "5"], "policy L0 to L4"], [["[", "]"], "cut target r"], [["R"], "switch recorded run"], [["A"], "play or pause"],
    [["Home", "End"], "start or end of the run"], [["P"], "preface"], [["?"], "this list"], [["F"], "full screen"]];
  $("#help-keys").innerHTML = keys.map(([ks, d]) => `<dt>${ks.map((x) => x === "–" ? '<span class="to">to</span>' : x === "+" ? '<span class="to">+</span>' : `<kbd>${esc(x)}</kbd>`).join("")}</dt><dd>${esc(d)}</dd>`).join("");
  $("#col-runs").innerHTML = `Recorded runs: ${esc(DATA.runs.join("; "))}. Each policy has its own recorded conversation. ${divergence()}`;
}

/* where the recorded conversations actually part, measured on the data (no claim the data does not hold) */
const opening = (e) => e.messages[e.greeting + 1];
const sameMsg = (a, b) => a && b && a.role === b.role && a.text === b.text && JSON.stringify(a.calls || []) === JSON.stringify(b.calls || []);
function partAt(a, b) { const n = Math.min(a.messages.length, b.messages.length); for (let i = 0; i < n; i++) if (!sameMsg(a.messages[i], b.messages[i])) return i; return n; }
const firstCut = (e) => { const k = e.calls.find((c) => c.compaction); return k ? k.at : Infinity; };
function divergence() {
  const pairs = [];
  let allSameOpening = DATA.runs.length > 0;
  for (const run of DATA.runs) {
    const es = inRun(run);
    if (new Set(es.map((e) => opening(e) && opening(e).text)).size !== 1) allSameOpening = false;
    for (let a = 0; a < es.length; a++) for (let b = a + 1; b < es.length; b++) pairs.push([es[a], es[b]]);
  }
  if (!allSameOpening || !pairs.length) return "";
  const at = pairs.map(([a, b]) => partAt(a, b));
  const early = pairs.some(([a, b], k) => at[k] < Math.min(firstCut(a), firstCut(b)));
  return `Within ${DATA.runs.length > 1 ? "each run" : "the run"}, all policies’ conversations match through the customer’s first message and part between §${Math.min(...at)} and §${Math.max(...at)}`
    + (early ? ", some before any compaction: neither model always replies the same way." : ".");
}

/* a real dropped-then-re-fetched passage, from the first recorded run that has one */
function buildSpecimen() {
  const box = $("#pf-specimen");
  const order = [...EPS].sort((a, b) => (DATA.runs.indexOf(a.run) - DATA.runs.indexOf(b.run)) || (POLICIES.indexOf(a.policy) - POLICIES.indexOf(b.policy)) || ((a.r ?? 0) - (b.r ?? 0)));
  for (const e of order) {
    for (let ri = 0; ri < e.messages.length; ri++) {
      const t = (e.messages[ri].calls || []).find((x) => x.repeat && x.prev_state === "dropped");
      if (!t) continue;
      const k = e.calls.find((c) => c.compaction && c.at <= ri && c.lost && c.lost[t.prev] === "dropped");
      if (!k || t.prev < 1) continue;
      const saved = S.pos; S.pos = -1;
      const html = lineHTML(e, t.prev - 1, "dropped", { fresh: true, delay: 0.7, idPrefix: "sp" })
        + lineHTML(e, t.prev, "dropped", { fresh: true, delay: 0.85, idPrefix: "sp" })
        + cutHTML(e, k.at, k.compaction)
        + lineHTML(e, ri, "kept", { idPrefix: "sp" });
      S.pos = saved;
      box.innerHTML = `<ol class="transcript specimen" aria-label="Excerpt from a recorded run">${html}</ol>`
        + `<p class="caption">From the recording: ${esc(POL[e.policy].long)}${e.policy === "L0" ? "" : `, <i>r</i> = ${e.r}`}, ${esc(e.run)}. Lines §${t.prev - 1} and §${t.prev} were dropped; at §${ri} the agent asks for the same record again.</p>`;
      return;
    }
  }
  box.hidden = true;
}

/* legend samples taken from the data, not invented */
function buildLegend() {
  const e = find(DATA.runs[0], "L1", 0.3) || EPS[0];
  let sample = "reservation";
  if (e) {
    const fact = FACTS.find((f) => GROUP[f.source] === "tool") || FACTS[0];
    const tool = e.messages.find((m, i) => i < e.preload && m.role === "tool" && fact && (m.brief || m.text).includes(String(fact.value)))
      || e.messages.find((m) => m.role === "tool");
    if (tool) { const s = tool.brief || tool.text; sample = s.length > 46 ? s.slice(0, 44).replace(/\s\S*$/, "") + " …" : s; }
  }
  $$(".lg-text").forEach((el) => { el.textContent = sample; });
  const fact = FACTS.find((f) => GROUP[f.source] === "tool") || FACTS[0];
  if (fact) $("#lg-fact").textContent = fact.value;
  let inv = null;
  for (const x of EPS) { for (const m of x.messages) { const t = (m.calls || []).find((c) => c.unsupported && c.unsupported.length); if (t) { inv = t.unsupported[0]; break; } } if (inv) break; }
  if (inv) $("#lg-inv").innerHTML = `${esc(inv.arg ? String(inv.arg).split(".").pop().replace(/\[\]/g, "") + "=" : "")}<mark class="invented">${esc(String(inv.value))}</mark>`;
  else $("#lg-inv-row").hidden = true;
}

function policySvg(p) {
  // twelve messages: four lookups made in advance (call + result), then a conversation
  const kinds = ["t", "t", "t", "t", "a", "u", "a", "t", "a", "u", "t", "a"];
  const cut = 7, W = 58, G = 6, X0 = 108, H = 32;
  const st = (k, i) => {
    if (p === "L1" && i < cut) return "dropped";
    if (p === "L2" && i < 9 && k === "t") return "masked";
    if (p === "L3" && i < cut) return "summarized";
    if (p === "L4" && i < 9 && k === "t") return "summarized";
    return "kept";
  };
  const sumIdx = kinds.map((k, i) => st(k, i) === "summarized" ? i : -1).filter((i) => i >= 0);
  const Y = sumIdx.length ? 18 : 3;   // room above the cells for the arrow into the summary
  let s = `<svg viewBox="0 0 ${X0 + kinds.length * (W + G)} ${Y + H + 4}" role="img" aria-label="${esc(POL[p].long)}: ${esc(POL[p].how)}">`;
  s += `<defs><pattern id="hatch-${p}" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="7" class="hatch"/></pattern>`
    + `<marker id="ah-${p}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="ah"/></marker></defs>`;
  if (sumIdx.length) {
    s += `<rect x="2" y="${Y}" width="92" height="${H}" rx="4" class="d-sumbox"/><text x="48" y="${Y + 22}" text-anchor="middle" class="d-sumtx">summary</text>`;
    const x1 = X0 + sumIdx[0] * (W + G), x2 = X0 + sumIdx[sumIdx.length - 1] * (W + G) + W, mid = (x1 + x2) / 2;
    s += `<path d="M${mid} ${Y - 3} C ${mid} 4, 70 4, 60 ${Y - 4}" class="d-arrow" marker-end="url(#ah-${p})"/>`;
  }
  kinds.forEach((k, i) => {
    const x = X0 + i * (W + G), state = st(k, i);
    s += `<rect x="${x}" y="${Y}" width="${W}" height="${H}" rx="4" class="d-cell d-${state} d-${k}"${state === "summarized" ? ` fill="url(#hatch-${p})"` : ""}/>`;
    const tx = (cls, t) => `<text x="${x + W / 2}" y="${Y + 22}" text-anchor="middle" class="${cls}">${t}</text>`;
    if (state === "dropped") s += tx("d-tx-om", "om.");
    if (state === "kept") s += tx(`d-tx d-tx-${k}`, k === "u" ? "cust." : k === "a" ? "agent" : "data");
    if (state === "masked") s += tx("d-tx-hid", "hid.");
  });
  return s + "</svg>";
}

/* ---------------- overlays: preface and keys ---------------- */
let lastFocus = null;
function showPreface(on) {
  $("#preface").hidden = !on;
  document.body.style.overflow = on ? "hidden" : "";
  if (on) { stop(); renderPreface(); $(".pf-sheet").focus({ preventScroll: true }); }
  else { $("#text").focus({ preventScroll: true }); writeHash(); }
}
function showHelp(on) {
  $("#help").hidden = !on;
  if (on) { stop(); lastFocus = document.activeElement; $("#help .tb").focus(); }
  else if (lastFocus && lastFocus.isConnected) lastFocus.focus({ preventScroll: true });
}
function trapTab(ev, root) {
  const f = $$('button:not([disabled]), [href], select, [tabindex]:not([tabindex="-1"])', root).filter((x) => !x.closest("[hidden]"));
  if (!f.length) return;
  const first = f[0], last = f[f.length - 1];
  if (ev.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) { last.focus(); ev.preventDefault(); }
  else if (!ev.shiftKey && (document.activeElement === last || !root.contains(document.activeElement))) { first.focus(); ev.preventDefault(); }
}

/* ---------------- input ---------------- */
function step(d) { S.pos += d; render(); }
function jumpEvent(dir) {
  const e = cur(); if (!e) return;
  const ev = events(e);
  const target = dir > 0 ? ev.find((p) => p > S.pos) : [...ev].reverse().find((p) => p < S.pos);
  if (target) { S.pos = target; render(); }
}
function toggleAuto() {
  const b = $('[data-action="auto"]');
  if (S.timer) { stop(); return; }
  b.setAttribute("aria-pressed", "true"); b.textContent = "Pause";
  S.timer = setInterval(() => { const e = cur(); if (!e || S.pos >= e.messages.length) { stop(); return; } step(1); }, 1600);
}
function cycleR(d) {
  if (S.policy === "L0") return;
  const rs = rsFor(S.run, S.policy); const k = rs.indexOf(S.r);
  const nr = rs[(k + d + rs.length) % rs.length]; if (nr !== undefined) open(null, S.policy, nr);
}

document.addEventListener("click", (ev) => {
  if (ev.target.id === "help") { showHelp(false); return; }
  const t = ev.target.closest("button, [data-go]");
  if (!t) return;
  if (t.dataset.p && t.classList.contains("siglum")) { if (t.getAttribute("aria-disabled") !== "true") open(null, t.dataset.p, S.r); return; }
  if (t.dataset.r !== undefined && t.closest("#rs")) { if (t.getAttribute("aria-disabled") !== "true") open(null, S.policy, parseFloat(t.dataset.r)); return; }
  if (t.dataset.go) { S.pos = parseInt(t.dataset.go, 10); render(); return; }
  if (t.classList.contains("cell-btn")) {
    open(t.dataset.run, t.dataset.p, t.dataset.r === "" ? null : parseFloat(t.dataset.r));
    $("#text").focus({ preventScroll: true }); return;
  }
  if (t.id === "w-toggle") { S.allConds = !S.allConds; renderWitnesses(cur()); return; }
  if (t.dataset.raw) { const i = +t.dataset.raw; S.open.has(i) ? S.open.delete(i) : S.open.add(i); S.keepScroll = true; render(); return; }
  if (t.dataset.fold) { const k = t.dataset.fold; S.unfold.has(k) ? S.unfold.delete(k) : S.unfold.add(k); S.keepScroll = true; render(); return; }
  if (t.dataset.page !== undefined && t.closest(".pf-tabs")) { page = +t.dataset.page; renderPreface(); return; }
  switch (t.dataset.action) {
    case "next": step(1); break;
    case "back": step(-1); break;
    case "event": jumpEvent(1); break;
    case "auto": toggleAuto(); break;
    case "preface": page = 0; showPreface(true); break;
    case "pf-next": if (page >= $$(".pf-page").length - 1) showPreface(false); else { page++; renderPreface(); } break;
    case "help": showHelp(false); break;
  }
});
document.addEventListener("keydown", (ev) => {
  const pf = !$("#preface").hidden, help = !$("#help").hidden;
  if (ev.key === "Tab" && (help || pf)) { trapTab(ev, help ? $("#help") : $("#preface")); return; }
  if (ev.target.closest && ev.target.closest("select, input, textarea")) return;
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (help) { if (ev.key === "Escape" || ev.key === "?") { showHelp(false); ev.preventDefault(); } return; }
  if (pf) {
    const onBtn = ev.target.closest && ev.target.closest("button");
    if (ev.key === "ArrowRight") { $('[data-action="pf-next"]').click(); ev.preventDefault(); }
    else if (ev.key === "ArrowLeft") { page = Math.max(0, page - 1); renderPreface(); ev.preventDefault(); }
    else if ((ev.key === "Enter" && !onBtn) || ev.key === "Escape" || ev.key === "p" || ev.key === "P") { showPreface(false); ev.preventDefault(); }
    return;
  }
  const k = ev.key;
  const group = ev.target.closest && ev.target.closest('[role="radiogroup"]');
  if (group && /^Arrow(Left|Right|Up|Down)$/.test(k) && !ev.shiftKey) {
    const radios = $$('[role="radio"]', group).filter((b) => b.getAttribute("aria-disabled") !== "true");
    const at = radios.indexOf(ev.target), d = k === "ArrowLeft" || k === "ArrowUp" ? -1 : 1;
    const next = radios[(at + d + radios.length) % radios.length];
    if (next && next !== ev.target) { next.focus(); next.click(); }
    ev.preventDefault(); return;
  }
  if ((k === "Enter" || k === " ") && ev.target.matches && ev.target.matches(".spine .lk")) { ev.target.dispatchEvent(new MouseEvent("click", { bubbles: true })); ev.preventDefault(); return; }
  if (k === "ArrowRight" && ev.shiftKey) jumpEvent(1);
  else if (k === "ArrowLeft" && ev.shiftKey) jumpEvent(-1);
  else if (k === "ArrowRight" || (k === " " && !ev.target.closest("button"))) step(1);
  else if (k === "ArrowLeft") step(-1);
  else if (k === "Home") { S.pos = 0; S.instant = true; render(); }
  else if (k === "End") { S.pos = 1e9; S.instant = true; render(); }
  else if (/^[1-5]$/.test(k)) { const p = POLICIES[+k - 1]; if (inRun(S.run).some((e) => e.policy === p)) open(null, p, S.r); }
  else if (k === "[") cycleR(-1);
  else if (k === "]") cycleR(1);
  else if (k === "r" || k === "R") { const i = DATA.runs.indexOf(S.run); open(DATA.runs[(i + 1) % DATA.runs.length], S.policy, S.r); }
  else if (k === "a" || k === "A") toggleAuto();
  else if (k === "p" || k === "P") { page = 0; showPreface(true); }
  else if (k === "?") showHelp(true);
  else if (k === "f" || k === "F") { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.(); }
  else return;
  ev.preventDefault();
});
$("#run").addEventListener("change", (ev) => { open(ev.target.value, S.policy, S.r); ev.target.blur(); });

function syncMast() {
  const m = $(".mast");
  document.documentElement.style.setProperty("--mast-h", (getComputedStyle(m).position === "sticky" ? m.offsetHeight : 0) + "px");
}
addEventListener("resize", syncMast);
if (window.ResizeObserver) new ResizeObserver(syncMast).observe($(".mast"));

/* ---------------- deep links: #Policy,r,pos,runIdx[,top] ---------------- */
function parseHash() {
  let raw = location.hash.slice(1);
  try { raw = decodeURIComponent(raw); } catch (_) { /* a stray % must not blank the page */ }
  const h = raw.split(",");
  return { p: h[0], r: parseFloat(h[1]), pos: parseInt(h[2], 10), run: parseInt(h[3], 10), top: h[4] === "top" };
}
addEventListener("hashchange", () => {
  const h = parseHash();
  if (!POLICIES.includes(h.p)) return;
  open(DATA.runs[h.run] || S.run, h.p, h.r, Number.isFinite(h.pos) ? h.pos : undefined);
});

/* ---------------- start ---------------- */
(function init() {
  if (!DATA) {
    document.body.innerHTML = '<main style="padding:48px;font:18px/1.5 Georgia,serif;max-width:60ch"><h1>Data not built</h1><p>demo/data.js is missing. Run <code>make demo-build</code>, then <code>make demo</code>.</p></main>';
    return;
  }
  buildPreface();
  const h = parseHash();
  if (DATA.runs[h.run]) S.run = DATA.runs[h.run];
  normalize(POLICIES.includes(h.p) ? h.p : "L1", h.r);
  const e = cur();
  S.pos = Number.isFinite(h.pos) ? h.pos : (e ? firstPos(e) : 0);
  S.noScroll = h.top;   // capture aid for the first render only: keep the document at its top
  S.instant = true;
  syncMast();
  if (!POLICIES.includes(h.p)) showPreface(true);   // before render, so the hash stays empty until it closes
  render(true);
  S.noScroll = false;
  $("#epitome").addEventListener("scroll", fadeEpitome, { passive: true });
})();
