/* What the agent still remembers: replay of recorded episodes (data.js, built by build_data.py).
   Every view, re-fetch and fact mark comes from the harness's own checks at build time. */
"use strict";

const DATA = window.DEMO_DATA;
const EPS = DATA ? DATA.episodes : [];
const POLICIES = ["L0", "L1", "L2", "L3", "L4"];
const POL = {
  L0: { name: "keep all", long: "L0 · keep everything", how: "never compacts: the model always sees the whole history (the control)" },
  L1: { name: "truncate", long: "L1 · truncate", how: "drops the oldest messages whole" },
  L2: { name: "hide outputs", long: "L2 · hide tool outputs", how: "replaces old database results with “[output hidden]”, then truncates if that is not enough" },
  L3: { name: "summarize", long: "L3 · summarize", how: "has the model fold the oldest messages into a running summary" },
  L4: { name: "hide + summarize", long: "L4 · hide + summarize", how: "keeps customer and agent text, and folds old database results into a summary" },
};
const STATE_WORD = { dropped: "dropped", masked: "hidden", summarized: "summarized" };
const TERMINATION = {
  user_stop: "the customer ended the conversation",
  max_steps: "it ran out of steps before finishing",
  agent_stop: "the agent ended the conversation",
};
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf = new Intl.NumberFormat("en-US");
const fmtArgs = (a) => (a && typeof a === "object")
  ? Object.entries(a).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join(", ")
  : String(a ?? "");

/* ---------------- facts: what each value is for ---------------- */
const ACTION = { update_reservation_flights: "upgrade", cancel_reservation: "cancel", book_reservation: "book",
  update_reservation_baggages: "bags", update_reservation_passengers: "passengers", send_certificate: "certificate" };
const ARGWORD = (a) => ({ reservation_id: "reservation", payment_id: "card to charge", user_id: "customer",
  "flights[].flight_number": "flight", "flights[].date": "flight date", cabin: "cabin" }[a] || a.replace(/\[\]/g, "").split(".").pop().replace(/_/g, " "));
const SOURCE = { both: "customer said it", user: "customer said it", tool: "only in records", derived: "computed" };
const FACTS = (DATA && DATA.facts) || [];
const factRe = FACTS.length
  ? new RegExp("(" + FACTS.map((f) => String(f.value)).sort((a, b) => b.length - a.length)
      .map((v) => v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "g")
  : null;
const withFacts = (text) => { const t = esc(text); return factRe ? t.replace(factRe, '<mark class="fact">$1</mark>') : t; };

/* ---------------- state ---------------- */
const inRun = (run) => EPS.filter((e) => e.run === run);
const rsFor = (run, p) => [...new Set(inRun(run).filter((e) => e.policy === p).map((e) => e.r))].sort((a, b) => (a ?? 0) - (b ?? 0));
const find = (run, p, r) => inRun(run).find((e) => e.policy === p && (p === "L0" || e.r === r));
const S = { run: DATA ? DATA.runs[0] : null, policy: "L1", r: 0.3, pos: 0, timer: null, prev: new Map(), prevFacts: null, prevKey: "", open: new Set() };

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
function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; } const b = $('[data-action="auto"]'); if (b) { b.setAttribute("aria-pressed", "false"); b.textContent = "Play"; } }
function open(run, p, r, pos) {
  stop(); if (run) S.run = run; normalize(p, r); S.instant = true;
  const e = cur(); S.pos = pos ?? (e ? firstPos(e) : 0); render(true);
}
function events(e) {
  const out = new Set();
  e.calls.forEach((c) => { if (c.compaction) out.add(c.at + 1); });
  e.messages.forEach((m, i) => (m.calls || []).forEach((t) => { if (t.repeat || t.write) out.add(i + 1); }));
  out.add(e.messages.length);
  return [...out].sort((a, b) => a - b);
}

/* ---------------- rendering ---------------- */
function render(reset = false) {
  const e = cur();
  if (!e) { $("#transcript").innerHTML = '<li class="line"><span></span><span class="body">No recorded episode for this choice.</span></li>'; return; }
  const key = e.id;
  if (reset || key !== S.prevKey) { S.prev = new Map(); S.prevFacts = null; S.prevKey = key; }
  const lo = firstPos(e), hi = e.messages.length;
  S.pos = Math.min(Math.max(S.pos, lo), hi);
  const c = currentCall(e);

  renderMast(e);
  renderTranscript(e, c);
  renderSpine(e, c);
  renderGauge(e, c);
  renderFacts(e, c);
  renderEpitome(e, c);
  renderLedger(e);
  renderVerdict(e);
  renderWitnesses(e);
  $("#narration").innerHTML = narrate(e, c);
  $("#step-pos").textContent = `message ${S.pos} of ${hi}`;
  $('[data-action="back"]').disabled = S.pos <= lo;
  $('[data-action="next"]').disabled = S.pos >= hi;
  $('[data-action="event"]').disabled = S.pos >= hi;
  try { history.replaceState(null, "", `#${S.policy},${S.r ?? ""},${S.pos},${DATA.runs.indexOf(S.run)}`); } catch (_) { /* file:// in some browsers */ }
}

function renderMast(e) {
  $("#mast-sub").textContent = `τ²-bench ${DATA.domain} task ${DATA.task} · ${S.run} · ${POL[e.policy].long}${e.policy === "L0" ? "" : `, cut to r = ${e.r}`}`;
  $("#sigla").innerHTML = POLICIES.map((p, k) => {
    const has = inRun(S.run).some((x) => x.policy === p);
    return `<button class="siglum" role="radio" aria-checked="${p === S.policy}" ${has ? "" : 'aria-disabled="true"'} data-p="${p}" title="${esc(POL[p].long)} (key ${k + 1})"><b>${p}</b><span>${esc(POL[p].name)}</span></button>`;
  }).join("");
  const rs = S.policy === "L0" ? [] : [...new Set([0.3, 0.5, 0.7, ...rsFor(S.run, S.policy)])].sort();
  $("#rs").innerHTML = rs.length
    ? rs.map((r) => `<button role="radio" aria-checked="${r === S.r}" ${find(S.run, S.policy, r) ? "" : 'aria-disabled="true"'} data-r="${r}"><span class="k">r</span>${r}</button>`).join("")
    : '<button role="radio" aria-checked="true" aria-disabled="true"><span class="k">r</span>none</button>';
  const sel = $("#run");
  if (sel.options.length !== DATA.runs.length) sel.innerHTML = DATA.runs.map((x) => `<option>${esc(x)}</option>`).join("");
  sel.value = S.run;
}

function speaker(e, m, i) {
  if (m.role === "user") return ["customer", ""];
  if (m.role === "tool") return ["database", m.error ? "returned an error" : ""];
  const calls = m.calls || [];
  if (i < e.preload) return ["agent", calls.length ? "lookup preloaded by the harness" : ""];
  if (calls.some((t) => t.write)) return ["agent", "writes to the database"];
  if (calls.length) return ["agent", "looks something up"];
  return ["agent", ""];
}

function renderTranscript(e, c) {
  const comp = new Map(e.calls.filter((x) => x.compaction).map((x) => [x.at, x]));
  const out = [];
  let freshIdx = 0;
  for (let i = 0; i < S.pos; i++) {
    const m = e.messages[i];
    const cc = comp.get(i);
    if (cc) {
      const k = cc.compaction;
      const parts = [k.dropped && `${k.dropped} dropped`, k.masked && `${k.masked} hidden`, k.summarized && `${k.summarized} summarized`].filter(Boolean).join(", ");
      out.push(`<li class="cut" aria-label="Compaction"><b>compaction · ${esc(POL[e.policy].long)}</b><span>History reached <span class="tok">${nf.format(k.before)}</span> tokens, over the budget of ${nf.format(e.B)}; cut to <span class="tok">${nf.format(k.after)}</span>${parts ? ` (${parts} messages)` : ""} before the agent wrote §${i}.</span></li>`);
    }
    const st = lineState(e, c, i);
    const pkey = i;
    const was = S.prev.get(pkey);
    const fresh = was !== undefined && was !== st && st !== "kept";
    S.prev.set(pkey, st);
    const [who, tag] = speaker(e, m, i);
    const cls = ["line", m.role, S.open.has(i) ? "full" : "", i < e.preload ? "preload" : "", `st-${st}`, fresh ? "fresh" : "", i === S.pos - 1 ? "newest" : "", m.error ? "err" : ""].filter(Boolean).join(" ");
    let body = "", notes = "";
    if (m.role === "tool") {
      const shown = m.brief || m.text;
      body = `<div class="body"><span class="txt">${withFacts(shown)}</span><button class="expand" data-raw="${i}">${S.open.has(i) ? "less" : "more"}</button>${S.open.has(i) && m.brief ? `<span class="raw">${esc(m.text)}</span>` : ""}</div>`;
    } else if (m.text) {
      body = `<div class="body">${withFacts(m.text)}</div>`;
    }
    for (const t of (m.calls || [])) {
      let argText = withFacts(fmtArgs(t.args));
      for (const u of (t.unsupported || [])) argText = argText.split(esc(String(u.value))).join(`<mark class="invented">${esc(String(u.value))}</mark>`);
      body += `<div class="call${t.write ? " write" : ""}"><span class="fn">${esc(t.name)}</span>(${argText})</div>`;
      if (t.unsupported && t.unsupported.length) {
        notes += `<div class="margin-note invented-note">Unsourced: ${t.unsupported.map((u) => `<code>${esc(String(u.value))}</code>`).join(", ")} appear${t.unsupported.length === 1 ? "s" : ""} nowhere earlier in the conversation.${truthLine(t)}</div>`;
      }
      if (t.repeat) {
        notes += `<div class="margin-note">Re-fetch: already read at §${t.prev}${t.prev_state ? `, but compaction ${STATE_WORD[t.prev_state]} that copy` : ", and that copy was still in view"}.</div>`;
      }
    }
    const MARK = { dropped: "om.", masked: "⟦ ⟧", summarized: "‖" };
    const stateTag = st !== "kept" ? `<span class="skip"> (${STATE_WORD[st]})</span>` : "";
    const mark = st !== "kept" ? `<span class="mk-${st}" title="${STATE_WORD[st]}" aria-hidden="true">${MARK[st]}</span>` : "";
    const strike = fresh && st === "dropped" ? `<span class="strike" style="--d:${(freshIdx++ * 0.025).toFixed(3)}s"></span>` : "";
    out.push(`<li class="${cls}" id="m${i}"><span class="no">§${i}${mark}</span><div class="main"><div class="who">${who}${tag ? `<span class="tag">${esc(tag)}</span>` : ""}${stateTag}</div>${body}</div>${notes ? `<div class="notes">${notes}</div>` : ""}${strike}</li>`);
  }
  $("#transcript").innerHTML = out.join("");
  const newest = $("#m" + (S.pos - 1));
  if (newest && !S.noScroll) {
    // put the newest line (and the compaction rule just before it) right under the pinned cue
    const anchor = newest.previousElementSibling && newest.previousElementSibling.classList.contains("cut") ? newest.previousElementSibling : newest;
    const mast = $(".mast"), cue = $(".cue");
    const cover = (getComputedStyle(mast).position === "sticky" ? mast.offsetHeight : 0) + (getComputedStyle(cue).position === "sticky" ? cue.offsetHeight : 0);
    const y = anchor.getBoundingClientRect().top + scrollY - cover - 14;
    window.scrollTo({ top: Math.max(0, y), behavior: reduced || S.instant ? "auto" : "smooth" });
  }
  S.instant = false;
}

function truthLine(t) {
  const tr = t.truth || [];
  if (!tr.length) return "";
  const out = tr.filter((x) => !x.in_view).map((x) => x.value), inn = tr.filter((x) => x.in_view).map((x) => x.value);
  if (out.length && !inn.length) return ` The task's real ${out.length > 1 ? "values" : "value"}, ${out.map((v) => `<code>${esc(v)}</code>`).join(" and ")}, ${out.length > 1 ? "were" : "was"} out of the model's view.`;
  if (inn.length && !out.length) return ` The task's real ${inn.length > 1 ? "values" : "value"}, ${inn.map((v) => `<code>${esc(v)}</code>`).join(" and ")}, ${inn.length > 1 ? "were" : "was"} still in view.`;
  return "";
}

function renderSpine(e, c) {
  const n = e.messages.length, step = 13, top = 14, w = 64, x = 40;
  const h = top * 2 + (n - 1) * step;
  const comp = e.calls.filter((k) => k.compaction).map((k) => k.at);
  let s = `<svg viewBox="0 0 ${w} ${h}" height="${h}" role="presentation">`;
  s += `<line x1="${x}" y1="${top}" x2="${x}" y2="${top + (n - 1) * step}" stroke="#c5c9c1" stroke-width="1.5"/>`;
  for (const at of comp) { const y = top + (at - 0.5) * step; s += `<path d="M${x - 15} ${y} H${x + 15}" stroke="#b8321c" stroke-width="3" stroke-linecap="round"/><rect x="${x - 4}" y="${y - 4}" width="8" height="8" transform="rotate(45 ${x} ${y})" fill="#b8321c"/>`; }
  for (let i = 0; i < n; i++) {
    const y = top + i * step, shown = i < S.pos, st = shown ? lineState(e, c, i) : "future";
    let bead;
    if (st === "future") bead = `<circle class="bead" cx="${x}" cy="${y}" r="2.5" fill="#c5c9c1" stroke="none"/>`;
    else if (st === "kept") bead = `<circle class="bead" cx="${x}" cy="${y}" r="4.5" fill="#16181d" stroke="#16181d" stroke-width="1.5"/>`;
    else if (st === "masked") bead = `<circle class="bead" cx="${x}" cy="${y}" r="4.5" fill="#f7f8f6" stroke="#8a5a00" stroke-width="1.5" stroke-dasharray="2 1.6"/>`;
    else if (st === "summarized") bead = `<circle class="bead" cx="${x}" cy="${y}" r="5" fill="#f7f8f6" stroke="#1b3358" stroke-width="1.2"/><circle cx="${x}" cy="${y}" r="2.6" fill="none" stroke="#1b3358" stroke-width="1.2"/>`;
    else bead = `<circle class="bead" cx="${x}" cy="${y}" r="4.5" fill="#f7f8f6" stroke="#b8321c" stroke-width="1.5"/><line x1="${x - 4}" y1="${y + 4}" x2="${x + 4}" y2="${y - 4}" stroke="#b8321c" stroke-width="1.5"/>`;
    const label = i % 10 === 0 ? `<text x="${x - 12}" y="${y + 4}" text-anchor="end" font-family="Alegreya SC, serif" font-size="11" fill="#6a7080">${i}</text>` : "";
    const flag = i === S.pos - 1 ? `<path d="M${x + 9} ${y} l9 -6 v12 z" fill="#b8321c"/>` : "";
    s += `<g class="lk" tabindex="${shown || i === S.pos ? 0 : -1}" data-go="${i + 1}" role="link" aria-label="Go to message ${i}">${label}<rect x="0" y="${y - step / 2}" width="${w}" height="${step}" fill="transparent"/>${bead}${flag}</g>`;
  }
  $("#spine").innerHTML = s + "</svg>";
}

function renderGauge(e, c) {
  const g = $("#gauge");
  if (!c) { g.innerHTML = `<p>The agent has not replied yet. Its memory holds the ${e.preload_lookups} preloaded lookups and the greeting.</p>`; return; }
  const before = c.compaction ? c.compaction.before : null;
  const max = Math.max(e.B * 1.18, before || 0, c.view_tokens || 0);
  const pct = (v) => `${Math.min(100, (100 * v) / max).toFixed(2)}%`;
  const near = (v) => (100 * v) / max > 78 ? " end" : "";   // keep the label inside the bar's box
  const ticks = e.policy === "L0" ? "" : `<span class="tick${near(e.B)}" style="left:${pct(e.B)}"><span>budget B</span></span><span class="tick target${near(e.target)}" style="left:${pct(e.target)}"><span>cut to r·B</span></span>`;
  const ghost = before ? `<span class="ghost" style="width:${pct(before)}"></span>` : "";
  const over = e.policy === "L0" && c.view_tokens > e.B;
  let txt = `The model's latest reply (§${c.at}) was written from <b>${nf.format(c.view_tokens)}</b> tokens of history${c.summary !== null ? ", including the summary" : ""}.`;
  if (before) txt += ` A moment earlier it held <b>${nf.format(before)}</b>; compaction cut it.`;
  else if (e.policy === "L0") txt += ` L0 never cuts, so the window only grows.`;
  else txt += ` Compaction fires above <b>${nf.format(e.B)}</b> and cuts to <b>${nf.format(e.target)}</b>.`;
  g.innerHTML = `<div class="bar">${ghost}<span class="fill${over ? " over" : ""}" style="width:${pct(c.view_tokens)}"></span>${ticks}</div><p>${txt}</p>`;
}

const MARK_IN = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="6" fill="#16181d"/></svg>';
const MARK_OUT = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="6" fill="none" stroke="#b8321c" stroke-width="1.8"/><line x1="4" y1="14" x2="14" y2="4" stroke="#b8321c" stroke-width="1.8"/></svg>';
const MARK_NA = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><line x1="5" y1="9" x2="13" y2="9" stroke="#6a7080" stroke-width="1.8"/></svg>';
function renderFacts(e, c) {
  const now = c ? c.facts : null;
  $("#facts").innerHTML = "<tbody>" + FACTS.map((f, k) => {
    const v = now ? now[k] : null;
    const flip = S.prevFacts && now && S.prevFacts[k] !== now[k];
    const mark = v === null ? MARK_NA : v ? MARK_IN : MARK_OUT;
    const word = v === null ? "no reply yet" : v ? "in view" : "out of view";
    return `<tr class="${v === 0 ? "lost" : ""}${flip ? " flip" : ""}"><td class="mk" title="${word}">${mark}<span class="skip">${word}</span></td>`
      + `<td><div class="val">${esc(f.value)}</div><div class="for">${esc(ACTION[f.tool] || f.tool)} · ${esc(ARGWORD(f.arg))}</div></td>`
      + `<td class="src">${esc(SOURCE[f.source] || f.source)}</td></tr>`;
  }).join("") + "</tbody>";
  S.prevFacts = now;
}

function renderEpitome(e, c) {
  const has = c && c.summary !== null;
  $("#epitome-block").hidden = !has;
  if (has) $("#epitome").innerHTML = withFacts(e.summaries[c.summary]);
}

function renderLedger(e) {
  const rows = new Map();
  for (let i = 0; i < S.pos; i++) for (const t of (e.messages[i].calls || [])) {
    const k = t.name + "|" + JSON.stringify(t.args);
    const r = rows.get(k) || { t, n: 0, rep: false };
    r.n++; r.rep = r.rep || !!t.repeat; rows.set(k, r);
  }
  const items = [...rows.values()];
  $("#ledger").innerHTML = items.length
    ? items.map((r) => `<li class="${r.rep ? "rep" : ""}"><span class="what">${r.t.write ? "write: " : ""}${esc(r.t.name)}(${esc(Object.values(r.t.args || {}).filter((v) => typeof v !== "object").join(", "))})</span><span class="n">×${r.n}</span></li>`).join("")
    : '<li><span class="none">none yet</span></li>';
}

function renderVerdict(e) {
  const done = S.pos >= e.messages.length;
  $("#verdict-block").hidden = !done;
  if (!done) return;
  const gold = (DATA.gold || []).map((g, k) => `<li><code>${esc(g.name)}(${esc(Object.values(g.args || {}).filter((v) => typeof v !== "object").join(", "))})</code>: ${esc(e.labels[k] || "?")}</li>`).join("");
  $("#verdict").innerHTML = `<span class="res ${e.reward === 1 ? "pass" : "fail"}">${e.reward === 1 ? "Task passed" : "Task failed"}</span>`
    + `Ended because ${esc(TERMINATION[e.termination] || e.termination)}. ${e.repeats} re-fetch${e.repeats === 1 ? "" : "es"}, ${e.repeats_hidden} of them of something compaction had removed.`
    + `<ul>${gold}${e.invented ? `<li><b>${e.invented} unsourced value${e.invented > 1 ? "s" : ""}</b> written to the database (appearing nowhere earlier in the conversation)</li>` : ""}${e.extra_writes ? `<li>${e.extra_writes} extra write${e.extra_writes > 1 ? "s" : ""} the task did not ask for</li>` : ""}${e.error_writes ? `<li>${e.error_writes} write${e.error_writes > 1 ? "s" : ""} rejected by the database</li>` : ""}</ul>`;
}

function renderWitnesses(e) {
  const conds = [];
  for (const p of POLICIES) [...new Set(EPS.filter((x) => x.policy === p).map((x) => x.r))].sort((a, b) => (a ?? 0) - (b ?? 0)).forEach((r) => conds.push([p, r]));
  let t = `<thead><tr><th>Condition</th>${DATA.runs.map((r) => `<th>${esc(r)}</th>`).join("")}</tr></thead><tbody>`;
  for (const [p, r] of conds) {
    t += `<tr><td class="cond">${esc(POL[p].long)}${p === "L0" ? "" : ` · r ${r}`}</td>`;
    for (const run of DATA.runs) {
      const x = find(run, p, r);
      if (!x) { t += '<td class="none">not recorded</td>'; continue; }
      t += `<td class="cell${x === e ? " sel" : ""}" tabindex="0" data-run="${esc(run)}" data-p="${p}" data-r="${r ?? ""}">`
        + `<span class="res ${x.reward === 1 ? "pass" : "fail"}">${x.reward === 1 ? "passed" : "failed"}</span> · ${x.repeats} re-fetch${x.repeats === 1 ? "" : "es"} · ${x.agent_calls} replies`
        + `<span class="meta">${esc(TERMINATION[x.termination] || x.termination)}; writes ${esc(x.labels.join(", ") || "none")}${x.extra_writes ? `, ${x.extra_writes} extra` : ""}${x.invented ? `; <b class="inv">${x.invented} unsourced value${x.invented > 1 ? "s" : ""}</b>` : ""}</span></td>`;
    }
    t += "</tr>";
  }
  $("#witness-table").innerHTML = t + "</tbody>";
}

function narrate(e, c) {
  const i = S.pos - 1, m = e.messages[i];
  const lost = c ? c.facts.filter((v) => !v).length : 0;
  if (S.pos === firstPos(e))
    return `Before the customer says a word, the harness has already looked up the customer's profile and reservations for the agent (§0–§${e.preload - 2}). <b>Every value the correct actions need is now in the agent's memory.</b>`;
  if (S.pos >= e.messages.length)
    return `<b>${e.reward === 1 ? "The task passed." : "The task failed."}</b> It ended because ${esc(TERMINATION[e.termination] || e.termination)}, after ${e.repeats} re-fetch${e.repeats === 1 ? "" : "es"}. Compare this run with the other copies in the table below.`;
  const parts = [];
  if (c && c.at === i && c.compaction) {
    parts.push(`<b class="pen">Compaction.</b> The history hit ${nf.format(c.compaction.before)} tokens, so ${POL[e.policy].long} ${POL[e.policy].how}, down to ${nf.format(c.compaction.after)}.`);
    parts.push(lost ? `<b>${lost} of the ${FACTS.length} values the task needs are now out of the model's view.</b>` : `All ${FACTS.length} values the task needs are still somewhere in view.`);
  }
  const rep = (m.calls || []).find((t) => t.repeat);
  if (rep) parts.push(`<b class="pen">Re-fetch.</b> The agent asks for <code>${esc(fmtArgs(rep.args))}</code> again. It already had it at §${rep.prev}${rep.prev_state ? `, but compaction ${STATE_WORD[rep.prev_state]} that copy` : ""}.`);
  const inv = (m.calls || []).find((t) => t.unsupported && t.unsupported.length);
  if (inv) parts.push(`<b class="pen">Unsourced value.</b> The agent writes <code>${esc(inv.name)}</code> with ${inv.unsupported.map((u) => `<code>${esc(String(u.value))}</code>`).join(" and ")}, which appear${inv.unsupported.length === 1 ? "s" : ""} nowhere earlier in the conversation.${truthLine(inv)}`);
  const wr = inv ? null : (m.calls || []).find((t) => t.write);
  if (wr) parts.push(`<b>Database write:</b> <code>${esc(wr.name)}</code>${lost ? `, decided while ${lost} needed value${lost > 1 ? "s were" : " was"} out of view` : ""}.`);
  if (parts.length) return parts.join(" ");
  if (e.policy === "L0") return "L0 never compacts. The model sees everything; this is the control.";
  if (!e.calls.some((k) => k.compaction && k.at <= i)) return `Still under the ${nf.format(e.B)}-token budget, so nothing has been cut.`;
  const kept = c ? c.view.filter((v) => v.i !== undefined).length : 0;
  return `Since the last compaction the agent works from ${kept} of the ${c ? c.at : 0} earlier lines${c && c.summary !== null ? " plus its own summary" : ""}. Struck lines are what it can no longer see.`;
}

/* ---------------- preface ---------------- */
let page = 0;
function renderPreface() {
  const pages = [...document.querySelectorAll(".pf-page")];
  const names = ["Title", "The task", "Five policies", "How to read"];
  $(".pf-tabs").innerHTML = names.map((n, k) => `<button data-page="${k}" aria-current="${k === page}">${n}</button>`).join("");
  pages.forEach((p, k) => { p.hidden = k !== page; });
  $(".pf-count").textContent = `${page + 1} of ${pages.length}`;
  $('[data-action="pf-prev"]').disabled = page === 0;
  const nx = $('[data-action="pf-next"]');
  nx.textContent = page === pages.length - 1 ? "Open the transcript" : "Next";
  nx.dataset.action = "pf-next";
}
function buildPreface() {
  document.querySelectorAll('[data-bind="task"]').forEach((el) => { el.textContent = DATA.task; });
  $("#pf-scenario").textContent = DATA.scenario || "";
  $("#pf-gold").innerHTML = (DATA.gold || []).map((g) => `<li><span class="fn">${esc(g.name)}</span>(${withFacts(fmtArgs(g.args))})</li>`).join("");
  $("#pf-provenance").textContent = `Recorded runs: ${DATA.runs.join("; ")}. Each policy is its own recorded conversation: the simulated customer words things differently each time, so the transcripts differ from the start.`;
  $("#pf-policies").innerHTML = POLICIES.map((p) => `<div class="pol"><div class="name"><b>${p}</b><span>${esc(POL[p].name)}</span><p>${esc(POL[p].how[0].toUpperCase() + POL[p].how.slice(1))}.</p></div>${policySvg(p)}</div>`).join("");
  const keys = [["→ Space", "next message"], ["←", "previous message"], ["Shift →", "jump to the next event (compaction, re-fetch, write)"], ["Shift ←", "previous event"], ["1 – 5", "policy L0 – L4"], ["[ ]", "cut target r"], ["R", "switch recorded run"], ["A", "play / pause"], ["Home End", "start / end of the run"], ["P", "preface"], ["?", "this list"], ["F", "full screen"]];
  const dl = keys.map(([k, d]) => `<dt>${k.split(" ").map((x) => `<kbd>${esc(x)}</kbd>`).join("")}</dt><dd>${esc(d)}</dd>`).join("");
  $("#pf-keys").innerHTML = dl; $("#help-keys").innerHTML = dl;
  $("#col-runs").textContent = `Runs shown: ${DATA.runs.join("; ")}. The Delta A40 seed-1 run is kept apart from the analysis (it is a hardware cross-check of the same episodes).`;
}
function policySvg(p) {
  // twelve messages: four preloaded lookups (call + result), then a conversation
  const kinds = ["t", "t", "t", "t", "a", "u", "a", "t", "a", "u", "t", "a"];
  const cut = 7, W = 56, G = 6, X0 = 100, H = 30, Y = 8;
  let s = `<svg viewBox="0 0 ${X0 + kinds.length * (W + G)} 46" role="img" aria-label="${esc(POL[p].long)}: ${esc(POL[p].how)}">`;
  if (p === "L3" || p === "L4") s += `<rect x="2" y="${Y}" width="88" height="${H}" rx="4" fill="#e3e9f2" stroke="#1b3358" stroke-width="3" stroke-dasharray="none"/><rect x="6" y="${Y + 4}" width="80" height="${H - 8}" rx="2" fill="none" stroke="#1b3358" stroke-width="1"/><text x="46" y="${Y + 20}" text-anchor="middle" font-family="Alegreya SC, serif" font-size="13" fill="#1b3358">summary</text>`;
  kinds.forEach((k, i) => {
    const x = X0 + i * (W + G);
    let st = "kept";
    if (p === "L1" && i < cut) st = "dropped";
    if (p === "L2" && i < 9 && k === "t") st = "masked";
    if (p === "L3" && i < cut) st = "summarized";
    if (p === "L4" && i < 9 && k === "t") st = "summarized";
    const fill = st !== "kept" ? "#f7f8f6" : k === "u" ? "#1b3358" : k === "a" ? "#4a505c" : "#ffffff";
    const stroke = st === "dropped" ? "#b8321c" : st === "masked" ? "#8a5a00" : st === "summarized" ? "#9aa8bf" : "#16181d";
    const dash = st === "masked" ? ' stroke-dasharray="4 3"' : st === "dropped" ? ' stroke-dasharray="2 3"' : "";
    s += `<rect x="${x}" y="${Y}" width="${W}" height="${H}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1.6"${dash}/>`;
    if (st === "dropped") s += `<line x1="${x + 4}" y1="${Y + H - 4}" x2="${x + W - 4}" y2="${Y + 4}" stroke="#b8321c" stroke-width="1.6"/>`;
    if (st === "kept") s += `<text x="${x + W / 2}" y="${Y + 20}" text-anchor="middle" font-family="Alegreya SC, serif" font-size="13" fill="${k === "t" ? "#16181d" : "#fff"}">${k === "u" ? "cust." : k === "a" ? "agent" : "data"}</text>`;
    if (st === "masked") s += `<text x="${x + W / 2}" y="${Y + 20}" text-anchor="middle" font-family="Alegreya SC, serif" font-size="13" fill="#8a5a00">hidden</text>`;
  });
  return s + "</svg>";
}
function showPreface(on) {
  $("#preface").hidden = !on;
  document.body.style.overflow = on ? "hidden" : "";
  if (on) { stop(); renderPreface(); $(".pf-sheet").focus?.(); }
}

/* ---------------- input ---------------- */
function step(d) { S.pos += d; render(); }
function jumpEvent(dir) {
  const e = cur(), ev = events(e);
  const target = dir > 0 ? ev.find((p) => p > S.pos) : [...ev].reverse().find((p) => p < S.pos);
  if (target) { S.pos = target; render(); }
}
function toggleAuto() {
  const b = $('[data-action="auto"]');
  if (S.timer) { stop(); return; }
  b.setAttribute("aria-pressed", "true"); b.textContent = "Pause";
  S.timer = setInterval(() => { if (S.pos >= cur().messages.length) { stop(); return; } step(1); }, 1600);
}
function cycleR(d) {
  if (S.policy === "L0") return;
  const rs = rsFor(S.run, S.policy); const k = rs.indexOf(S.r);
  const nr = rs[(k + d + rs.length) % rs.length]; if (nr !== undefined) open(null, S.policy, nr);
}

document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button, [data-go], td.cell");
  if (!t) return;
  if (t.dataset.p && t.classList.contains("siglum")) { if (t.getAttribute("aria-disabled") !== "true") open(null, t.dataset.p, S.r); return; }
  if (t.dataset.r !== undefined && t.closest("#rs")) { if (t.getAttribute("aria-disabled") !== "true") open(null, S.policy, parseFloat(t.dataset.r)); return; }
  if (t.dataset.go) { S.pos = parseInt(t.dataset.go, 10); render(); return; }
  if (t.classList.contains("cell")) { open(t.dataset.run, t.dataset.p, t.dataset.r === "" ? null : parseFloat(t.dataset.r)); window.scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" }); return; }
  if (t.dataset.raw) { const i = +t.dataset.raw; S.open.has(i) ? S.open.delete(i) : S.open.add(i); render(); return; }
  if (t.dataset.page !== undefined && t.closest(".pf-tabs")) { page = +t.dataset.page; renderPreface(); return; }
  switch (t.dataset.action) {
    case "next": step(1); break;
    case "back": step(-1); break;
    case "event": jumpEvent(1); break;
    case "auto": toggleAuto(); break;
    case "preface": page = 0; showPreface(true); break;
    case "start": showPreface(false); break;
    case "pf-prev": page = Math.max(0, page - 1); renderPreface(); break;
    case "pf-next": if (page >= document.querySelectorAll(".pf-page").length - 1) showPreface(false); else { page++; renderPreface(); } break;
    case "help": $("#help").hidden = true; break;
  }
});
document.addEventListener("keydown", (ev) => {
  if (ev.target.closest && ev.target.closest("select, input, textarea")) return;
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const pf = !$("#preface").hidden, help = !$("#help").hidden;
  if (help) { if (ev.key === "Escape" || ev.key === "?") { $("#help").hidden = true; ev.preventDefault(); } return; }
  if (pf) {
    if (ev.key === "ArrowRight") { $('[data-action="pf-next"]').click(); ev.preventDefault(); }
    else if (ev.key === "ArrowLeft") { $('[data-action="pf-prev"]').click(); ev.preventDefault(); }
    else if (ev.key === "Enter" || ev.key === "Escape" || ev.key === "p" || ev.key === "P") { showPreface(false); ev.preventDefault(); }
    return;
  }
  const k = ev.key;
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
  else if (k === "?") $("#help").hidden = false;
  else if (k === "f" || k === "F") { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.(); }
  else return;
  ev.preventDefault();
});
$("#run").addEventListener("change", (ev) => open(ev.target.value, S.policy, S.r));
document.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && ev.target.matches?.("td.cell, .spine .lk")) ev.target.dispatchEvent(new MouseEvent("click", { bubbles: true })); });

function syncMast() { document.documentElement.style.setProperty("--mast-h", $(".mast").offsetHeight + "px"); }
addEventListener("resize", syncMast);

/* ---------------- start ---------------- */
(function init() {
  if (!DATA) {
    document.body.innerHTML = '<main style="padding:48px;font:18px/1.5 Georgia,serif;max-width:60ch"><h1>Data not built</h1><p>demo/data.js is missing. Build it with demo/build_data.py (see demo/README.md), then reload.</p></main>';
    return;
  }
  buildPreface();
  const h = decodeURIComponent(location.hash.slice(1)).split(",");
  const runIdx = parseInt(h[3], 10);
  if (DATA.runs[runIdx]) S.run = DATA.runs[runIdx];
  normalize(POLICIES.includes(h[0]) ? h[0] : "L1", parseFloat(h[1]));
  const e = cur();
  S.pos = parseInt(h[2], 10) || (e ? firstPos(e) : 0);
  S.noScroll = h[4] === "top";   // capture aid: keep the document at its top
  S.instant = true;
  render(true);
  syncMast();
  if (!POLICIES.includes(h[0])) showPreface(true);
})();
