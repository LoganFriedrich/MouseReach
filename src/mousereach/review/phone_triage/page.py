"""The phone triage web page, its login page and its first-time setup page
(one string each, no build step).

Portrait: the video on top (pinch, the mouse wheel or the + / - buttons to
zoom, one finger or the mouse to drag while zoomed, double-tap or the "1x"
button to reset; handled on the video only), under it the frame number,
pellet n of N and the algorithm's suggestion, the step buttons, the reach
list, the outcome buttons, the notes, and "Needs desktop" / "Save + Next".
Landscape: the video fills the screen's height and the controls sit in a
strip beside it. The layout follows the window: a resize or rotation (a
Remote Desktop session takes the phone's screen size) reflows it and keeps
the zoomed picture inside the video area.

The page decides nothing about an answer: it sends what was tapped, and the
server builds the record with the desktop window's own code.
"""

LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triage - log in</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#111;color:#eee;
      display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}
 form{background:#1d1d1f;padding:24px;border-radius:12px;width:min(90vw,340px)}
 h1{font-size:20px;margin:0 0 16px}
 input{width:100%;box-sizing:border-box;font-size:18px;padding:12px;border-radius:8px;border:1px solid #444;
       background:#000;color:#eee}
 button{margin-top:14px;width:100%;font-size:18px;padding:12px;border:0;border-radius:8px;background:#2f6fde;color:#fff}
 .err{color:#ff8a80;min-height:1.2em;margin-top:10px}
</style></head><body>
<form method="post" action="/login" autocomplete="off">
 <h1>Triage</h1>
 <input type="password" name="password" placeholder="Password" autofocus>
 <button type="submit">Log in</button>
 <div class="err">{{ERROR}}</div>
</form></body></html>
"""

SETUP_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triage - choose a password</title>
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#111;color:#eee;
      display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}
 form{background:#1d1d1f;padding:24px;border-radius:12px;width:min(90vw,360px)}
 h1{font-size:20px;margin:0 0 8px}
 p{font-size:14px;color:#bbb;margin:0 0 14px;line-height:1.35}
 label{display:block;font-size:13px;color:#aaa;margin:10px 0 4px}
 input{width:100%;box-sizing:border-box;font-size:18px;padding:12px;border-radius:8px;border:1px solid #444;
       background:#000;color:#eee}
 button{margin-top:16px;width:100%;font-size:18px;padding:12px;border:0;border-radius:8px;background:#2f6fde;color:#fff}
 .err{color:#ff8a80;min-height:1.2em;margin-top:10px}
</style></head><body>
<form method="post" action="/setup" autocomplete="off">
 <h1>Choose a password</h1>
 <p>No password is set yet. Enter the one-time setup code you were given,
 then the password you want (at least {{MIN}} characters). The code works once.</p>
 <label for="code">Setup code</label>
 <input id="code" name="code" autocapitalize="characters" spellcheck="false" autofocus>
 <label for="pw">New password</label>
 <input id="pw" type="password" name="password" autocomplete="new-password">
 <label for="pw2">New password again</label>
 <input id="pw2" type="password" name="confirm" autocomplete="new-password">
 <button type="submit">Set password</button>
 <div class="err">{{ERROR}}</div>
</form></body></html>
"""

PHONE_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Triage</title>
<style>
 :root{--bg:#111;--panel:#1b1b1d;--line:#333;--text:#eee;--muted:#9aa;--accent:#2f6fde;--ok:#2e9d55;--warn:#d9822b}
 *{box-sizing:border-box}
 html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
   font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;font-size:15px;-webkit-text-size-adjust:100%}
 #app{display:flex;flex-direction:column;height:100%}
 #stage{position:relative;overflow:hidden;background:#000;touch-action:none;flex:0 0 auto;
   width:100vw;height:min(56vh,112vw)}
 #frame{position:absolute;left:0;top:0;width:100%;height:100%;object-fit:contain;transform-origin:0 0;
   user-select:none;-webkit-user-drag:none;pointer-events:none}
 #zoomhint{position:absolute;left:6px;top:6px;font-size:11px;color:#aaa;background:rgba(0,0,0,.5);padding:2px 6px;
   border-radius:6px;pointer-events:none}
 #zoombtns{position:absolute;right:6px;bottom:6px;display:flex;flex-direction:column;gap:6px;z-index:5}
 #zoombtns button{width:46px;height:46px;padding:0;font-size:22px;font-weight:700;border-radius:23px;
   background:rgba(30,30,34,.78);border:1px solid #555}
 #zoombtns #zreset{font-size:12px;font-weight:600}
 #panel{flex:1 1 auto;min-height:0;display:flex;flex-direction:column;background:var(--panel)}
 #scroll{flex:1 1 auto;min-height:0;overflow-y:auto;padding:8px 10px 12px}
 .info{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:14px;margin-bottom:6px}
 .info b{font-variant-numeric:tabular-nums}
 .sugg{font-size:13px;color:var(--muted);margin-bottom:8px}
 .row{display:flex;gap:6px;margin:6px 0}
 .row button{flex:1}
 button{font-size:16px;padding:11px 6px;border-radius:9px;border:1px solid #444;background:#2a2a2e;color:var(--text);
   touch-action:manipulation}
 button:active{background:#3a3a40}
 button:disabled{opacity:.4}
 h3{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:12px 0 4px}
 #reaches{border:1px solid var(--line);border-radius:9px;overflow-y:auto;max-height:34vh}
 .reach{display:flex;align-items:center;gap:8px;padding:10px;border-bottom:1px solid var(--line)}
 .reach:last-child{border-bottom:0}
 .reach.sel{background:#22324f}
 .reach .tag{font-size:11px;color:var(--muted)}
 .reach .did{margin-left:auto;font-size:12px;color:#8fd19e;font-weight:600}
 .reach.off{opacity:.45}
 .reach.ruled{color:#bbb}
 .outs{display:grid;grid-template-columns:1fr 1fr;gap:6px}
 .outs button.on{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
 textarea{width:100%;min-height:54px;font-size:15px;font-family:inherit;border-radius:9px;border:1px solid #444;background:#000;color:var(--text);padding:8px}
 .final{flex:0 0 auto;display:flex;gap:8px;padding:8px 10px calc(8px + env(safe-area-inset-bottom));
   border-top:1px solid var(--line)}
 #needs{flex:1;background:#3b2f1f;border-color:#6b5230}
 #save{flex:2;background:var(--ok);border-color:var(--ok);color:#fff;font-weight:700}
 .bounds{font-size:13px;color:var(--muted);margin-top:4px}
 #toast{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);background:#333;color:#fff;padding:10px 16px;
   border-radius:20px;font-size:14px;opacity:0;transition:opacity .25s;pointer-events:none;z-index:20}
 #modal{position:fixed;inset:0;background:rgba(0,0,0,.65);display:none;align-items:center;justify-content:center;z-index:30}
 #modal .box{background:#222;border-radius:12px;padding:16px;width:min(92vw,420px);max-height:80vh;overflow:auto}
 #modal p{white-space:pre-wrap;margin:0 0 12px;line-height:1.35}
 .top{display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--muted)}
 .top a{color:var(--muted)}
 @media (orientation: landscape){
   #app{flex-direction:row}
   #stage{width:auto;flex:1 1 auto;height:100vh;height:100dvh}
   #panel{flex:0 0 min(44vw,380px);height:100vh;height:100dvh}
   .final button{padding:9px 6px}
 }
</style></head><body>
<div id="app">
 <div id="stage"><img id="frame" alt="">
  <div id="zoomhint">pinch or + / - to zoom, drag to move, double-tap to reset</div>
  <div id="zoombtns"><button id="zin" aria-label="Zoom in">+</button><button id="zout" aria-label="Zoom out">-</button><button id="zreset" aria-label="Fit"><span id="zlevel">1x</span></button></div>
 </div>
 <div id="panel">
  <div id="scroll">
  <div class="top"><span id="video"></span><a href="#" id="logout">log out</a></div>
  <div class="info"><span>Frame <b id="fno">-</b></span><span>Pellet <b id="pno">-</b></span><span id="seg"></span></div>
  <div class="sugg" id="sugg"></div>
  <div class="row">
   <button data-step="-10">-10</button><button data-step="-1">-1</button>
   <button id="play">Play</button>
   <button data-step="1">+1</button><button data-step="10">+10</button>
  </div>
  <h3>Reaches</h3>
  <div id="reaches"></div>
  <div class="row">
   <button id="did">This one did it</button>
  </div>
  <div class="row">
   <button id="starthere">Start here</button><button id="endhere">End here</button><button id="add">+</button>
  </div>
  <div class="bounds" id="bounds"></div>
  <h3>Outcome</h3>
  <div class="outs" id="outs"></div>
  <h3>Notes</h3>
  <textarea id="notes" placeholder="Optional notes for this pellet"></textarea>
  </div>
  <div class="final"><button id="needs">Needs desktop</button><button id="save">Save + Next</button></div>
 </div>
</div>
<div id="toast"></div>
<div id="modal"><div class="box"><p id="mtext"></p><div class="row" id="mbtns"></div></div></div>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const LABEL = {untouched:"Untouched", displaced_sa:"Displaced (in SA)", displaced_outside:"Displaced outside SA",
               retrieved:"Retrieved", abnormal:"Abnormal", triaged:"undecided"};
let S = null;            // the server's state for the pellet on screen
let cur = 0;             // frame shown
let selected = null;     // reach row selected: index, "typed" or "none"
let causal = null;       // {index:i} | {typed:[s,e]} | null
let bounds = null;       // {start,end} confirmed for the causal reach
let outcome = null;      // chosen outcome or null
let playing = null;
const cache = new Map();

let lastApi = Date.now();
const CLOSED = "The triage server has closed (30 minutes without use). Open Phone Triage again; answers already saved are kept.";
function api(path, body){
  const opt = body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json","X-Phone-Triage":"1"},
                                         body:JSON.stringify(body)};
  lastApi = Date.now();
  return fetch(path, opt).catch(() => { throw new Error(CLOSED); }).then(async r => {
    if (r.status === 401){ location.href = "/"; throw new Error("login"); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || ("Error " + r.status));
    return j;
  });
}
function toast(t){ const e=$("toast"); e.textContent=t; e.style.opacity=1; clearTimeout(toast.t); toast.t=setTimeout(()=>e.style.opacity=0,1800); }
function modal(text, buttons){
  return new Promise(res => {
    $("mtext").textContent = text; const b=$("mbtns"); b.innerHTML="";
    for (const [label, val] of buttons){ const x=document.createElement("button"); x.textContent=label;
      x.onclick=()=>{ $("modal").style.display="none"; res(val); }; b.appendChild(x); }
    $("modal").style.display="flex";
  });
}

// ---- frames ---------------------------------------------------------------
function url(n){ return "/frame/" + n + ".jpg"; }
function want(n){
  if (!S || n < S.start_frame || n > S.end_frame || cache.has(n)) return;
  const im = new Image(); im.src = url(n); cache.set(n, im);
  if (cache.size > 900){ const k = cache.keys().next().value; cache.delete(k); }
}
function preload(n, ahead){ for (let i=n-10;i<=n+ahead;i++) want(i); }
function show(n){
  if (!S) return;
  n = Math.max(S.start_frame, Math.min(S.end_frame, n|0)); cur = n;
  want(n); $("frame").src = cache.get(n).src;
  $("fno").textContent = n;
  preload(n, playing ? 90 : 30);
  renderBounds();
}
function step(d){ stop(); show(cur + d); }
function stop(){ if (playing){ clearInterval(playing); playing=null; $("play").textContent="Play"; } }
function play(){
  if (playing){ stop(); return; }
  $("play").textContent="Pause";
  playing = setInterval(() => {
    if (cur >= S.end_frame){ stop(); return; }
    const im = cache.get(cur+1);
    if (im && im.complete) show(cur+1); else want(cur+1);
  }, 1000 / (S.fps || 60));
}

// ---- pinch / drag / double-tap on the video only ---------------------------
// The +/- buttons are the fallback where two-finger pinch does not reach the
// browser (Remote Desktop sends one pointer); one finger or the mouse drags
// the picture while zoomed; the mouse wheel zooms too.
const Z = {s:1, x:0, y:0};
const ZMAX = 8;
function clampZ(){
  const st=$("stage"), W=st.clientWidth, H=st.clientHeight;
  Z.s = Math.max(1, Math.min(ZMAX, Z.s));
  Z.x = Math.min(0, Math.max(W - W*Z.s, Z.x)); Z.y = Math.min(0, Math.max(H - H*Z.s, Z.y));
}
function applyZ(){ clampZ(); $("frame").style.transform = `translate(${Z.x}px,${Z.y}px) scale(${Z.s})`;
  $("zlevel").textContent = Z.s > 1.001 ? (Math.round(Z.s*10)/10) + "x" : "1x"; }
function resetZ(){ Z.s=1; Z.x=0; Z.y=0; applyZ(); }
function zoomAt(factor, px, py){   // keep the picture point under (px,py) where it is
  const st=$("stage"); if (px===undefined){ px=st.clientWidth/2; py=st.clientHeight/2; }
  const s = Math.max(1, Math.min(ZMAX, Z.s*factor));
  const cx=(px-Z.x)/Z.s, cy=(py-Z.y)/Z.s; Z.s=s; Z.x=px-cx*s; Z.y=py-cy*s; applyZ();
}
$("zin").onclick = () => zoomAt(1.5);
$("zout").onclick = () => zoomAt(1/1.5);
$("zreset").onclick = resetZ;
window.addEventListener("resize", applyZ);                       // window or session resized
window.addEventListener("orientationchange", () => setTimeout(applyZ, 200));
(function(){
  const st = $("stage"); const pts = new Map(); let start=null; let lastTap=0;
  function mid(){ const a=[...pts.values()]; return {x:(a[0].x+a[1].x)/2, y:(a[0].y+a[1].y)/2,
                  d:Math.hypot(a[0].x-a[1].x, a[0].y-a[1].y)}; }
  st.addEventListener("wheel", e => { e.preventDefault();
    zoomAt(e.deltaY < 0 ? 1.25 : 1/1.25, e.offsetX, e.offsetY); }, {passive:false});
  st.addEventListener("pointerdown", e => { if (e.target.closest("#zoombtns")) return;
    st.setPointerCapture(e.pointerId);
    pts.set(e.pointerId, {x:e.offsetX, y:e.offsetY});
    if (pts.size===2){ const m=mid(); start={d:m.d, s:Z.s, x:Z.x, y:Z.y, mx:m.x, my:m.y}; }
    else if (pts.size===1){ start={px:e.offsetX, py:e.offsetY, x:Z.x, y:Z.y, moved:false}; } });
  st.addEventListener("pointermove", e => { if (!pts.has(e.pointerId)) return;
    pts.set(e.pointerId, {x:e.offsetX, y:e.offsetY});
    if (pts.size===2 && start && start.d){ const m=mid();
      const s = Math.max(1, Math.min(8, start.s * m.d / Math.max(1,start.d)));
      // keep the point under the fingers where it was
      const cx=(start.mx-start.x)/start.s, cy=(start.my-start.y)/start.s;
      Z.s=s; Z.x=m.x - cx*s; Z.y=m.y - cy*s; applyZ(); }
    else if (pts.size===1 && start && start.px!==undefined){
      const dx=e.offsetX-start.px, dy=e.offsetY-start.py;
      if (Math.abs(dx)+Math.abs(dy)>6) start.moved=true;
      if (Z.s>1){ Z.x=start.x+dx; Z.y=start.y+dy; applyZ(); } } });
  function up(e){ const wasOne = pts.size===1 && start && start.px!==undefined && !start.moved;
    pts.delete(e.pointerId);
    if (wasOne){ const t=Date.now(); if (t-lastTap<320){ resetZ(); lastTap=0; } else lastTap=t; }
    if (pts.size===1){ const p=[...pts.values()][0]; start={px:p.x, py:p.y, x:Z.x, y:Z.y, moved:true}; }
    else if (pts.size===0) start=null; }
  st.addEventListener("pointerup", up); st.addEventListener("pointercancel", up);
})();

// ---- reaches ---------------------------------------------------------------
function reachFrames(c){
  if (!c) return null;
  if (c.typed) return {start:c.typed[0], end:c.typed[1]};
  const r = S.reaches[c.index]; return {start:r.start, end:r.end};
}
function noReach(){ return S && S.no_reach_outcomes.indexOf(outcome) >= 0; }
function renderReaches(){
  const box=$("reaches"); box.innerHTML="";
  const off = noReach();
  const rows = [];
  rows.push({key:"none", label:"No reach - nothing acted on this pellet", tag:""});
  S.reaches.forEach(r => rows.push({key:r.index, label:`Reach ${r.reach_id ?? r.index}: ${r.start}-${r.end}`,
       tag: r.likely ? "nearest interaction" : (r.candidate ? "" : "ruled out as miss"), ruled: !r.candidate}));
  if (causal && causal.typed) rows.push({key:"typed", label:`Added reach: ${causal.typed[0]}-${causal.typed[1]}`, tag:"not detected"});
  for (const row of rows){
    const d=document.createElement("div"); d.className="reach";
    if (row.ruled) d.classList.add("ruled");
    if (off && row.key!=="none") d.classList.add("off");
    if (selected===row.key) d.classList.add("sel");
    const isCausal = (row.key==="none" && selected==="none") || (causal && ((causal.typed && row.key==="typed") ||
                     (!causal.typed && causal.index===row.key)));
    d.innerHTML = `<span>${row.label}</span>` + (row.tag?`<span class="tag">${row.tag}</span>`:"") +
                  (isCausal?`<span class="did">${row.key==="none"?"chosen":"did it"}</span>`:"");
    d.onclick = () => { if (off && row.key!=="none") return; selected=row.key; stop();
      if (row.key==="none"){ causal=null; bounds=null; }
      else { const f = row.key==="typed" ? reachFrames(causal) : S.reaches[row.key]; show(f.start); }
      renderReaches(); };
    box.appendChild(d);
  }
  $("did").disabled = off || selected===null || selected==="none";
  $("starthere").disabled = $("endhere").disabled = off;
  $("add").disabled = off;
  renderBounds();
}
function renderBounds(){
  const b=$("bounds");
  if (!causal){ b.textContent = "No reach named."; return; }
  const f = bounds || reachFrames(causal);
  b.textContent = `Causal reach frames: ${f.start} to ${f.end}` + (causal.typed ? " (added)" : "");
}
function makeCausal(key){
  if (key==="typed") return;
  causal = {index:key}; const r=S.reaches[key]; bounds = {start:r.start, end:r.end};
}
$("did").onclick = () => { if (selected===null || selected==="none") return; makeCausal(selected); renderReaches(); toast("Marked as the causal reach"); };
function setEdge(which){
  if (selected!==null && selected!=="none" && selected!=="typed" && !(causal && causal.index===selected)) makeCausal(selected);
  if (!causal){ toast("Pick a reach first, or + to add one"); return; }
  if (causal.typed){
    if (which==="start") causal.typed[0]=cur; else causal.typed[1]=cur;
    bounds = {start:causal.typed[0], end:causal.typed[1]};
  } else {
    bounds = bounds || reachFrames(causal);
    if (which==="start") bounds.start=cur; else bounds.end=cur;
  }
  renderReaches();
}
$("starthere").onclick = () => setEdge("start");
$("endhere").onclick = () => setEdge("end");
$("add").onclick = () => { const e=Math.min(S.end_frame, cur+10);
  causal = {typed:[cur, e]}; bounds = {start:cur, end:e}; selected="typed"; renderReaches();
  toast("Added a reach from frame " + cur + ": set its end with End here"); };

// ---- outcome -----------------------------------------------------------------
function renderOutcomes(){
  const box=$("outs"); box.innerHTML="";
  for (const o of S.outcome_choices){
    const b=document.createElement("button"); b.textContent=LABEL[o]||o; if (o===outcome) b.classList.add("on");
    b.onclick=()=>{ outcome = (outcome===o && S.outcome_required) ? null : o;
      if (noReach()){ causal=null; bounds=null; selected="none"; }
      renderOutcomes(); renderReaches(); };
    box.appendChild(b);
  }
}

// ---- pellet ------------------------------------------------------------------
function load(){
  stop();
  return api("/api/state").then(st => {
    S = st; cache.clear();
    if (st.done){ $("video").textContent=""; $("sugg").textContent=st.message; $("panel").querySelectorAll("button").forEach(b=>{ if(b.id!=="logout") b.disabled=true; });
      $("frame").removeAttribute("src"); $("pno").textContent="-"; $("fno").textContent="-"; return; }
    $("panel").querySelectorAll("button").forEach(b=>b.disabled=false);
    $("video").textContent = st.video;
    $("pno").textContent = st.pellet_index + " of " + st.pellet_count;
    $("seg").textContent = "seg #" + st.segment_num + " (" + st.start_frame + "-" + st.end_frame + ")";
    const algo = LABEL[st.algo_outcome] || st.algo_outcome || "no call";
    let rs = "no reach suggested";
    if (st.suggested_reach){ const r=st.suggested_reach; rs = `reach ${r.reach_id ?? "?"} (${r.start}-${r.end})` + (st.suggestion_is_algo_call ? "" : ", nearest the interaction"); }
    $("sugg").textContent = `Algorithm: outcome ${algo}; ${rs}` + (st.flag_reason ? ` - ${st.flag_reason}` : "") +
       (st.earlier && st.earlier.length ? `\nEarlier: ${st.earlier.join(" ")}` : "");
    outcome = st.outcome_preselected || null;
    causal = st.default_reach === null || st.default_reach === undefined ? null : {index: st.default_reach};
    bounds = causal ? reachFrames(causal) : null;
    selected = causal ? causal.index : (noReach() ? "none" : null);
    $("notes").value = "";
    resetZ(); renderOutcomes(); renderReaches(); show(st.opening_frame);
  }).catch(e => { if (e.message!=="login") modal(e.message, [["OK", 1]]); });
}
async function save(keep){
  if (S.outcome_required && !outcome){
    const go = await modal("No outcome picked: the pellet is saved as still open and stays in the queue.", [["Pick one", false], ["Save as open", true]]);
    if (!go) return;
  }
  const body = {segment_num:S.segment_num, outcome:outcome, notes:$("notes").value, keep:!!keep,
    reach: noReach() || !causal ? null : (causal.typed ? {typed:causal.typed.slice()} : {index:causal.index}),
    bounds: noReach() || !causal ? null : (bounds || reachFrames(causal))};
  $("save").disabled = true;
  try {
    const r = await api("/api/answer", body);
    if (r.ask){
      const k = await modal(r.ask, [["Take another look", false], ["Keep my answer", true]]);
      $("save").disabled = false; if (k) return save(true); return;
    }
    toast(r.answered ? "Saved" : "Saved - left open");
    for (const w of (r.warnings||[])) await modal(w, [["OK", 1]]);
    await load();
  } catch(e){ if (e.message!=="login") await modal(e.message, [["OK", 1]]); }
  $("save").disabled = false;
}
$("save").onclick = () => save(false);
$("needs").onclick = async () => {
  try { await api("/api/needs-desktop", {segment_num:S.segment_num}); toast("Left for the desktop"); await load(); }
  catch(e){ if (e.message!=="login") modal(e.message, [["OK",1]]); } };
$("play").onclick = play;
document.querySelectorAll("[data-step]").forEach(b => b.onclick = () => step(parseInt(b.dataset.step,10)));
$("logout").onclick = (e) => { e.preventDefault(); api("/api/logout", {}).finally(()=>location.href="/"); };
// The server closes after 30 minutes without a request (as the lab's tools
// do); warn 5 minutes before. Stepping through frames counts as use.
let warned = false; let lastInput = Date.now();
["pointerdown","keydown","wheel"].forEach(t => document.addEventListener(t, () => { lastInput = Date.now(); }, {capture:true, passive:true}));
setInterval(async () => {
  const now = Date.now();
  if (!warned && (playing || now - lastInput < 60*1000) && now - lastApi > 5*60*1000){
    api("/ping").catch(() => {}); return; }     // in use without new frames: tell the server
  if (warned || now - lastApi < 25*60*1000) return;
  warned = true;
  await modal("No use for 25 minutes: the triage server closes in 5 minutes. Choices not yet saved on this pellet would be lost.",
              [["Keep it open", 1]]);
  warned = false;
  api("/ping").catch(e => modal(e.message, [["OK", 1]]));
}, 30*1000);
load();
</script></body></html>
"""
