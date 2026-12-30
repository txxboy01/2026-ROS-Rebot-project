"use strict";
/* 상태 화면. 서버 이벤트(app/web/server.py 맨 위 설명)를 받아 그리고, 조작을 돌려보낸다. */

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const svg = (tag, attrs = {}, text) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text != null) n.textContent = text;
  return n;
};
const clock = (t) => new Date(t || Date.now()).toLocaleTimeString("en-GB");
const josa = (w, a, b) => { const c = w.charCodeAt(w.length - 1) - 0xac00; return w + (c >= 0 && c < 11172 && c % 28 ? a : b); };

const S = { live: false, state: "Idle", estop: false, objects: [], names: {}, layout: null, tools: [], caps: [], turns: [], cur: null, robot: {}, engine: {}, voice: false };

// ---------- 말로 바꾸기 ----------
const GESTURES = { greet: "인사하기", nod: "고개 끄덕이기", shake_head: "고개 젓기", wave: "손 흔들기" };
const TOOL_NAMES = {
  find_objects: "물체 찾기", pick_and_place: "물체 옮기기", tidy_up: "작업대 정리", hand_over: "물체 건네기",
  pick_from_slot: "칸에서 꺼내기", push: "물체 밀기", gesture: "몸짓", go_home: "대기 자세로 가기",
  ask_clarification: "되묻기", set_persona: "말투 바꾸기",
};
const nameOf = (id) => S.names[id] || "물체";
const placeOf = (p) => String(p || "").replace(/obj_\d+/g, nameOf);

function describe(name, a = {}) {
  switch (name) {
    case "find_objects": return "작업대에서 물체 찾기";
    case "pick_and_place": return `${josa(nameOf(a.target_id), "을", "를")} ${placeOf(a.place)}에 놓기`;
    case "tidy_up": return a.rule === "color" ? "색깔별로 정리하기" : "종류별로 정리하기";
    case "hand_over": return `${nameOf(a.target_id)} 건네기`;
    case "pick_from_slot": return /사용자/.test(a.place) ? `${a.slot}번 칸 물체 건네기` : `${a.slot}번 칸 물체를 ${a.place}에 놓기`;
    case "push": return `${nameOf(a.target_id)} 밀기`;
    case "gesture": return GESTURES[a.name] || "몸짓";
    case "set_persona": return `말투를 ${a.name}(으)로 바꾸기`;
    default: return TOOL_NAMES[name] || name;
  }
}

// ---------- 차례(명령 하나와 그 결과) ----------
function newTurn(ev, text) {
  S.cur = { t: ev.t, text, calls: [], replies: [], status: null, latency: null, asked: null };
  S.turns.push(S.cur);
  if (S.turns.length > 200) S.turns.shift();
  return S.cur;
}
const openTurn = (ev) => S.cur || newTurn(ev, null);

/** 이벤트를 차례에 반영한다. 화면이 바뀌어야 하면 true */
function fold(ev) {
  switch (ev.type) {
    case "listening":
      if (ev.active) { if (S.cur && S.cur.pending && !S.cur.calls.length && !S.cur.replies.length) S.turns.pop(); S.cur = null; }
      else newTurn(ev, null).pending = true;
      return true;
    case "stt":
      // 받아쓰기는 응답보다 늦게 올 수 있다. 이미 만들어 둔 차례에 채운다
      if (ev.source === "realtime" && S.cur && S.cur.pending) { S.cur.text = ev.text; S.cur.pending = false; }
      else newTurn(ev, ev.text);
      S.cur.stopWord = !!ev.stop_word;
      return true;
    case "tool_call":
      openTurn(ev).calls.push({ name: ev.name, args: ev.args || {}, label: describe(ev.name, ev.args) });
      S.cur.status = null;
      return true;
    case "llm":      // 말한 뒤에 도구를 더 부르면 아직 끝난 것이 아니다
      if (ev.calls && S.cur) S.cur.status = null;
      return !!ev.calls;
    case "robot_result": {
      const c = S.cur && S.cur.calls.find((c) => c.name === ev.name && c.ok === undefined);
      if (c) { c.ok = ev.ok; c.message = ev.message; }
      return !!c;
    }
    case "agent_reply": {
      const c = openTurn(ev);
      if (ev.text) c.replies.push({ t: ev.t, text: ev.text, options: ev.options || [] });
      c.status = ev.status; c.latency = ev.latency_s;
      return true;
    }
    case "estop":
      if (!S.cur || S.cur.status) newTurn(ev, null);
      S.cur.stopped = ev.source || "screen";
      return true;
    case "estop_release": S.cur = null; S.turns.push({ t: ev.t, note: "정지를 해제했습니다." }); return true;
    case "realtime_error": S.turns.push({ t: ev.t, note: `대화 서버 오류: ${ev.error || "알 수 없음"}`, bad: true }); return true;
  }
  return false;
}

function outcome(t) {
  if (t.stopped || t.status === "cancelled") return ["정지", "bad"];
  if (t.status === "rejected") return ["실행 안 함", "mid"];
  if (t.status === "error" || t.calls.some((c) => c.ok === false)) return ["실패", "bad"];
  if (t.status === "asked") return ["되물음", "mid"];
  if (t.status) return ["완료", "ok"];
  return ["진행 중", "run"];
}

// ---------- 대화 ----------
function lineNode(who, t, text, cls) {
  const n = el("div", "line " + cls);
  n.append(el("span", "who", who), el("time", "", clock(t)), el("p", "say", text));
  return n;
}
const STOP_FROM = { voice: "음성으로 정지했습니다.", realtime_stt: "음성으로 정지했습니다.", keyboard: "키보드로 정지했습니다.", screen: "화면에서 정지했습니다." };

function renderTalk() {
  const box = $("lines");
  const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  const out = [];
  if (!S.turns.length) {
    const w = el("div", "welcome");
    w.append(el("b", "", S.voice ? "말하거나 입력해서 시켜 보세요" : "무엇을 할까요?"),
      document.createTextNode(S.voice ? "말이 끝나면 바로 시작합니다. “멈춰”라고 하면 즉시 정지합니다." : "아래 예시를 누르거나 직접 입력하세요."));
    out.push(w);
  }
  S.turns.slice(-60).forEach((t, i, all) => {
    if (t.note) { out.push(el("p", t.bad ? "sys" : "sys calm", t.note)); return; }
    if (t.text) out.push(lineNode("나", t.t, t.text, "me"));
    else if (t.pending) { const n = lineNode("나", t.t, "받아쓰는 중", "me"); n.lastChild.classList.add("wait"); out.push(n); }
    const moves = t.calls.filter((c) => c.name !== "ask_clarification");
    if (moves.length) {
      const ul = el("ul", "acts");
      for (const c of moves) {
        const li = el("li"), done = c.ok !== undefined || c.name === "set_persona";
        li.append(el("span", "", c.label), done ? el("span", "res " + (c.ok === false ? "bad" : "ok"), c.ok === false ? "실패" : "완료")
          : el("span", "res " + (t.status ? "mid" : "run"), t.status ? "" : "진행 중"));
        ul.append(li);
      }
      out.push(ul);
    }
    t.replies.forEach((r, k) => {
      if (t.stopped && t.status === "cancelled" && k === t.replies.length - 1) return;
      const n = lineNode("로봇", r.t, r.text, "bot");
      if (r.options.length && i === all.length - 1 && k === t.replies.length - 1) {
        const o = el("div", "opts");
        for (const x of r.options) { const b = el("button", "", x); b.type = "button"; b.onclick = () => command(x); o.append(b); }
        n.append(o);
      }
      out.push(n);
    });
    if (t.stopped) out.push(el("p", "sys", STOP_FROM[t.stopped] || "정지했습니다."));
  });
  box.replaceChildren(...out);
  if (stick) box.scrollTop = box.scrollHeight;
}

// ---------- 작업 기록 ----------
function renderJobs() {
  const jobs = S.turns.filter((t) => !t.note && (t.text || t.calls.length || t.stopped));
  $("jobsEmpty").hidden = jobs.length > 0;
  $("jobRows").replaceChildren(...jobs.slice(-100).reverse().map((t) => {
    const tr = el("tr"), [label, cls] = outcome(t);
    const res = el("td"); res.append(el("span", "res " + cls, label));
    const why = t.calls.find((c) => c.ok === false && c.message);
    if (why && !t.stopped) res.append(el("span", "why", why.message.replace(/\s*\(python[^)]*\)/, "")));
    tr.append(el("td", "", clock(t.t)), el("td", "", t.text || (t.stopped ? "정지" : "음성 명령")),
      el("td", "", t.calls.filter((c) => c.name !== "find_objects").map((c) => c.label).join(", ") || "없음"),
      res, el("td", "num", t.status && t.latency >= 0.05 ? t.latency.toFixed(1) + "초" : ""));
    return tr;
  }));
  const ran = jobs.filter((t) => t.calls.some((c) => !["find_objects", "ask_clarification", "set_persona"].includes(c.name)) && t.status);
  const ok = ran.filter((t) => outcome(t)[1] === "ok");
  const lat = ok.map((t) => t.latency).filter(Boolean).sort((a, b) => a - b);
  $("summary").textContent = ran.length ? `로봇 작업 ${ran.length}건 중 ${ok.length}건 완료` + (lat.length ? `, 보통 ${lat[lat.length >> 1].toFixed(1)}초` : "") : "";
}

const HIDE_LOG = new Set(["snapshot", "joints", "world", "state", "engine", "speech_start", "speech_end"]);
function logRow(ev) {
  if (HIDE_LOG.has(ev.type)) return;
  const { t, type, ...rest } = ev, tr = el("tr");
  tr.append(el("td", "", clock(t)), el("td", "", type), el("td", "", Object.entries(rest).filter(([, v]) => v != null && v !== "" && !(Array.isArray(v) && !v.length))
    .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join("   ")));
  const body = $("logRows");
  body.prepend(tr);
  while (body.childElementCount > 300) body.lastChild.remove();
}

// ---------- 지금 상태 ----------
const HEAD = { Idle: "대기 중", Listening: "듣고 있습니다", Planning: "명령을 해석하고 있습니다", Confirm: "답을 기다리고 있습니다", Report: "응답하고 있습니다", EStop: "정지됨", SelfCheck: "로봇을 점검하고 있습니다" };
const ORDER = ["Listening", "Planning", "Executing", "Report"];
function renderNow() {
  document.body.dataset.state = S.state;
  document.body.classList.toggle("offline", !S.live);
  const t = S.cur, call = t && t.calls.filter((c) => c.name !== "find_objects").at(-1);
  let head = S.state === "Executing" ? (call ? call.label : "작업 중") : HEAD[S.state] || S.state, sub = "";
  if (S.state === "Idle") sub = S.voice ? "말하면 바로 듣기 시작합니다." : "입력창에 할 일을 적어 주세요.";
  else if (S.state === "Confirm") sub = t && t.replies.length ? t.replies.at(-1).text : "";
  else if (S.state === "EStop") sub = "새 명령을 받지 않습니다.";
  else if (S.state !== "Listening" && S.state !== "SelfCheck" && t && t.text) sub = `“${t.text}”`;
  if (!S.live) { head = "연결이 끊겼습니다"; sub = "서버에 다시 연결하는 중입니다."; }
  $("headline").textContent = head;
  $("subline").textContent = sub;
  const at = S.live ? ORDER.indexOf(S.state === "Confirm" ? "Report" : S.state) : -1;
  [...$("steps").children].forEach((li, i) => { li.className = i === at ? "on" : i < at ? "past" : ""; i === at ? li.setAttribute("aria-current", "step") : li.removeAttribute("aria-current"); });

  const stopped = S.estop, n = $("notice");
  n.hidden = S.live && !stopped;
  $("releaseBtn").hidden = !S.live || !stopped;
  $("releaseBtn").disabled = S.state === "SelfCheck";
  if (!S.live) { $("noticeTitle").textContent = "이 화면으로는 로봇을 멈출 수 없습니다."; $("noticeText").textContent = "급하면 로봇 전원을 직접 끄세요."; }
  else if (stopped) { $("noticeTitle").textContent = "로봇을 정지했습니다."; $("noticeText").textContent = S.checkError || "주변이 안전한지 확인한 뒤 해제하세요. 하던 작업은 이어서 하지 않습니다."; }
  $("stopBtn").disabled = !S.live;
  for (const b of document.querySelectorAll(".tries button, .opts button, #persona, #resetBtn, #camera, #pttBtn")) b.disabled = !S.live || (b.id !== "persona" && (stopped || ["Planning", "Executing"].includes(S.state)));
  syncSend();
}

function renderInfo() {
  const r = S.robot, e = S.engine;
  $("robotInfo").textContent = !S.live ? "연결 끊김" : r.mock ? "가상 작업대" : [r.label, r.port].filter(Boolean).join(", ");
  $("engineInfo").textContent = !S.live ? "연결 끊김" : e.connected ? e.label : `${e.label}, 연결 안 됨`;
  $("engineInfo").title = e.model || "";
  $("engineInfo").className = S.live && e.connected ? "" : "bad";
  $("robotInfo").className = S.live ? "" : "bad";
  $("micInfo").textContent = S.voice ? "켜짐" : "꺼짐, 글자로만 입력";
  $("mockBox").hidden = !r.mock;
  $("camera").checked = S.caps.includes("vision.top");
  $("tools").replaceChildren(...S.tools.map((t) => el("li", "", TOOL_NAMES[t] || t)));
  const seen = S.tools.includes("find_objects");
  const tries = seen ? ["드라이버 건네줘", "파란 블록 2번 칸에 놔줘", "색깔별로 정리해", "손 흔들어"] : ["1번 칸 거 줘", "2번 칸 거 3번 칸에 놔줘", "손 흔들어", "제자리로 가"];
  $("tries").replaceChildren(...tries.map((x) => { const b = el("button", "", x); b.type = "button"; b.onclick = () => command(x); return b; }));
}

// ---------- 작업대 그림 (mm. 화면 위쪽이 로봇 앞쪽) ----------
const px = (y) => -y, py = (x) => -x;
let G = {};
function buildBench() {
  const L = S.layout, root = $("bench");
  const slots = Object.entries(L.slots), ys = slots.map(([, p]) => p[1]).sort((a, b) => a - b);
  const gap = Math.min(...ys.slice(1).map((y, i) => y - ys[i]), 120);
  const w = Math.min(96, Math.max(30, gap - 8)), tight = w < 60, h = tight ? 42 : 60;
  // 넓은 화면에서도 작업 구역이 가운데 오게, 배치에서 보이는 범위를 정한다
  const pts = [...slots.map(([, p]) => p), L.pad, L.home], xs = pts.map((p) => p[0]);
  const top = Math.max(...xs, 300) + 62, half = Math.max(...pts.map((p) => Math.abs(p[1])), 120) + 80;
  root.setAttribute("viewBox", `${-half} ${-top} ${half * 2} ${top + 48}`);
  root.replaceChildren();
  for (const r of [100, 200, 300, 400]) {
    root.append(svg("circle", { class: "ring", r, "vector-effect": "non-scaling-stroke" }));
    if (r < top - 20) root.append(svg("text", { x: -r * Math.sin(1.22), y: -r * Math.cos(1.22) + 4 }, r / 10 + "cm"));
  }
  G.slots = {};
  for (const [name, [x, y]] of slots) {
    G.slots[name] = svg("rect", { class: "slot", x: px(y) - w / 2, y: py(x) - h / 2, width: w, height: h, rx: 4, "vector-effect": "non-scaling-stroke" });
    root.append(G.slots[name], svg("text", { class: "slotname", x: px(y), y: py(x) - h / 2 - 7 }, tight ? name.replace(/번 칸/, "번") : name));
  }
  const [hx, hy] = L.pad, pw = tight ? 42 : 68, ph = tight ? 32 : 48;
  G.pad = svg("rect", { class: "slot", x: px(hy) - pw / 2, y: py(hx) - ph / 2, width: pw, height: ph, rx: ph / 2, "stroke-dasharray": "5 4", "vector-effect": "non-scaling-stroke" });
  root.append(G.pad, svg("text", { class: "slotname", x: px(hy), y: py(hx) + (tight ? -ph / 2 - 7 : 40) }, "건네는 곳"));
  G.objs = svg("g"); G.arm = svg("g"); G.held = svg("g");
  root.append(G.objs, G.arm, G.held);
  G.pos = { x: L.home[0], y: L.home[1], g: 1 };
  drawArm(); drawObjects();
}

function shape(o) {
  const g = svg("g"), c = `var(--o-${o.color})`;
  if (o.kind === "ball") g.append(svg("circle", { r: 13, fill: c }));
  else if (o.kind === "screwdriver") g.append(svg("rect", { x: -5, y: 0, width: 10, height: 21, rx: 3.5, fill: c }), svg("rect", { x: -1.8, y: -22, width: 3.6, height: 23, fill: "var(--o-gray)" }));
  else if (o.kind === "wrench") g.append(svg("path", { d: "M-3-8a9 9 0 0 1-5-13l5 5h6l5-5a9 9 0 0 1-5 13V20a3 3 0 0 1-6 0Z", fill: c }));
  else g.append(svg("rect", { x: -12, y: -12, width: 24, height: 24, rx: 2.5, fill: c }));
  return g;
}
function drawObjects() {
  if (!G.objs) return;
  const crowd = {};
  for (const o of S.objects) if (o.slot) crowd[o.slot] = (crowd[o.slot] || 0) + 1;
  G.objs.replaceChildren(...S.objects.filter((o) => o.id !== G.hold).map((o) => {
    const g = shape(o);
    if (crowd[o.slot] > 1) g.setAttribute("transform", `translate(${px(o.y)} ${py(o.x)}) scale(.72)`);
    else { g.setAttribute("transform", `translate(${px(o.y)} ${py(o.x)})`); if (!o.slot) g.append(svg("text", { class: "oname", y: 33 }, o.name)); }
    g.append(svg("title", {}, o.name));
    return g;
  }));
  const held = S.objects.find((o) => o.id === G.hold);
  G.held.replaceChildren(...(held ? [shape(held)] : []));
  placeHeld();
}
const placeHeld = () => G.held.setAttribute("transform", `translate(${px(G.pos.y)} ${py(G.pos.x)})`);
function drawArm() {
  const { x, y, g } = G.pos, len = Math.hypot(x, y), deg = -Math.atan2(y, x) * 180 / Math.PI;
  const wrist = Math.max(40, len - 34), elbow = wrist * 0.52, j = 7 + g * 8;
  G.arm.setAttribute("transform", `rotate(${deg})`);
  G.arm.replaceChildren(
    svg("rect", { class: "link", x: -27, y: -20, width: 54, height: 48, rx: 6 }),
    svg("path", { class: "link", d: `M-13 0L-9 ${-elbow}H9L13 0Z` }),
    svg("path", { class: "fore", d: `M-8 ${-elbow}L-6 ${-wrist}H6L8 ${-elbow}Z` }),
    svg("path", { class: "jaw", d: `M-4 ${-wrist}L${-j} ${-wrist - 13}V${-len - 5}M4 ${-wrist}L${j} ${-wrist - 13}V${-len - 5}` }),
    ...[[0, 11], [elbow, 10], [wrist, 7]].map(([d, r]) => svg("circle", { class: "joint", cy: -d, r })));
}

// 서버는 지나갈 위치를 한꺼번에 보낸다. 차례로 이어서 움직인다
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let queue = [], moving = false, nextWorld = null;
function hot(p) {
  const near = (q) => p && Math.hypot(p.x - q[0], p.y - q[1]) < 45;
  let best = null, bd = 1e9;
  for (const [n, q] of Object.entries(S.layout.slots)) { const d = p ? Math.hypot(p.x - q[0], p.y - q[1]) : 1e9; if (d < bd) { bd = d; best = n; } }
  for (const n in G.slots) G.slots[n].classList.toggle("hot", n === best && near(S.layout.slots[n]));
  G.pad.classList.toggle("hot", !!near(S.layout.pad));
}
function step() {
  if (!queue.length) {
    moving = false; G.hold = null; hot(null);
    if (nextWorld) { S.objects = nextWorld; nextWorld = null; }
    drawObjects();
    return;
  }
  moving = true;
  const k = queue.shift(), a = { ...G.pos }, b = { x: k.x_mm, y: k.y_mm, g: k.gripper };
  const slow = S.robot.mock ? 1 : 5;       // 실제 팔은 훨씬 천천히 움직인다
  const ms = calm.matches ? 0 : Math.max(180, Math.hypot(a.x - b.x, a.y - b.y) * 2.4) * slow;
  if (k.hold !== G.hold) { G.hold = k.hold || null; drawObjects(); }
  hot(b);
  if (document.hidden) { G.run = null; G.pos = b; drawArm(); placeHeld(); return step(); }   // 가려진 탭에서는 그림이 멈춘다
  const t0 = performance.now(), id = (G.run = {});
  const tick = (now) => {
    if (G.run !== id) return;
    const p = ms ? Math.min(1, (now - t0) / ms) : 1, e = p * p * (3 - 2 * p);
    G.pos = { x: a.x + (b.x - a.x) * e, y: a.y + (b.y - a.y) * e, g: a.g + (b.g - a.g) * e };
    drawArm(); placeHeld();
    p < 1 ? requestAnimationFrame(tick) : step();
  };
  requestAnimationFrame(tick);
}
function freeze() { queue = []; G.run = null; moving = false; hot(null); }

// ---------- 서버 ----------
let ws, retry = 0;
const send = (m) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); };
function command(text) { text = text.trim(); if (text) send({ type: "command", text }); }

function onSnapshot(m) {
  Object.assign(S, { live: true, state: m.state, estop: m.estop, layout: m.layout, tools: m.tools, caps: m.capabilities, robot: m.robot, engine: m.engine, voice: m.voice, turns: [], cur: null, checkError: "" });
  setObjects(m.objects);
  $("persona").replaceChildren(...m.personas.map((p) => new Option(p, p, false, p === m.persona)));
  $("pttBtn").hidden = !m.ptt;
  $("logRows").replaceChildren();
  for (const e of m.history) { fold(e); logRow(e); }
  G.run = null; G.hold = null; queue = []; moving = false; nextWorld = null;
  buildBench(); renderInfo(); renderTalk(); renderJobs(); renderNow();
  $("lines").scrollTop = $("lines").scrollHeight;
}
function setObjects(list) { S.objects = list; for (const o of list) S.names[o.id] = o.name; }

function onEvent(m) {
  if (m.type === "snapshot") return onSnapshot(m);
  logRow(m);
  switch (m.type) {
    case "state": S.state = m.state; break;
    case "joints": if (!S.estop) { queue.push(m); if (!moving) step(); } return;
    case "world":
      for (const o of m.objects) S.names[o.id] = o.name;
      if (moving) nextWorld = m.objects; else { S.objects = m.objects; drawObjects(); }
      return;
    case "engine": S.engine = m; renderInfo(); break;
    case "toolbox": S.caps = m.capabilities; S.tools = m.tools; renderInfo(); break;
    case "persona": $("persona").value = m.name; break;
    case "estop": S.estop = true; S.checkError = ""; freeze(); break;
    case "estop_release": S.estop = false; if (S.layout) { queue.push({ x_mm: S.layout.home[0], y_mm: S.layout.home[1], gripper: 1 }); step(); } break;
    case "selfcheck": S.checkError = m.ok ? "" : `해제하지 못했습니다. ${m.error || "로봇이 응답하지 않습니다."}`; break;
  }
  if (fold(m)) { renderTalk(); renderJobs(); }
  renderNow();
}

function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${document.body.dataset.ws}`);
  ws.onmessage = (e) => { retry = 0; onEvent(JSON.parse(e.data)); };
  ws.onclose = () => {
    S.live = false; if (S.layout) freeze();
    renderInfo(); renderNow();
    setTimeout(connect, Math.min(4000, 500 * 2 ** retry++));
  };
}

// ---------- 조작 ----------
const STOP_WORD = /멈춰|정지|스톱|그만/;
const blocked = () => !S.live || (["Planning", "Executing", "SelfCheck"].includes(S.state) && !STOP_WORD.test($("text").value.replace(/ /g, "")));
const syncSend = () => { document.querySelector(".send").disabled = blocked(); };
$("text").oninput = syncSend;
$("form").onsubmit = (e) => { e.preventDefault(); if (blocked()) return; command($("text").value); $("text").value = ""; };
$("stopBtn").onclick = () => send({ type: "stop", source: "screen" });
$("releaseBtn").onclick = () => send({ type: "release" });
$("persona").onchange = (e) => send({ type: "persona", name: e.target.value });
$("camera").onchange = (e) => send({ type: "camera", top: e.target.checked });
$("resetBtn").onclick = () => send({ type: "reset" });

const ptt = $("pttBtn");
const press = (down) => { if (ptt.classList.contains("down") === down) return; ptt.classList.toggle("down", down); ptt.textContent = down ? "듣는 중" : "누르고 말하기"; send({ type: "ptt", down }); };
ptt.onpointerdown = (e) => { ptt.setPointerCapture(e.pointerId); press(true); };
ptt.onpointerup = ptt.onpointercancel = () => press(false);

let lastSpace = 0;
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat || e.target.closest("input[type=text]")) return;
  const now = performance.now();
  if (now - lastSpace < 500) { e.preventDefault(); send({ type: "stop", source: "keyboard" }); lastSpace = 0; }
  else lastSpace = now;
});

const tabs = [["tabJobs", "jobs"], ["tabLog", "log"]];
function pick(i) { tabs.forEach(([b, p], k) => { $(b).setAttribute("aria-selected", k === i); $(b).tabIndex = k === i ? 0 : -1; $(p).hidden = k !== i; }); }
tabs.forEach(([b], i) => {
  $(b).onclick = () => pick(i);
  $(b).onkeydown = (e) => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") { pick(1 - i); $(tabs[1 - i][0]).focus(); } };
});

const saved = document.documentElement.dataset.theme || "";
for (const r of document.querySelectorAll("#theme input")) {
  r.checked = r.value === saved;
  r.onchange = () => {
    if (r.value) document.documentElement.dataset.theme = r.value; else delete document.documentElement.dataset.theme;
    try { r.value ? localStorage.setItem("theme", r.value) : localStorage.removeItem("theme"); } catch {}
  };
}
document.addEventListener("visibilitychange", () => { if (document.hidden && moving) { G.run = null; step(); } });
connect();
