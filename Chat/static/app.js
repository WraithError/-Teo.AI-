// Chat client. Plain JS, no dependencies. n = number of DOM messages / users.

const MAX_DOM_MESSAGES = 300;
const RETRY_MIN_MS = 1000;
const RETRY_MAX_MS = 15000;
const NEAR_BOTTOM_PX = 80;

const $ = (id) => document.getElementById(id); // time: O(1), space: O(1)

const el = {
  log: $("log"), users: $("users"), count: $("count"), status: $("status"),
  composer: $("composer"), text: $("text"), send: $("send"),
  join: $("join"), joinForm: $("join-form"), name: $("name"),
  joinError: $("join-error"), joinBtn: $("join-btn"),
};

const session = {
  socket: null,
  name: null,        // confirmed by the server's "welcome"
  joined: false,
  stopped: false,    // true after a fatal rejection: never auto-reconnect
  retryMs: RETRY_MIN_MS,
  retryTimer: null,
};

function setStatus(state, label) { // time: O(1), space: O(1)
  el.status.dataset.state = state;
  el.status.textContent = label;
}

function setComposerEnabled(on) { // time: O(1), space: O(1)
  el.text.disabled = !on;
  el.send.disabled = !on;
  if (on) el.text.focus();
}

function showJoin(message = "") { // time: O(1), space: O(1)
  el.join.hidden = false;
  el.joinError.textContent = message;
  el.joinBtn.disabled = false;
  setComposerEnabled(false);
  el.name.focus();
}

function hideJoin() { // time: O(1), space: O(1)
  el.join.hidden = true;
  el.joinError.textContent = "";
}

async function loadLimits() { // time: O(1), space: O(1)
  try {
    const res = await fetch("/limits");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const limits = await res.json();
    el.name.minLength = limits.nameMin;
    el.name.maxLength = limits.nameMax;
    el.text.maxLength = limits.textMax;
  } catch (err) {
    el.joinBtn.disabled = true; // fail fast: a half-working page is worse than a clear message
    el.joinError.textContent = "Server unreachable. Refresh the page.";
  }
}

function append(node) { // time: O(1) amortised, space: O(1)
  const nearBottom =
    el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight < NEAR_BOTTOM_PX;
  el.log.appendChild(node);
  while (el.log.children.length > MAX_DOM_MESSAGES) el.log.firstElementChild.remove();
  if (nearBottom) el.log.scrollTop = el.log.scrollHeight;
}

function formatTime(iso) { // time: O(1), space: O(1)
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? ""
    : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function renderMessage(ev) { // time: O(L), space: O(L)
  const box = document.createElement("div");
  box.className = ev.user === session.name ? "msg own" : "msg";
  const meta = document.createElement("div");
  meta.className = "meta";
  const who = document.createElement("strong");
  who.textContent = ev.user;
  meta.append(who, ` ${formatTime(ev.time)}`);
  const body = document.createElement("p");
  body.textContent = ev.text; // textContent, never innerHTML: user input can't inject markup
  box.append(meta, body);
  append(box);
}

function renderNote(text, warn = false) { // time: O(L), space: O(L)
  const note = document.createElement("div");
  note.className = warn ? "note warn" : "note";
  note.textContent = text;
  append(note);
}

function renderUsers(names) { // time: O(n), space: O(n)
  if (!Array.isArray(names)) return;
  const items = names.map((name) => {
    const li = document.createElement("li");
    li.textContent = name;
    if (name === session.name) li.className = "me";
    return li;
  });
  el.users.replaceChildren(...items);
  el.count.textContent = String(items.length);
}

function onWelcome(ev) { // time: O(1), space: O(1)
  session.name = ev.name;
  session.joined = true;
  session.retryMs = RETRY_MIN_MS;
  hideJoin();
  setStatus("online", "online");
  setComposerEnabled(true);
}

function onError(ev) { // time: O(1), space: O(1)
  if (ev.fatal) {
    session.stopped = true;
    session.joined = false;
    showJoin(ev.message);
  } else {
    renderNote(ev.message, true);
  }
}

function handleEvent(ev) { // time: O(n), space: O(n)
  if (!ev || typeof ev !== "object") return;
  switch (ev.type) {
    case "welcome":  onWelcome(ev); break;
    case "message":  renderMessage(ev); break;
    case "presence": renderNote(ev.text); renderUsers(ev.users); break;
    case "error":    onError(ev); break;
    default: break; // unknown event types are ignored, not fatal
  }
}

function onSocketMessage(socket, event) { // time: O(n), space: O(n)
  if (socket !== session.socket) return; // stale socket
  try {
    handleEvent(JSON.parse(event.data));
  } catch (err) {
    console.error("Bad event from server", err);
  }
}

function scheduleRetry() { // time: O(1), space: O(1)
  setStatus("connecting", "reconnecting…");
  session.retryTimer = setTimeout(() => connect(session.name), session.retryMs);
  session.retryMs = Math.min(session.retryMs * 2, RETRY_MAX_MS);
}

function onSocketClose(socket) { // time: O(1), space: O(1)
  if (socket !== session.socket) return; // stale socket
  session.socket = null;
  setComposerEnabled(false);
  if (session.stopped) return; // rejection already shown
  if (!session.joined) {
    setStatus("offline", "offline");
    showJoin("Could not connect. Please try again.");
    return;
  }
  scheduleRetry();
}

function connect(name) { // time: O(1), space: O(1)
  clearTimeout(session.retryTimer);
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws?username=${encodeURIComponent(name)}`;
  const socket = new WebSocket(url);
  session.socket = socket;
  setStatus("connecting", session.joined ? "reconnecting…" : "connecting…");
  socket.addEventListener("message", (event) => onSocketMessage(socket, event));
  socket.addEventListener("close", () => onSocketClose(socket));
}

function onJoinSubmit(event) { // time: O(1), space: O(1)
  event.preventDefault();
  const name = el.name.value.trim();
  if (!name) {
    el.joinError.textContent = "Enter a name.";
    return;
  }
  el.joinBtn.disabled = true;
  el.joinError.textContent = "";
  session.stopped = false;
  session.joined = false;
  session.name = name;
  connect(name);
}

function onSend(event) { // time: O(L), space: O(L)
  event.preventDefault();
  const text = el.text.value.trim();
  if (!text) return;
  const socket = session.socket;
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    renderNote("Not connected. Your message was not sent.", true);
    return; // keep the typed text so nothing is lost
  }
  socket.send(JSON.stringify({ type: "message", text }));
  el.text.value = "";
}

el.joinForm.addEventListener("submit", onJoinSubmit);
el.composer.addEventListener("submit", onSend);
loadLimits();
