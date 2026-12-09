"use strict";

const $ = selector => document.querySelector(selector);
const model = $("#model"), auth = $("#auth"), key = $("#key"), status = $("#status");
const transcript = $("#messages"), input = $("#message"), send = $("#send"), stop = $("#stop"), reset = $("#new-chat");
const messages = [];
let apiKey = sessionStorage.getItem("basalt.key") || "";
let active = null;

async function request(path, options, token = apiKey) {
  const headers = new Headers(options?.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    if (response.status === 401) auth.hidden = false;
    throw new Error((await response.json()).error.message);
  }
  return response;
}

function controls() {
  const busy = Boolean(active);
  auth.querySelector("button").disabled = model.disabled = input.disabled = busy;
  send.disabled = busy || !model.value;
  stop.hidden = !busy;
  reset.disabled = busy || messages.length === 0;
}

async function loadModels(token) {
  model.replaceChildren();
  status.textContent = "Connecting";
  controls();
  try {
    const { data } = await (await request("v1/models", {}, token)).json();
    model.replaceChildren(...data.map(({ id }) => new Option(id, id)));
    apiKey = token;
    if (apiKey) sessionStorage.setItem("basalt.key", apiKey);
    key.value = "";
    auth.hidden = true;
    status.textContent = data.length ? "Ready" : "No models available";
  } catch (error) {
    status.textContent = error.message;
  }
  controls();
}

function addTurn(role, content) {
  const row = document.createElement("article"), heading = document.createElement("h2");
  row.className = "chat-turn";
  row.dataset.role = role;
  heading.textContent = role === "user" ? "You" : "Basalt";
  const body = document.createElement("p");
  const text = document.createTextNode(content);
  body.append(text);
  row.append(heading, body);
  transcript.append(row);
  return { row, text };
}

async function streamReply(body, accept) {
  let finished = false;
  const parse = createSseParser(data => {
    if (data === "[DONE]") { finished = true; return; }
    const event = JSON.parse(data);
    if (event.error) throw new Error(event.error.message);
    accept(event.choices[0].delta);
  });
  const decoder = new TextDecoder();
  for await (const bytes of body) {
    parse(decoder.decode(bytes, { stream: true }));
    if (finished) return;
  }
  throw new Error("Connection closed before the reply finished");
}

$("#composer").onsubmit = async event => {
  event.preventDefault();
  const content = input.value.trim();
  if (!content || send.disabled) return;

  const user = { role: "user", content }, assistant = { role: "assistant", content: "" };
  const userTurn = addTurn(user.role, user.content), answerTurn = addTurn(assistant.role, "");
  const scrollDown = () => { transcript.scrollTop = transcript.scrollHeight; };
  scrollDown();
  input.value = "";
  active = new AbortController();
  controls();
  status.textContent = "Waiting for reply";
  try {
    const response = await request("v1/chat/completions", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: active.signal,
      body: JSON.stringify({ model: model.value, messages: [...messages, user], stream: true }),
    });
    await streamReply(response.body, delta => {
      if (delta.content) {
        const atEnd = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 32;
        assistant.content += delta.content;
        answerTurn.text.appendData(delta.content);
        if (atEnd) scrollDown();
        if (status.textContent !== "Answering") status.textContent = "Answering";
      } else if (delta.reasoning_content && !assistant.content && status.textContent !== "Thinking") {
        status.textContent = "Thinking";
      }
    });
    status.textContent = assistant.content ? "Ready" : "No answer was generated";
  } catch (error) {
    status.textContent = active.signal.aborted ? "Stopped" : error.message;
  } finally {
    if (assistant.content) messages.push(user, assistant);
    else {
      userTurn.row.remove();
      answerTurn.row.remove();
      input.value = user.content;
    }
    active = null;
    controls();
    input.focus();
  }
};

auth.onsubmit = event => { event.preventDefault(); loadModels(key.value.trim()); };
stop.onclick = () => active.abort();
reset.onclick = () => { messages.length = 0; transcript.replaceChildren(); status.textContent = "Ready"; controls(); input.focus(); };
loadModels(apiKey);
