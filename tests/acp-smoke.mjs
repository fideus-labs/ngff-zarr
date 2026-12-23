#!/usr/bin/env node
// acp-smoke.mjs — minimal Agent Client Protocol client used to verify that an
// ACP agent (Claude Code or Codex) starts inside the fidfab image, negotiates
// the protocol, and (when credentials are present) answers a prompt.
//
// Usage:
//   node acp-smoke.mjs [--handshake-only] [--expect-command <name>] [--expect-session-model]
//                      [--timeout <s>] -- <agent command> [args...]
//
// --expect-command opens a session, also with --handshake-only, and fails unless the
// agent offers that slash command in it (a skill of an installed plugin, for example).
// --expect-session-model fails a prompt unless the model the session's row names ("Opus 5.6")
// answered it and no other version of its family did (claude-opus-5-5), by the models the
// agent says answered (Claude's adapter: `_meta.quota.model_usage`). Claude Code that the API
// refuses a model goes on to an older one, and the turn succeeds all the same. Claude's
// names only.
//
// Exit codes: 0 ok, 1 protocol/handshake failure or a missing command, 2 prompt failed
// or wrong answer, 3 timeout.
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";

const argv = process.argv.slice(2);
let handshakeOnly = false;
let expectCommand = "";
let expectSessionModel = false;
let timeoutSec = 180;
const sep = argv.indexOf("--");
const opts = sep >= 0 ? argv.slice(0, sep) : argv;
const cmd = sep >= 0 ? argv.slice(sep + 1) : [];
for (let i = 0; i < opts.length; i++) {
  if (opts[i] === "--handshake-only") handshakeOnly = true;
  else if (opts[i] === "--expect-command") expectCommand = opts[++i];
  else if (opts[i] === "--expect-session-model") expectSessionModel = true;
  else if (opts[i] === "--timeout") timeoutSec = Number(opts[++i]);
}
if (cmd.length === 0) {
  console.error("usage: acp-smoke.mjs [--handshake-only] [--expect-command name] [--expect-session-model] [--timeout s] -- <command> [args]");
  process.exit(64);
}

// Why the models that answered are not the one the session's row `shown` names, or "". The row
// "Opus 5.6" is claude-opus-5-6 (a date such as -20261201 or a suffix such as [1m] aside), and
// so is "Opus 5.6 (1M context)", the adapter's row for a pin such as claude-opus-5-6[1m].
function modelMismatch(shown, answered) {
  const row = /^([A-Za-z]+) (\d+(?:\.\d+)*)(?:\s+\(\d+[mk] context\))?$/i.exec(shown ?? "");
  if (!row) return `the session's model row ${JSON.stringify(shown ?? "")} names no model and version`;
  if (answered.length === 0) return "the agent does not say which model answered";
  const family = answered
    .map((id) => /^claude-([a-z]+)-(\d+(?:-\d+)*?)(?:-\d{8})?(?:\[[^\]]*\])?$/.exec(id))
    .filter((id) => id && id[1] === row[1].toLowerCase());
  const same = family.filter((id) => id[2].replaceAll("-", ".") === row[2]);
  if (same.length > 0 && same.length === family.length) return "";
  return `the session shows ${shown}, but ${answered.join(", ")} answered`;
}

const MAGIC = "FIDFAB_ACP_OK";
const child = spawn(cmd[0], cmd.slice(1), { stdio: ["pipe", "pipe", "inherit"], cwd: process.cwd() });
const rl = createInterface({ input: child.stdout });
let nextId = 1;
const pending = new Map();
let agentText = "";
let commands = [];

function send(obj) {
  child.stdin.write(JSON.stringify(obj) + "\n");
}
function request(method, params) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, method });
    send({ jsonrpc: "2.0", id, method, params });
  });
}
rl.on("line", (line) => {
  let msg;
  try { msg = JSON.parse(line); } catch { return; }
  if (msg.id !== undefined && (msg.result !== undefined || msg.error !== undefined) && pending.has(msg.id)) {
    const p = pending.get(msg.id); pending.delete(msg.id);
    msg.error ? p.reject(new Error(`${p.method}: ${JSON.stringify(msg.error)}`)) : p.resolve(msg.result);
    return;
  }
  if (msg.method === "session/update") {
    const u = msg.params?.update;
    if (u?.sessionUpdate === "agent_message_chunk" && u.content?.type === "text") agentText += u.content.text;
    if (u?.sessionUpdate === "available_commands_update") commands = (u.availableCommands ?? []).map((c) => c.name);
    return;
  }
  if (msg.method === "session/request_permission" && msg.id !== undefined) {
    // Inside the sandbox every tool call is allowed; pick the first "allow" option.
    const options = msg.params?.options ?? [];
    const allow = options.find((o) => /allow/i.test(o.kind ?? o.optionId ?? "")) ?? options[0];
    send({ jsonrpc: "2.0", id: msg.id, result: { outcome: { outcome: "selected", optionId: allow?.optionId } } });
    return;
  }
  if (msg.id !== undefined && msg.method) {
    // Unknown request from the agent (e.g. fs/*): refuse politely.
    send({ jsonrpc: "2.0", id: msg.id, error: { code: -32601, message: `unsupported: ${msg.method}` } });
  }
});

const timer = setTimeout(() => { console.error(`acp-smoke: timeout after ${timeoutSec}s`); child.kill("SIGKILL"); process.exit(3); }, timeoutSec * 1000);
child.on("exit", (code) => { if (!done) { console.error(`acp-smoke: agent exited early with code ${code}`); process.exit(1); } });
let done = false;

try {
  const init = await request("initialize", {
    protocolVersion: 1,
    clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
    clientInfo: { name: "fidfab-acp-smoke", version: "0.1.0" },
  });
  console.log(`acp-smoke: initialized protocolVersion=${init.protocolVersion} agent=${JSON.stringify(init.agentInfo ?? init.agentCapabilities ?? {}).slice(0, 200)}`);
  if (handshakeOnly && !expectCommand) { done = true; clearTimeout(timer); child.kill(); process.exit(0); }

  const session = await request("session/new", { cwd: process.cwd(), mcpServers: [] });
  console.log(`acp-smoke: session ${session.sessionId}`);
  // Which model the session runs, as the agent names it (Claude's adapter: the CLI's row).
  const model = session.configOptions?.find((o) => o.category === "model");
  const row = model?.options?.find((o) => o.value === model.currentValue);
  if (model) console.log(`acp-smoke: model ${model.currentValue}${row?.name ? ` (${row.name})` : ""}`);
  if (expectCommand) {
    // The agent lists its commands in a session update, after it has answered session/new.
    for (let i = 0; i < 300 && !commands.includes(expectCommand); i++) await new Promise((r) => setTimeout(r, 100));
    if (!commands.includes(expectCommand)) throw new Error(`the session does not offer /${expectCommand}; it offers: ${commands.join(", ") || "nothing"}`);
    console.log(`acp-smoke: the session offers /${expectCommand}`);
  }
  if (handshakeOnly) { done = true; clearTimeout(timer); child.kill(); process.exit(0); }
  const result = await request("session/prompt", {
    sessionId: session.sessionId,
    prompt: [{ type: "text", text: `Reply with exactly the token ${MAGIC} and nothing else. Do not use any tools.` }],
  });
  console.log(`acp-smoke: stopReason=${result.stopReason} text=${JSON.stringify(agentText.trim()).slice(0, 200)}`);
  // Which models answered, as the agent says (Claude's adapter: Claude Code's `modelUsage`).
  const answered = (result._meta?.quota?.model_usage ?? []).map((u) => u?.model).filter((m) => typeof m === "string");
  console.log(`acp-smoke: answered by ${answered.join(", ") || "a model the agent does not name"}`);
  const wrongModel = expectSessionModel ? modelMismatch(row?.name, answered) : "";
  if (wrongModel) console.error(`acp-smoke: ${wrongModel}`);
  done = true; clearTimeout(timer); child.kill();
  process.exit(agentText.includes(MAGIC) && !wrongModel ? 0 : 2);
} catch (err) {
  console.error(`acp-smoke: ${err.message}`);
  done = true; clearTimeout(timer); child.kill();
  process.exit(1);
}
