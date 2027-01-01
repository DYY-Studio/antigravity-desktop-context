// Sidecar backend and PostInvocation compaction hook for the Context Usage panel.
//
// Serves the panel and a /api/report endpoint that runs context_report.py (the
// same parser as the /context skill) on the open conversation's database. The
// model's context window and display name come from the app's live model
// catalog (GetAvailableModels), like the agy CLI.

import { execFile, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const SCRIPT = join(HERE, 'context_report.py');
const GEMINI_DIR = process.env.ANTIGRAVITY_GEMINI_DIR || join(homedir(), '.gemini');
const APP_DIR = join(GEMINI_DIR, 'antigravity');
const CONVERSATIONS = join(APP_DIR, 'conversations');
const DATA_DIR = process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR || join(HERE, '.data');
const PLUGIN_STATE_DIR = join(APP_DIR, 'desktop-context');
const CONFIG_PATH = join(PLUGIN_STATE_DIR, 'config.json');
const ALERT_STATE_PATH = join(PLUGIN_STATE_DIR, 'alert-state.json');
const CATALOG_PATH = join(DATA_DIR, 'model-catalog.json');
const CATALOG_TTL_MS = 10 * 60 * 1000;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const VALID_AGENT_ALERTS = new Set(['off', 'critical', 'tiered']);
const VALID_ACTIVITY_LIMITS = new Set([1, 2, 4, 8, 'all']);
export const DEFAULT_SECTIONS = ['grid', 'token_usage', 'activity', 'subagents', 'checkpoints', 'context_files', 'system_files'];
const VALID_SECTIONS = new Set(DEFAULT_SECTIONS);
const TIER_RANK = { normal: 0, warn85: 1, crit95: 2, exceeded100: 3 };

// --- protobuf wire reader (for fast zero-spawn hook checks) -------------------

function readVarint(buf, pos) {
  let val = 0n;
  let shift = 0n;
  while (pos < buf.length) {
    const b = buf[pos++];
    val |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [val, pos];
    shift += 7n;
    if (shift > 70n) throw new Error('Varint overflow');
  }
  throw new Error('Truncated varint');
}

export class WireMsg {
  constructor(buf) {
    this.fields = new Map();
    if (!buf || !buf.length) return;
    let pos = 0;
    const len = buf.length;
    while (pos < len) {
      let tag;
      try {
        [tag, pos] = readVarint(buf, pos);
      } catch {
        break;
      }
      const fn = Number(tag >> 3n);
      const wt = Number(tag & 7n);
      let val;
      try {
        if (wt === 0) {
          [val, pos] = readVarint(buf, pos);
        } else if (wt === 2) {
          let l;
          [l, pos] = readVarint(buf, pos);
          const n = Number(l);
          if (n < 0 || pos + n > len) break;
          val = buf.subarray(pos, pos + n);
          pos += n;
        } else if (wt === 1) {
          if (pos + 8 > len) break;
          val = buf.subarray(pos, pos + 8);
          pos += 8;
        } else if (wt === 5) {
          if (pos + 4 > len) break;
          val = buf.subarray(pos, pos + 4);
          pos += 4;
        } else {
          break;
        }
      } catch {
        break;
      }
      let arr = this.fields.get(fn);
      if (!arr) {
        arr = [];
        this.fields.set(fn, arr);
      }
      arr.push(val);
    }
  }

  has(fn) {
    return this.fields.has(fn);
  }

  int(fn, signed32 = false) {
    const arr = this.fields.get(fn);
    if (!arr || !arr.length) return 0;
    let v = arr[arr.length - 1];
    if (typeof v !== 'bigint') return 0;
    if (signed32 && v >= 1n << 63n) v -= 1n << 64n;
    return Number(v);
  }

  bytes(fn) {
    const arr = this.fields.get(fn);
    if (!arr || !arr.length) return Buffer.alloc(0);
    const v = arr[arr.length - 1];
    return Buffer.isBuffer(v) || v instanceof Uint8Array ? Buffer.from(v.buffer, v.byteOffset, v.byteLength) : Buffer.alloc(0);
  }

  str(fn) {
    return this.bytes(fn).toString('utf8');
  }

  msg(fn) {
    return this.has(fn) ? new WireMsg(this.bytes(fn)) : null;
  }

  msgs(fn) {
    const arr = this.fields.get(fn);
    if (!arr || !arr.length) return [];
    return arr
      .filter((v) => Buffer.isBuffer(v) || v instanceof Uint8Array)
      .map((v) => new WireMsg(Buffer.from(v.buffer, v.byteOffset, v.byteLength)));
  }
}

// --- hook config & state persistence -----------------------------------------

function normalizeSectionOrder(raw) {
  const seen = new Set();
  const out = [];
  if (Array.isArray(raw)) {
    for (const id of raw) {
      if (typeof id === 'string' && VALID_SECTIONS.has(id) && !seen.has(id)) {
        seen.add(id);
        out.push(id);
      }
    }
  }
  for (const id of DEFAULT_SECTIONS) {
    if (!seen.has(id)) out.push(id);
  }
  return out;
}

function normalizeHiddenSections(raw) {
  if (!Array.isArray(raw)) return [];
  const seen = new Set();
  for (const id of raw) {
    if (typeof id === 'string' && VALID_SECTIONS.has(id)) seen.add(id);
  }
  return Array.from(seen);
}

function normalizeActivityLimit(raw) {
  if (raw === 'all') return 'all';
  const n = typeof raw === 'number' ? raw : (typeof raw === 'string' && /^\d+$/.test(raw) ? Number(raw) : NaN);
  return VALID_ACTIVITY_LIMITS.has(n) ? n : 8;
}

export function readHookConfig() {
  const defaults = {
    agentAlert: 'tiered',
    activityLimit: 8,
    sectionOrder: [...DEFAULT_SECTIONS],
    hiddenSections: [],
  };
  try {
    if (!existsSync(CONFIG_PATH)) return defaults;
    const parsed = JSON.parse(readFileSync(CONFIG_PATH, 'utf8'));
    const agentAlert = VALID_AGENT_ALERTS.has(parsed?.agentAlert) ? parsed.agentAlert : defaults.agentAlert;
    return {
      agentAlert,
      activityLimit: normalizeActivityLimit(parsed?.activityLimit),
      sectionOrder: normalizeSectionOrder(parsed?.sectionOrder),
      hiddenSections: normalizeHiddenSections(parsed?.hiddenSections),
    };
  } catch {
    return defaults;
  }
}

function writeJsonAtomic(filePath, value, spaces = 0) {
  mkdirSync(PLUGIN_STATE_DIR, { recursive: true });
  const tmp = `${filePath}.${process.pid}.tmp`;
  try {
    writeFileSync(tmp, JSON.stringify(value, null, spaces));
    renameSync(tmp, filePath);
  } catch (err) {
    try { unlinkSync(tmp); } catch { /* ignore cleanup failure */ }
    throw err;
  }
}

export function writeHookConfig(patch) {
  const current = readHookConfig();
  const next = {
    agentAlert: VALID_AGENT_ALERTS.has(patch?.agentAlert) ? patch.agentAlert : current.agentAlert,
    activityLimit: patch?.activityLimit !== undefined ? normalizeActivityLimit(patch.activityLimit) : current.activityLimit,
    sectionOrder: patch?.sectionOrder !== undefined ? normalizeSectionOrder(patch.sectionOrder) : current.sectionOrder,
    hiddenSections: patch?.hiddenSections !== undefined ? normalizeHiddenSections(patch.hiddenSections) : current.hiddenSections,
  };
  writeJsonAtomic(CONFIG_PATH, next, 2);
  return next;
}

function readAlertStateMap() {
  try {
    if (!existsSync(ALERT_STATE_PATH)) return {};
    const parsed = JSON.parse(readFileSync(ALERT_STATE_PATH, 'utf8'));
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function writeAlertStateMap(map) {
  try {
    const entries = Object.entries(map || {})
      .sort((a, b) => (b[1]?.updatedAt || 0) - (a[1]?.updatedAt || 0))
      .slice(0, 100);
    writeJsonAtomic(ALERT_STATE_PATH, Object.fromEntries(entries));
  } catch {
    // Ignore transient state write errors in hooks.
  }
}

function fmtTok(n) {
  if (n >= 1e6) {
    const v = n / 1e6;
    return Number.isInteger(v) ? `${v}M` : `${v.toFixed(1)}M`;
  }
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n || 0);
}

const NATIVE_WINDOWS = [
  ['claude-opus-4-6', 250_000],
  ['claude-sonnet-4-6', 250_000],
  ['claude-', 1_000_000],
  ['gpt-oss-', 131_072],
  ['gemini-', 1_048_576],
];

function estimatePostTurnStepTokens(pb, md) {
  const ui = pb.msg(19);
  const pr = pb.msg(20);
  let bytesLen = 0;
  if (ui) {
    bytesLen = ui.bytes(2).length;
  } else if (pr) {
    bytesLen = pr.bytes(1).length;
  } else {
    const outTok = md.int(23, true);
    if (outTok > 0) return outTok;
    const tc = md.msg(4);
    bytesLen = tc ? tc.bytes(3).length : 0;
    const generic = pb.msg(140);
    const res = generic ? generic.msg(2) : null;
    if (res) bytesLen += res.bytes(1).length;
  }
  if (bytesLen <= 0) return 0;
  return Math.max(1, Math.trunc(bytesLen / 4));
}

function checkpointSummaryTokens(pb, md) {
  const retries = md.msgs(28);
  for (let i = retries.length - 1; i >= 0; i--) {
    const u = retries[i].msg(2);
    if (!u) continue;
    const resp = u.int(10);
    if (resp > 0) return resp;
    const out = u.int(3);
    const think = u.int(9);
    return think < out ? out - think : 0;
  }
  const ck = pb.msg(30);
  if (!ck) return 0;
  return Math.trunc((ck.bytes(4).length + ck.bytes(5).length + ck.bytes(6).length) / 4);
}

export function inspectConversationBudget(conversationId, dbPathOverride = '') {
  const dbPath = dbPathOverride || (UUID.test(conversationId || '') ? join(CONVERSATIONS, `${conversationId}.db`) : '');
  if (!dbPath || !existsSync(dbPath)) return null;

  let db;
  let inTx = false;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true });
    db.exec('BEGIN DEFERRED');
    inTx = true;

    const genRow = db.prepare('SELECT data FROM gen_metadata ORDER BY idx DESC LIMIT 1').get();
    const gen = genRow?.data ? new WireMsg(genRow.data) : null;

    const chat = gen ? gen.msg(1) : null;
    const chatStart = chat ? chat.msg(9) : null;
    const cwm = chatStart ? chatStart.msg(10) : null;
    const slug = gen?.msg(3)?.str(28) || '';
    let limitTokens = 0;
    for (const [prefix, tok] of NATIVE_WINDOWS) {
      if (slug.startsWith(prefix)) {
        limitTokens = tok;
        break;
      }
    }
    const reqBudget = (cwm ? cwm.int(4, true) : 0) || (limitTokens > 256_000 ? 256_000 : limitTokens);
    if (!limitTokens) limitTokens = reqBudget;
    if (!reqBudget || (limitTokens && reqBudget >= limitTokens)) {
      return { requestBudget: 0, limitTokens, budgetUsedTokens: 0, checkpointCount: 0, lastCheckpoint: null };
    }

    const ckRows = db.prepare('SELECT idx, status FROM steps WHERE step_type = 23 ORDER BY idx').all();
    const loadStepStmt = db.prepare('SELECT idx, step_type, status, metadata, step_payload FROM steps WHERE idx = ?');
    let checkpointCount = 0;
    let lastCkIdx = -1;
    let lastCheckpoint = null;
    for (let i = ckRows.length - 1; i >= 0; i--) {
      const r = ckRows[i];
      const colStatus = Number(r.status || 0);
      if (colStatus !== 3 && colStatus !== 0) continue;
      if (colStatus === 3 && lastCkIdx >= 0) {
        checkpointCount += 1;
        continue;
      }
      const row = loadStepStmt.get(r.idx);
      const pb = new WireMsg(row?.step_payload);
      const pbStatus = pb.has(4) ? pb.int(4) : colStatus;
      const ck = pb.msg(30);
      if (!ck || pbStatus !== 3) continue;
      checkpointCount += 1;
      if (lastCkIdx < 0) {
        lastCkIdx = Number(row.idx);
        const md = pb.msg(5) || new WireMsg(row.metadata);
        const u = md.msg(9);
        const preTokens = u ? u.int(2) + u.int(5) + u.int(6) : 0;
        const posRow = db.prepare('SELECT COUNT(*) AS cnt FROM steps WHERE idx < ?').get(lastCkIdx);
        lastCheckpoint = {
          pos: Number(posRow?.cnt || 0),
          stepIndex: lastCkIdx,
          index: ck.int(1),
          start: ck.int(11),
          end: ck.int(12),
          preTokens,
          summaryTokens: checkpointSummaryTokens(pb, md),
        };
      }
    }

    let posLastIdx = -1;
    let prefixTok = 0;
    const prStmt = db.prepare(
      'SELECT idx, step_type, status, metadata, step_payload FROM steps ' +
      'WHERE idx > ? AND step_type = 15 ORDER BY idx DESC'
    );
    for (const r of prStmt.iterate(lastCkIdx)) {
      const pb = new WireMsg(r.step_payload);
      const md = pb.msg(5) || new WireMsg(r.metadata);
      const u = md.msg(9);
      if (!u) continue;
      const inp = u.int(2);
      const outTok = u.int(3);
      const cacheR = u.int(5);
      const cacheW = u.int(6);
      if (inp + cacheR + cacheW > 0) {
        posLastIdx = Number(r.idx);
        prefixTok = inp + cacheR + cacheW + outTok;
        break;
      }
    }

    let budgetUsedTokens = 0;
    const tailStmt = db.prepare(
      'SELECT idx, step_type, status, metadata, step_payload FROM steps WHERE idx > ? ORDER BY idx'
    );
    if (posLastIdx >= 0) {
      let deltaTok = 0;
      for (const r of tailStmt.iterate(posLastIdx)) {
        const pb = new WireMsg(r.step_payload);
        if (pb.msg(30)) continue;
        const md = pb.msg(5) || new WireMsg(r.metadata);
        const u = md.msg(9);
        deltaTok += u && u.int(3) > 0 ? u.int(3) : estimatePostTurnStepTokens(pb, md);
      }
      budgetUsedTokens = prefixTok + deltaTok;
    } else {
      // Compacted or awaiting first generation after checkpoint: estimate from system breakdown + post-checkpoint steps.
      let sysTok = 0;
      const breakdown = cwm ? cwm.msg(3) : null;
      if (breakdown) {
        for (const g of breakdown.msgs(1)) {
          if (g.int(2) !== 7) sysTok += g.int(4, true);
        }
      }
      let postCkTok = lastCheckpoint ? lastCheckpoint.summaryTokens : 0;
      for (const r of tailStmt.iterate(lastCkIdx)) {
        const pb = new WireMsg(r.step_payload);
        if (pb.msg(30)) continue;
        const md = pb.msg(5) || new WireMsg(r.metadata);
        postCkTok += estimatePostTurnStepTokens(pb, md);
      }
      budgetUsedTokens = sysTok + postCkTok;
    }

    return {
      requestBudget: reqBudget,
      limitTokens,
      budgetUsedTokens,
      budgetPct: reqBudget > 0 ? Number(((budgetUsedTokens / reqBudget) * 100).toFixed(1)) : 0,
      checkpointCount,
      lastCheckpoint,
    };
  } catch {
    return null;
  } finally {
    if (inTx) {
      try { db?.exec('COMMIT'); } catch {
        try { db?.exec('ROLLBACK'); } catch { /* ignore */ }
      }
    }
    try { db?.close(); } catch { /* ignore */ }
  }
}

export function evaluateLifecycleHook(eventType, payload, options = {}) {
  if (eventType !== 'PostInvocation') return {};
  const config = options.config || readHookConfig();
  if (config.agentAlert === 'off') return {};

  const convId = payload?.conversationId || '';
  if (!UUID.test(convId) && !options.dbPath) return {};

  const info = inspectConversationBudget(convId, options.dbPath || '');
  if (!info || !info.requestBudget) return {};

  const stateMap = options.stateMap || readAlertStateMap();
  const stateKey = convId || 'default';
  const initialNumSteps = Number(payload?.initialNumSteps);
  const ckptJustHappenedInTurn =
    info.checkpointCount > 0 &&
    info.lastCheckpoint &&
    Number.isFinite(initialNumSteps) &&
    info.lastCheckpoint.stepIndex >= initialNumSteps;

  let prev = stateMap[stateKey];
  if (!prev) {
    prev = {
      checkpointCount: ckptJustHappenedInTurn ? info.checkpointCount - 1 : info.checkpointCount,
      tier: 'normal',
      updatedAt: Date.now(),
    };
  }

  const pct = (info.budgetUsedTokens / info.requestBudget) * 100;
  let currentTier = 'normal';
  if (pct >= 100) {
    currentTier = 'exceeded100';
  } else if (pct >= 95) {
    currentTier = 'crit95';
  } else if (pct >= 85 && config.agentAlert === 'tiered') {
    currentTier = 'warn85';
  }

  // 1. Check if a Compaction (Checkpoint) completed since the last hook check
  if (info.checkpointCount > (prev.checkpointCount ?? 0)) {
    stateMap[stateKey] = {
      checkpointCount: info.checkpointCount,
      tier: currentTier,
      updatedAt: Date.now(),
    };
    if (!options.stateMap) writeAlertStateMap(stateMap);

    const ck = info.lastCheckpoint;
    const rangeStr = ck ? ` (Step ${ck.start}–${ck.end})` : '';
    const dropStr = ck?.preTokens
      ? `，有效上下文已从 ${fmtTok(ck.preTokens)} 压缩至约 ${fmtTok(info.budgetUsedTokens)}`
      : '';
    return {
      injectSteps: [
        {
          ephemeralMessage:
            `[Context Usage] 已完成第 ${info.checkpointCount} 次自动上下文压缩${rangeStr}${dropStr}。` +
            `当前请求预算水位：${fmtTok(info.budgetUsedTokens)} / ${fmtTok(info.requestBudget)} (${pct.toFixed(1)}%)。`,
        },
      ],
    };
  }

  if (pct < 80 && prev.tier !== 'normal') {
    prev.tier = 'normal';
    stateMap[stateKey] = { ...prev, checkpointCount: info.checkpointCount, updatedAt: Date.now() };
    if (!options.stateMap) writeAlertStateMap(stateMap);
  }

  // 2. Check if budget usage crossed into a higher warning tier
  if (TIER_RANK[currentTier] > TIER_RANK[prev.tier || 'normal']) {
    stateMap[stateKey] = {
      checkpointCount: info.checkpointCount,
      tier: currentTier,
      updatedAt: Date.now(),
    };
    if (!options.stateMap) writeAlertStateMap(stateMap);

    const remaining = Math.max(0, info.requestBudget - info.budgetUsedTokens);
    if (currentTier === 'exceeded100') {
      return {
        injectSteps: [
          {
            ephemeralMessage:
              `[Context Usage] 请求预算已达压缩阈值：${fmtTok(info.budgetUsedTokens)} / ${fmtTok(info.requestBudget)} (${pct.toFixed(1)}%)，即将自动压缩上下文（无需中断当前任务）。`,
          },
        ],
      };
    }
    if (currentTier === 'crit95') {
      return {
        injectSteps: [
          {
            ephemeralMessage:
              `[Context Usage] 请求预算接近压缩阈值：${fmtTok(info.budgetUsedTokens)} / ${fmtTok(info.requestBudget)} (${pct.toFixed(1)}%)，` +
              `距自动压缩剩余约 ${fmtTok(remaining)} tokens（仅作状态参考，无需中断当前任务）。`,
          },
        ],
      };
    }
    if (currentTier === 'warn85') {
      return {
        injectSteps: [
          {
            ephemeralMessage:
              `[Context Usage] 请求预算高水位：${fmtTok(info.budgetUsedTokens)} / ${fmtTok(info.requestBudget)} (${pct.toFixed(1)}%)，` +
              `距自动压缩剩余约 ${fmtTok(remaining)} tokens。`,
          },
        ],
      };
    }
  }

  return {};
}

export async function runLifecycleHook(eventType) {
  let payload = {};
  try {
    const raw = readFileSync(0, 'utf8');
    if (raw && raw.trim()) payload = JSON.parse(raw);
  } catch {
    payload = {};
  }
  try {
    const out = evaluateLifecycleHook(eventType, payload);
    process.stdout.write(`${JSON.stringify(out)}\n`);
  } catch {
    process.stdout.write('{}\n');
  }
}

// --- python -------------------------------------------------------------------

const PYTHON_CANDIDATES = process.platform === 'win32'
  ? [['python', []], ['py', ['-3']], ['python3', []]]
  : [['python3', []], ['python', []], ['/opt/homebrew/bin/python3', []], ['/usr/local/bin/python3', []]];
let python = null;

function run(cmd, args, timeout = 20000) {
  return new Promise((resolvePromise, reject) => {
    execFile(cmd, args, {
      timeout,
      maxBuffer: 16 * 1024 * 1024,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' },
      windowsHide: true,
    }, (err, stdout, stderr) => (err ? reject(new Error((stderr || err.message).trim())) : resolvePromise(stdout)));
  });
}

async function findPython() {
  if (python) return python;
  for (const [cmd, pre] of PYTHON_CANDIDATES) {
    try {
      const out = await run(cmd, [...pre, '-c', 'import sys; print(f"Python {sys.version_info[0]}.{sys.version_info[1]}")'], 5000);
      if (/^Python 3\./.test(out.trim())) {
        python = { cmd, pre };
        return python;
      }
    } catch { /* try the next candidate */ }
  }
  throw new Error('Python 3 not found. Install it from python.org and restart Antigravity.');
}

// --- persistent python worker -------------------------------------------------

let workerState = null;
let workerStartPromise = null;
let workerEpoch = 0;
let exitHookRegistered = false;

function teardownWorker(ws, reason) {
  if (!ws || ws.closed) return;
  ws.closed = true;
  ws.stopping = true;
  if (workerState === ws) workerState = null;
  for (const { reject, timer } of ws.pending.values()) {
    clearTimeout(timer);
    reject(new Error(reason));
  }
  ws.pending.clear();
  try { ws.rl.close(); } catch { /* ignore */ }
  try { ws.proc.stdin.end(); } catch { /* ignore */ }
  try { ws.proc.kill(); } catch { /* ignore */ }
}

function retireWorker(ws) {
  if (!ws || ws.closed) return;
  if (workerState === ws) workerState = null;
  if (ws.pending.size === 0) {
    teardownWorker(ws, 'Python report worker retired');
  } else {
    ws.retiring = true;
  }
}

export function stopReportWorker() {
  workerEpoch += 1;
  if (workerState) teardownWorker(workerState, 'Python report worker stopped');
}

async function ensureReportWorker() {
  const scriptStamp = fileStamp(SCRIPT);
  if (
    workerState &&
    !workerState.closed &&
    !workerState.retiring &&
    workerState.scriptStamp === scriptStamp &&
    !workerState.proc.killed &&
    workerState.proc.exitCode === null &&
    !workerState.proc.stdin.destroyed &&
    workerState.proc.stdin.writable
  ) {
    return workerState;
  }
  if (workerStartPromise) return workerStartPromise;
  const startEpoch = workerEpoch;
  workerStartPromise = (async () => {
    if (workerState) retireWorker(workerState);
    const { cmd, pre } = await findPython();
    if (workerEpoch !== startEpoch) {
      throw new Error('Python report worker stopped during startup');
    }
    const proc = spawn(cmd, [...pre, SCRIPT, '--worker'], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' },
      windowsHide: true,
    });
    const rl = createInterface({ input: proc.stdout, crlfDelay: Infinity });
    const ws = {
      proc,
      rl,
      scriptStamp,
      nextId: 1,
      pending: new Map(),
      stderr: '',
      closed: false,
      stopping: false,
      retiring: false,
    };
    workerState = ws;

    if (!exitHookRegistered) {
      exitHookRegistered = true;
      process.once('exit', stopReportWorker);
    }

    const failAll = (reason) => {
      if (ws.closed) return;
      ws.closed = true;
      if (workerState === ws) workerState = null;
      for (const { reject, timer } of ws.pending.values()) {
        clearTimeout(timer);
        reject(new Error(reason));
      }
      ws.pending.clear();
      try { ws.rl.close(); } catch { /* ignore */ }
    };

    proc.stdin.on('error', (err) => {
      if (!ws.stopping) failAll(err.message);
    });

    proc.stderr.on('data', (chunk) => {
      ws.stderr = (ws.stderr + chunk.toString('utf8')).slice(-4096);
    });

    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        console.error('[context] ignoring malformed worker stdout line');
        return;
      }
      const entry = ws.pending.get(msg.id);
      if (!entry) return;
      ws.pending.delete(msg.id);
      clearTimeout(entry.timer);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(new Error(msg.error || 'context_report worker error'));
      }
      if (ws.retiring && ws.pending.size === 0) {
        teardownWorker(ws, 'Python report worker retired');
      }
    });

    proc.on('error', (err) => failAll(err.message));
    proc.on('close', (code) => {
      const detail = ws.stderr.trim();
      failAll(detail || `context_report worker exited (code ${code ?? 'unknown'})`);
    });

    return ws;
  })().finally(() => {
    workerStartPromise = null;
  });
  return workerStartPromise;
}

export async function runReportWorker(reqPayload, timeoutMs = 20000) {
  const ws = await ensureReportWorker();
  if (ws.closed || ws.proc.killed || ws.proc.exitCode !== null || ws.proc.stdin.destroyed || !ws.proc.stdin.writable) {
    teardownWorker(ws, 'Python report worker stdin not writable');
    throw new Error('Python report worker stdin not writable');
  }
  const id = ws.nextId++;
  return new Promise((resolvePromise, reject) => {
    const timer = setTimeout(() => {
      ws.pending.delete(id);
      teardownWorker(ws, 'context_report worker timeout');
      reject(new Error('context_report worker timeout'));
    }, timeoutMs);
    ws.pending.set(id, { resolve: resolvePromise, reject, timer });
    try {
      ws.proc.stdin.write(`${JSON.stringify({ id, ...reqPayload })}\n`);
    } catch (err) {
      ws.pending.delete(id);
      clearTimeout(timer);
      teardownWorker(ws, err.message);
      reject(err);
    }
  });
}

// --- live model catalog -------------------------------------------------------

let catalogFetchedAt = 0;

function lsRequest(method, body) {
  const addr = (process.env.ANTIGRAVITY_LS_ADDRESS || '').trim();
  const csrf = (process.env.ANTIGRAVITY_CSRF_TOKEN || '').trim();
  if (!addr || !csrf) return Promise.reject(new Error('no language server address'));
  const base = new URL(addr.startsWith('http') ? addr : `http://${addr}`);
  const data = JSON.stringify(body);
  const transport = base.protocol === 'https:' ? https : http;
  return new Promise((resolvePromise, reject) => {
    const req = transport.request({
      hostname: base.hostname,
      port: base.port,
      path: `/exa.language_server_pb.LanguageServerService/${method}`,
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Connect-Protocol-Version': '1',
        'x-codeium-csrf-token': csrf,
        'Content-Length': Buffer.byteLength(data),
      },
      timeout: 5000,
      rejectUnauthorized: false,
    }, (res) => {
      let text = '';
      res.on('data', (chunk) => { text += chunk; });
      res.on('end', () => {
        if (res.statusCode < 200 || res.statusCode >= 300) {
          reject(new Error(`${method}: HTTP ${res.statusCode}`));
          return;
        }
        try { resolvePromise(JSON.parse(text)); } catch (e) { reject(e); }
      });
    });
    req.on('timeout', () => req.destroy(new Error(`${method}: timeout`)));
    req.on('error', reject);
    req.end(data);
  });
}

async function refreshCatalog() {
  if (Date.now() - catalogFetchedAt < CATALOG_TTL_MS && existsSync(CATALOG_PATH)) return;
  catalogFetchedAt = Date.now();
  try {
    const resp = await lsRequest('GetAvailableModels', { metadata: { ideName: 'antigravity', extensionName: 'antigravity' } });
    const models = resp?.response?.models || resp?.models || {};
    const catalog = {};
    for (const [id, m] of Object.entries(models)) {
      const maxTokens = Number(m?.maxTokens) || 0;
      if (maxTokens > 0) catalog[id] = { maxTokens, displayName: m.displayName || '' };
    }
    if (Object.keys(catalog).length) {
      mkdirSync(DATA_DIR, { recursive: true });
      writeFileSync(CATALOG_PATH, JSON.stringify(catalog));
    }
  } catch (err) {
    console.error('[context] model catalog unavailable, using built-in limits:', err.message);
  }
}

// --- report -------------------------------------------------------------------

const cache = new Map(); // activeId -> { key, report }

function workspacePath(uri) {
  if (!uri || !uri.startsWith('file:')) return '';
  try {
    return fileURLToPath(uri);
  } catch {
    let p = decodeURIComponent(uri.replace(/^file:\/\//, ''));
    if (/^\/[A-Za-z]:/.test(p)) p = p.slice(1);
    return p;
  }
}

function fileStamp(path) {
  try {
    const s = statSync(path);
    return `${s.mtimeMs}:${s.size}`;
  } catch {
    return '-';
  }
}

async function fetchLiveTrajectorySummaries() {
  try {
    const resp = await lsRequest('GetAllCascadeTrajectories', {});
    return resp?.trajectorySummaries || resp?.response?.trajectorySummaries || {};
  } catch {
    return {};
  }
}

async function fetchLiveBackgroundTaskCounts() {
  try {
    const resp = await lsRequest('ListBackgroundTasks', {});
    const tasks = Array.isArray(resp?.tasks) ? resp.tasks : [];
    const counts = new Map();
    for (const item of tasks) {
      const cid = item?.conversationId;
      if (!cid || !item?.task) continue;
      counts.set(cid, (counts.get(cid) || 0) + 1);
    }
    return { ok: true, counts };
  } catch (err) {
    console.error('[context] ListBackgroundTasks unavailable, falling back to local DB:', err.message);
    return { ok: false, counts: null };
  }
}

function liveTrajectorySig(live) {
  return live ? `${live.status || ''}:${live.stepCount || 0}:${live.latestExecutorTerminationReason || ''}` : '';
}

function collectChildConversationIds(activeId, liveSummaries, subagents) {
  const ids = new Set();
  if (Array.isArray(subagents)) {
    for (const s of subagents) {
      if (s?.conversation_id && s.conversation_id !== activeId) ids.add(s.conversation_id);
    }
  }
  for (const [id, info] of Object.entries(liveSummaries || {})) {
    if (id === activeId) continue;
    const meta = info?.trajectoryMetadata;
    if (meta?.parentConversationId === activeId || meta?.rootConversationId === activeId) {
      ids.add(id);
    }
  }
  return ids;
}

function liveBgSignature(activeId, liveBg, liveSummaries, subagents) {
  if (!liveBg?.ok) return 'db';
  const ids = Array.from(collectChildConversationIds(activeId, liveSummaries, subagents)).sort();
  const parts = [`live:${liveBg.counts.get(activeId) || 0}`];
  for (const id of ids) {
    const n = liveBg.counts.get(id) || 0;
    if (n > 0) parts.push(`${id}=${n}`);
  }
  return parts.join(',');
}

export function applyLiveBackgroundTaskCounts(target, activeId, liveBg, liveSummaries = {}) {
  if (!target) return;
  if (!liveBg?.ok) {
    target.background_tasks_source = 'db';
    return;
  }
  const subIds = collectChildConversationIds(activeId, liveSummaries, target.subagents);
  if (Array.isArray(target.subagents)) {
    for (const s of target.subagents) {
      s.background_tasks_running = liveBg.counts.get(s.conversation_id) || 0;
    }
  }
  let total = liveBg.counts.get(activeId) || 0;
  for (const sid of subIds) {
    total += liveBg.counts.get(sid) || 0;
  }
  target.background_tasks_running = total;
  target.background_tasks_source = 'live';
}

const ACTIVE_SUBAGENT_STATES = new Set(['running', 'generating', 'waiting_ttft', 'retrying', 'compacting', 'starting']);
const SUBAGENT_DEFAULT_LIMIT = 3;
const SUBAGENT_STEPS_LIMIT = 16;
const MAX_EXPANDED_IDS = 32;
const SUBAGENT_STAT_TTL_MS = 30_000;
const SUBAGENT_RECENT_ACTIVE_MS = 60_000;
const SUBAGENT_STAT_MEMO_MAX = 4096;
const subagentStatMemo = new Map(); // subId -> { checkedAt, dbStamp, liveSig, liveChangedAt }

function parseExpandIds(raw) {
  const items = Array.isArray(raw)
    ? raw
    : (typeof raw === 'string' && raw.trim() ? raw.split(',') : []);
  const out = [];
  const seen = new Set();
  for (const item of items) {
    const id = typeof item === 'string' ? item.trim() : '';
    if (!id || !UUID.test(id) || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
    if (out.length >= MAX_EXPANDED_IDS) break;
  }
  return out.sort();
}

function configStamp() {
  try {
    const s = statSync(CONFIG_PATH);
    return `${s.mtimeMs}:${s.size}:${s.ino}`;
  } catch {
    return '-';
  }
}

function rememberSubagentStat(id, now, stamp, liveSig, liveChangedAt = 0) {
  subagentStatMemo.delete(id);
  subagentStatMemo.set(id, { checkedAt: now, dbStamp: stamp, liveSig, liveChangedAt });
  if (subagentStatMemo.size > SUBAGENT_STAT_MEMO_MAX) {
    const oldest = subagentStatMemo.keys().next().value;
    if (oldest) subagentStatMemo.delete(oldest);
  }
}

export function subagentCacheSignatures(activeId, liveSummaries, cachedSubagents, liveBg = null) {
  const now = Date.now();
  const byId = new Map();
  if (Array.isArray(cachedSubagents)) {
    for (const s of cachedSubagents) {
      if (s?.conversation_id && s.conversation_id !== activeId) byId.set(s.conversation_id, s);
    }
  }
  for (const [id, info] of Object.entries(liveSummaries || {})) {
    if (id === activeId) continue;
    const meta = info?.trajectoryMetadata;
    if (meta?.parentConversationId === activeId || meta?.rootConversationId === activeId) {
      if (!byId.has(id)) byId.set(id, null);
    }
  }
  const dbParts = [];
  const liveParts = [];
  const stamps = new Map();
  for (const id of Array.from(byId.keys()).sort()) {
    const s = byId.get(id);
    const liveInfo = liveSummaries?.[id];
    const liveSig = liveTrajectorySig(liveInfo);
    const memo = subagentStatMemo.get(id);
    const liveChanged = Boolean(memo && memo.liveSig !== liveSig);
    const nextLiveChangedAt = !memo ? 0 : (liveChanged ? now : (memo.liveChangedAt || 0));
    const isHot = Boolean(
      !s ||
      !memo ||
      ACTIVE_SUBAGENT_STATES.has(s.state) ||
      Number(s.background_tasks_running || 0) > 0 ||
      liveInfo?.status === 'CASCADE_RUN_STATUS_RUNNING' ||
      (liveBg?.ok && (liveBg.counts.get(id) || 0) > 0) ||
      (Number(s.last_active_at) > 0 && now - Number(s.last_active_at) * 1000 < SUBAGENT_RECENT_ACTIVE_MS) ||
      liveChanged ||
      (nextLiveChangedAt > 0 && now - nextLiveChangedAt < SUBAGENT_RECENT_ACTIVE_MS) ||
      now - memo.checkedAt >= SUBAGENT_STAT_TTL_MS
    );
    let stamp;
    if (isHot) {
      const subDb = join(CONVERSATIONS, `${id}.db`);
      stamp = `${fileStamp(subDb)}@${fileStamp(`${subDb}-wal`)}`;
      rememberSubagentStat(id, now, stamp, liveSig, nextLiveChangedAt);
    } else {
      stamp = memo.dbStamp;
    }
    stamps.set(id, stamp);
    dbParts.push(`${id}@${stamp}`);
    liveParts.push(`${id}@${liveSig}`);
  }
  return { dbSig: dbParts.join(';'), liveSig: liveParts.join(';'), stamps };
}

function computeSubagentsSummary(subagents) {
  const list = Array.isArray(subagents) ? subagents : [];
  let active = 0;
  let bg = 0;
  let reported = 0;
  let totalUsed = 0;
  for (const s of list) {
    if (ACTIVE_SUBAGENT_STATES.has(s.state)) active += 1;
    if (Number(s.background_tasks_running || 0) > 0) bg += 1;
    if (s.state === 'reported') reported += 1;
    totalUsed += Number(s.used_tokens || 0);
  }
  return {
    total: list.length,
    active,
    bg,
    reported,
    total_used_tokens: totalUsed,
  };
}

function computeReportVersion(activeId, storedFullKey, showAll, expandIds) {
  return createHash('sha1')
    .update(`${activeId}|${storedFullKey}|${configStamp()}|${showAll ? '1' : '0'}|${expandIds.join(',')}`)
    .digest('hex')
    .slice(0, 16);
}

function shapeReportView(fullReport, reportVersion, showAll, expandIds) {
  const allSubs = Array.isArray(fullReport.subagents) ? fullReport.subagents : [];
  const summary = fullReport.subagents_summary || computeSubagentsSummary(allSubs);
  let viewSubs = allSubs;
  if (!showAll && allSubs.length > SUBAGENT_DEFAULT_LIMIT) {
    const expandSet = new Set(expandIds);
    let priorityCount = 0;
    for (const s of allSubs) {
      if (ACTIVE_SUBAGENT_STATES.has(s.state) || Number(s.background_tasks_running || 0) > 0) {
        priorityCount += 1;
      }
    }
    const limit = Math.max(SUBAGENT_DEFAULT_LIMIT, priorityCount);
    if (allSubs.length > limit) {
      viewSubs = [];
      for (let i = 0; i < allSubs.length; i++) {
        if (i < limit || expandSet.has(allSubs[i].conversation_id)) {
          viewSubs.push(allSubs[i]);
        }
      }
    }
  }
  return {
    ...fullReport,
    subagents_summary: summary,
    subagents: viewSubs,
    hookConfig: readHookConfig(),
    report_version: reportVersion,
  };
}

const inflightStartMap = new Map();

function clearInflightStarts(convId) {
  if (!convId) return;
  const prefix = `${convId}:`;
  for (const k of inflightStartMap.keys()) {
    if (k.startsWith(prefix)) inflightStartMap.delete(k);
  }
}

export function applyLiveAgentState(target, live, isSubagent = false, maxRecent = isSubagent ? 6 : 24) {
  if (!target || !live) return;
  const status = live.status || '';
  const term = live.latestExecutorTerminationReason || '';
  const convId = target.conversation_id || 'active';

  if (status === 'CASCADE_RUN_STATUS_RUNNING') {
    const dbSteps = Number(target.step_count) || 0;
    const liveSteps = Number(live.stepCount) || 0;
    if (liveSteps > dbSteps) target.step_count = liveSteps;

    if (target.has_inflight_step) {
      if (!(target.state === 'running' && liveSteps > dbSteps)) {
        if (!ACTIVE_SUBAGENT_STATES.has(target.state)) {
          target.state = 'running';
        }
        return;
      }
      const prevTail = Array.isArray(target.recent_steps) ? target.recent_steps[target.recent_steps.length - 1] : null;
      if (prevTail && prevTail.status === 'running') {
        prevTail.status = 'done';
        prevTail.phase = 'done';
        delete prevTail.active_tool_started_at;
      }
    }

    if (target.state === 'retrying') {
      return;
    }

    if (dbSteps === 0 && liveSteps === 0) {
      target.state = 'starting';
      target.current_action = 'Initializing…';
      return;
    }

    const reqBudget = Number(target.request_budget_tokens) || 0;
    const budgetUsed = Number(target.budget_used_tokens) || 0;
    const isAutoCompact = reqBudget > 0 && budgetUsed >= reqBudget;
    const isCompacting = Boolean(target.last_step_is_compact_cmd || isAutoCompact);
    const nextIdx = Math.max(dbSteps, liveSteps > dbSteps ? liveSteps - 1 : dbSteps);
    if (nextIdx + 1 > (Number(target.step_count) || 0)) {
      target.step_count = nextIdx + 1;
    }

    const nowSec = Math.round(Date.now() / 10) / 100;
    const startKey = `${convId}:${nextIdx}:${isCompacting ? 'compact' : 'ttft'}`;
    const prevTurnEndedAtTail = Number.isInteger(target.term_step_idx) && target.term_step_idx >= dbSteps - 1;
    const lastAt = Number(target.last_step_at) || 0;
    let startedAt;
    if (!prevTurnEndedAtTail && !target.has_inflight_step && lastAt > 0 && nowSec - lastAt >= 0 && nowSec - lastAt < 300) {
      startedAt = lastAt;
    } else {
      startedAt = inflightStartMap.get(startKey);
      if (!startedAt) {
        if (inflightStartMap.size > 200) {
          const oldest = inflightStartMap.keys().next().value;
          if (oldest) inflightStartMap.delete(oldest);
        }
        startedAt = nowSec;
        inflightStartMap.set(startKey, startedAt);
      }
    }

    let label;
    let synthetic;
    if (isCompacting) {
      const ckDone = Array.isArray(target.checkpoints)
        ? target.checkpoints.length
        : (Number(target.checkpoint_count) || 0);
      const modePrefix = target.last_step_is_compact_cmd ? '/compact · ' : (isAutoCompact ? 'auto · ' : '');
      label = `Compacting context… (${modePrefix}Checkpoint #${ckDone + 1})`;
      target.state = 'compacting';
      synthetic = {
        idx: nextIdx,
        end_idx: nextIdx,
        kind: 'checkpoint',
        phase: 'compacting',
        status: 'compacting',
        tool: 'checkpoint',
        label,
        detail: '',
        has_usage: false,
        input_tokens: 0,
        output_tokens: 0,
        thinking_tokens: 0,
        response_tokens: 0,
        cache_read_tokens: 0,
        ttft_seconds: null,
        duration_seconds: null,
        started_at: startedAt,
      };
    } else {
      label = 'Waiting for first token…';
      target.state = 'waiting_ttft';
      synthetic = {
        idx: nextIdx,
        end_idx: nextIdx,
        kind: 'llm',
        phase: 'waiting_ttft',
        status: 'waiting_ttft',
        tool: 'response',
        label,
        detail: '',
        has_usage: false,
        input_tokens: 0,
        output_tokens: 0,
        thinking_tokens: 0,
        response_tokens: 0,
        cache_read_tokens: 0,
        ttft_seconds: null,
        duration_seconds: null,
        started_at: startedAt,
      };
    }

    target.current_step_idx = nextIdx;
    target.current_step_started_at = startedAt;
    target.current_action = label;
    target.observed_step_count = (Number(target.observed_step_count) || 0) + 1;
    const steps = Array.isArray(target.recent_steps) ? [...target.recent_steps, synthetic] : [synthetic];
    target.recent_steps = steps.length > maxRecent ? steps.slice(-maxRecent) : steps;
  } else if (status === 'CASCADE_RUN_STATUS_IDLE') {
    clearInflightStarts(convId);
    if (term.endsWith('ERROR')) {
      target.state = 'error';
    } else if (isSubagent && target.has_reported) {
      target.state = 'reported';
    } else if (term.endsWith('USER_CANCELED')) {
      target.state = 'canceled';
    } else if (ACTIVE_SUBAGENT_STATES.has(target.state)) {
      target.state = 'idle';
    }
    target.current_step_started_at = null;
    if (Array.isArray(target.recent_steps) && target.recent_steps.length) {
      const tail = target.recent_steps[target.recent_steps.length - 1];
      if (tail && ACTIVE_SUBAGENT_STATES.has(tail.status)) {
        const prevStatus = tail.status;
        const prevLabel = tail.label;
        const closeStatus = prevStatus === 'retrying'
          ? (term.endsWith('ERROR') ? 'error' : (term.endsWith('USER_CANCELED') ? 'canceled' : 'done'))
          : 'done';
        tail.status = closeStatus;
        tail.phase = closeStatus;
        delete tail.active_tool_started_at;
        if (prevStatus === 'compacting' && typeof tail.label === 'string') {
          tail.label = tail.label.replace(/^Compacting context…/, 'Compacted context');
        } else if (prevStatus === 'waiting_ttft' && tail.label === 'Waiting for first token…') {
          tail.label = 'Model response';
        }
        if (target.current_action === prevLabel && tail.label !== prevLabel) {
          target.current_action = tail.label;
        }
      }
    }
  }
}

function mergeLiveSubagentStates(subagents, liveSummaries) {
  if (!Array.isArray(subagents) || !subagents.length) return;
  for (const s of subagents) {
    applyLiveAgentState(s, liveSummaries[s.conversation_id], true);
  }
  subagents.sort((a, b) => {
    const aActive = ACTIVE_SUBAGENT_STATES.has(a.state);
    const bActive = ACTIVE_SUBAGENT_STATES.has(b.state);
    const aTier = aActive ? 0 : (Number(a.background_tasks_running || 0) > 0 ? 1 : 2);
    const bTier = bActive ? 0 : (Number(b.background_tasks_running || 0) > 0 ? 1 : 2);
    if (aTier !== bTier) return aTier - bTier;
    const aTs = aActive ? (a.created_at || 0) : (a.last_active_at || a.created_at || 0);
    const bTs = bActive ? (b.created_at || 0) : (b.last_active_at || b.created_at || 0);
    if (bTs !== aTs) return bTs - aTs;
    return (b.created_at || 0) - (a.created_at || 0);
  });
}

const inflightReports = new Map();

async function computeReport(conversationId, workspaceUri, targetId, options = {}) {
  const hostId = UUID.test(conversationId || '') ? conversationId : '';
  const activeId = UUID.test(targetId || '') ? targetId : hostId;
  if (!activeId) {
    return { error: 'no-conversation' };
  }
  const db = join(CONVERSATIONS, `${activeId}.db`);
  if (!existsSync(db)) {
    return { error: 'no-database' };
  }
  const format = options.format === 'text' ? 'text' : '';
  const showAll = options.subagents === 'all';
  const expandIds = parseExpandIds(options.expand);
  const clientVersion = typeof options.v === 'string' ? options.v.trim() : '';

  const [, liveSummaries, liveBg] = await Promise.all([
    refreshCatalog(),
    fetchLiveTrajectorySummaries(),
    fetchLiveBackgroundTaskCounts(),
  ]);
  const workspace = workspacePath(workspaceUri);
  const cached = cache.get(activeId);
  const knownSubagentIds = [];
  for (const [id, info] of Object.entries(liveSummaries || {})) {
    if (id === activeId) continue;
    const meta = info?.trajectoryMetadata;
    if (meta?.parentConversationId === activeId || meta?.rootConversationId === activeId) {
      knownSubagentIds.push(id);
    }
  }

  if (format === 'text') {
    const textParsed = await runReportWorker({
      db,
      model_catalog: existsSync(CATALOG_PATH) ? CATALOG_PATH : '',
      workspace,
      include_text: true,
      subagent_steps_limit: 0,
      known_subagent_ids: knownSubagentIds,
    });
    return { text: textParsed.text || '' };
  }

  const activeLiveSig = liveTrajectorySig(liveSummaries[activeId]);
  const dbStamp = fileStamp(db);
  const walStamp = fileStamp(`${db}-wal`);
  const scriptStamp = fileStamp(SCRIPT);
  const catalogStamp = fileStamp(CATALOG_PATH);
  const cachedSubagents = cached?.report?.subagents || cached?.baseReport?.subagents;
  const prevSubSigs = subagentCacheSignatures(activeId, liveSummaries, cachedSubagents, liveBg);
  const bgSig = liveBgSignature(activeId, liveBg, liveSummaries, cachedSubagents);
  const baseKey = [dbStamp, walStamp, scriptStamp, workspace, catalogStamp, prevSubSigs.dbSig].join('|');
  const fullKey = [baseKey, activeLiveSig, prevSubSigs.liveSig, bgSig, hostId].join('|');

  const livePriorityIds = [];
  for (const id of knownSubagentIds) {
    if (
      liveSummaries?.[id]?.status === 'CASCADE_RUN_STATUS_RUNNING' ||
      (liveBg?.ok && (liveBg.counts.get(id) || 0) > 0)
    ) {
      livePriorityIds.push(id);
    }
  }
  const needsExpand = Boolean(
    cached?.baseReport &&
    Array.isArray(cached.baseReport.subagents) &&
    [...expandIds, ...livePriorityIds].some((id) => cached.baseReport.subagents.some((s) => s.conversation_id === id && s.recent_steps_omitted))
  );
  if (cached && cached.key === fullKey && !needsExpand) {
    const reportVersion = computeReportVersion(activeId, cached.key, showAll, expandIds);
    if (clientVersion && clientVersion === reportVersion) {
      return { unchanged: true, report_version: reportVersion };
    }
    return shapeReportView(cached.report, reportVersion, showAll, expandIds);
  }

  const prevExpanded = Array.isArray(cached?.expandedIds) ? cached.expandedIds : [];
  const mergedExpandIds = parseExpandIds([...expandIds, ...prevExpanded]);
  const workerExpandIds = parseExpandIds([...expandIds, ...livePriorityIds, ...prevExpanded]);
  let baseParsed;
  let storedBaseKey = baseKey;
  let storedFullKey = fullKey;
  if (cached && cached.baseKey === baseKey && cached.baseReport && !needsExpand) {
    baseParsed = cached.baseReport;
  } else {
    baseParsed = await runReportWorker({
      db,
      model_catalog: existsSync(CATALOG_PATH) ? CATALOG_PATH : '',
      workspace,
      include_text: false,
      subagent_steps_limit: SUBAGENT_STEPS_LIMIT,
      expand_subagent_ids: workerExpandIds,
      known_subagent_ids: knownSubagentIds,
      active_subagent_ids: livePriorityIds,
    }, cached ? 20_000 : 45_000);
    const nextIds = collectChildConversationIds(activeId, liveSummaries, baseParsed.subagents);
    const nextDbParts = [];
    const nextLiveParts = [];
    const nowAfter = Date.now();
    for (const id of Array.from(nextIds).sort()) {
      let stamp = prevSubSigs.stamps.get(id);
      const liveSig = liveTrajectorySig(liveSummaries[id]);
      if (stamp === undefined) {
        const subDb = join(CONVERSATIONS, `${id}.db`);
        stamp = `${fileStamp(subDb)}@${fileStamp(`${subDb}-wal`)}`;
        rememberSubagentStat(id, nowAfter, stamp, liveSig, 0);
      }
      nextDbParts.push(`${id}@${stamp}`);
      nextLiveParts.push(`${id}@${liveSig}`);
    }
    const nextBgSig = liveBgSignature(activeId, liveBg, liveSummaries, baseParsed.subagents);
    storedBaseKey = [dbStamp, walStamp, scriptStamp, workspace, catalogStamp, nextDbParts.join(';')].join('|');
    storedFullKey = [storedBaseKey, activeLiveSig, nextLiveParts.join(';'), nextBgSig, hostId].join('|');
  }

  const parsed = structuredClone(baseParsed);
  applyLiveBackgroundTaskCounts(parsed, activeId, liveBg, liveSummaries);
  mergeLiveSubagentStates(parsed.subagents, liveSummaries);
  const isChildOfHost =
    hostId &&
    hostId !== activeId &&
    (liveSummaries[activeId]?.trajectoryMetadata?.parentConversationId === hostId ||
      cache.get(hostId)?.report?.subagents?.some((s) => s.conversation_id === activeId));
  if (isChildOfHost && !parsed.parent_conversation_id) {
    parsed.parent_conversation_id = hostId;
  }
  applyLiveAgentState(parsed, liveSummaries[activeId], Boolean(parsed.parent_conversation_id || parsed.subagent_info), 24);
  const result = {
    ...parsed,
    subagents_summary: computeSubagentsSummary(parsed.subagents),
    host_conversation_id: hostId || activeId,
    updatedAt: new Date().toISOString(),
  };
  cache.delete(activeId);
  cache.set(activeId, {
    key: storedFullKey,
    baseKey: storedBaseKey,
    baseReport: baseParsed,
    report: result,
    expandedIds: mergedExpandIds,
  });
  if (cache.size > 8) {
    const oldest = cache.keys().next().value;
    if (oldest) cache.delete(oldest);
  }
  const reportVersion = computeReportVersion(activeId, storedFullKey, showAll, expandIds);
  if (clientVersion && clientVersion === reportVersion) {
    return { unchanged: true, report_version: reportVersion };
  }
  return shapeReportView(result, reportVersion, showAll, expandIds);
}

export async function report(conversationId, workspaceUri, targetId, options = {}) {
  const format = options.format === 'text' ? 'text' : '';
  const showAll = options.subagents === 'all';
  const expandIds = parseExpandIds(options.expand);
  const clientVersion = typeof options.v === 'string' ? options.v.trim() : '';
  const reqKey = `${conversationId || ''}|${targetId || ''}|${workspaceUri || ''}|${format}|${showAll ? '1' : '0'}|${expandIds.join(',')}|${clientVersion}`;
  const existing = inflightReports.get(reqKey);
  if (existing) return existing;
  const p = computeReport(conversationId, workspaceUri, targetId, { format, subagents: options.subagents, expand: expandIds, v: clientVersion }).finally(() => {
    inflightReports.delete(reqKey);
  });
  inflightReports.set(reqKey, p);
  return p;
}

const isMain = Boolean(
  process.argv[1] && (
    process.platform === 'win32'
      ? fileURLToPath(import.meta.url).toLowerCase() === resolve(process.argv[1]).toLowerCase()
      : fileURLToPath(import.meta.url) === resolve(process.argv[1])
  )
);

if (isMain && !process.argv.includes('--hook')) {
  const { Response, SidecarApp } = await import('sidecar_sdk');
  const app = new SidecarApp();

  app.page('/', () => new Response(readFileSync(join(HERE, 'index.html'), 'utf8'), { contentType: 'text/html' }));

  app.api('/api/report', async (data) => {
    try {
      return await report(data.conversationId, data.workspace, data.targetId, {
        v: data.v,
        subagents: data.subagents,
        expand: data.expand,
        format: data.format,
      });
    } catch (err) {
      return { error: 'failed', message: err.message };
    }
  }, 'GET');

  app.api('/api/config', async () => {
    return { ok: true, hookConfig: readHookConfig() };
  }, 'GET');

  app.api('/api/config', async (data) => {
    try {
      return { ok: true, hookConfig: writeHookConfig(data || {}) };
    } catch (err) {
      return { ok: false, error: err.message };
    }
  }, 'POST');

  app.run();
  refreshCatalog();
}
