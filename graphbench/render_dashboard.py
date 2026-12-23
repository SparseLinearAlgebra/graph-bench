#!/usr/bin/env python3
"""
Render dashboard/index.html from results/ (single self-contained file).

Data sources:
  results/hosts.json     host/device registry
  results/runs.jsonl     benchmark records (long format)
  metafiles/dataset.json graph metadata (vertices/edges)

The dashboard is a single HTML file: ECharts from CDN, all data inlined.
Everything (hosts, devices, tools, algorithms, graphs) is derived from the
data, so adding new hardware or benchmarks requires no code changes.

View: light theme; top-level plot-group tabs, each with its own 25vw filter
sidebar (Algorithms / Graphs / hardware sections; CPUs are selected by
physical model — one row per host — and GPUs by device; the Data tab keeps
the full device list with attribute chips Type/Vendor/Form/Class, OR within
a row, AND across rows; Absolute time and Data also get Tools):

  GPU vs CPU      one CPU (physical model) + one GPU, single-select; bars:
                  spla on the CPU (PoCL), spla on the GPU, gunrock on the
                  GPU; x = graph, y = speedup vs LAGraph on the CPU (log)
  GPU scalability spla on GPUs, one color per device; x = graph,
                  y = nnz/s/core (log)
  iGPU vs CPU     per selected CPU (processor with an iGPU): spla on the
                  iGPU + spla on the CPU (PoCL), grouped per processor;
                  x = graph, y = speedup vs LAGraph on the same CPU (log)
  Absolute time   any selected CPU x tool and GPU x tool pair; x = graph,
                  y = ms (log)
  Data            hosts panel (host/OS/CPU/RAM/GPUs from the registry)
                  + raw records table

Bars are drawn bottom-to-top: values are plotted as log10 on a LINEAR axis
(ECharts anchors true-log bars at 1.0, which hangs values < 1 from the top).

Usage:  python3 -m graphbench render dashboard
"""

import json
from datetime import datetime, timezone

from . import config, stats

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"
DATASET_FILE = config.ROOT / "metafiles" / "dataset.json"
OUT_FILE = config.ROOT / "dashboard" / "index.html"


def load_graphs():
    """{graph_id: {vertices, edges, nnz}} from dataset.json."""
    graphs = {}
    for g in json.loads(DATASET_FILE.read_text())["graphs"]:
        gid = g["source-file"].removesuffix(".mtx")
        rows, _cols, nnz = (int(x) for x in g["size"].split())
        # undirected graphs are stored with both directions -> nnz = 2*edges
        edges = nnz // 2 if g.get("type") == "unordered" else nnz
        graphs[gid] = {"vertices": rows, "edges": edges, "nnz": nnz}
    return graphs


def load_payload():
    hosts_doc = json.loads(HOSTS_FILE.read_text())["hosts"]
    # stats.load_runs tolerates torn final lines and non-object JSON lines
    # (warns on stderr) instead of crashing on them.
    runs = stats.load_runs(RUNS_FILE)

    hosts = {}
    for h in hosts_doc:
        devs = {}
        for d in h["devices"]:
            info = {
                "name": d.get("name", d["id"]),
                "vendor": d.get("vendor", ""),
                "type": d.get("type", ""),
            }
            if d.get("label"):
                info["label"] = d["label"]
            if d.get("form_factor"):
                info["ff"] = d["form_factor"]
            if "mobile" in d:
                info["mob"] = d["mobile"]
            if "cores" in d:
                info["cores"] = d["cores"]
            devs[d["id"]] = info
        hosts[h["id"]] = {
            "os": h.get("os", ""),
            "cpu": h.get("cpu", ""),
            "ram": h.get("ram_gib"),
            "swap": h.get("swap_gib"),
            "devices": devs,
        }

    # compact records (small keys keep the inlined payload lean)
    compact = [
        {
            "h": r["host"],
            "d": r["device"],
            "t": r["tool"],
            "a": r["algo"],
            "g": r["graph"],
            "st": r["status"],
            "ts": r["ts"],
            "av": r.get("avg_ms"),
            "sd": r.get("sd_ms"),
            "mn": r.get("min_ms"),
            "mx": r.get("max_ms"),
        }
        for r in runs
    ]

    return {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "hosts": hosts,
        "graphs": load_graphs(),
        "runs": compact,
    }


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>graph-bench — results dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
  :root {
    --bg: #f3f5f9; --panel: #ffffff; --border: #e2e8f0;
    --fg: #1e293b; --dim: #64748b; --accent: #2563eb;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { padding: 16px 24px 0; background: var(--panel);
           border-bottom: 1px solid var(--border); }
  header .head { display: flex; align-items: baseline; justify-content: space-between;
                 gap: 12px; }
  header h1 { margin: 0 0 2px; font-size: 20px; font-weight: 650; }
  header .doclink { color: var(--dim); font-size: 12.5px; text-decoration: none;
                    white-space: nowrap; }
  header .doclink:hover { color: var(--accent); text-decoration: underline; }
  header .sub { color: var(--dim); font-size: 12.5px; padding-bottom: 10px; }

  .gtabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .gtab { border: 1px solid var(--border); background: #f8fafc; color: var(--dim);
          border-radius: 8px; padding: 7px 14px; font-size: 13.5px; cursor: pointer; }
  .gtab:hover { border-color: var(--accent); color: var(--accent); }
  .gtab.active { background: var(--accent); border-color: var(--accent); color: #fff;
                 font-weight: 600; }

  .layout { display: flex; align-items: flex-start; }
  .sidebar { width: 25vw; min-width: 240px; flex-shrink: 0; position: sticky; top: 0;
             height: 100vh; overflow-y: auto; background: var(--panel);
             border-right: 1px solid var(--border); padding: 14px 14px 24px; }
  .side-title { margin: 0 2px 10px; font-size: 13.5px; font-weight: 650; color: var(--fg); }
  .fsec { margin-bottom: 16px; }
  .panehdr { font-size: 12px; color: var(--dim); margin-bottom: 6px;
             display: flex; align-items: center; gap: 4px; }
  .panehdr a { color: var(--accent); cursor: pointer; text-decoration: none; }
  .panehdr .seclbl { font-weight: 650; color: var(--fg); margin-right: 6px; }
  .panehdr .sec-cnt { margin-left: auto; opacity: .7; font-size: 11px; }
  .fsec label { display: flex; gap: 7px; align-items: center; padding: 4px 2px;
                cursor: pointer; font-size: 13px; border-radius: 5px; }
  .fsec label:hover { background: #f1f5f9; }
  .fsec input { accent-color: var(--accent); }
  .devgroup { font-size: 11px; font-weight: 650; text-transform: uppercase;
              letter-spacing: .05em; color: var(--dim); margin: 9px 2px 2px; }
  .devgroup:first-of-type { margin-top: 2px; }
  .badge { color: var(--dim); font-size: 11px; white-space: nowrap; }
  .attrrow { display: flex; align-items: center; gap: 5px; margin: 5px 2px; }
  .attrrow .attrlbl { font-size: 10.5px; color: var(--dim); width: 46px; flex-shrink: 0;
                      text-transform: uppercase; letter-spacing: .04em; }
  .chip { border: 1px solid var(--border); background: #f8fafc; color: var(--dim);
          border-radius: 10px; padding: 1.5px 8px; font-size: 11.5px; cursor: pointer;
          white-space: nowrap; user-select: none; }
  .chip:hover { border-color: var(--accent); color: var(--accent); }
  .chip.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .devgroup.hidden, .fsec label.hidden { display: none; }

  .main { flex: 1; min-width: 0; padding: 16px 24px;
          display: flex; flex-direction: column; gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
          padding: 14px 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, .04); }
  .card h2 { margin: 0 0 2px; font-size: 15px; font-weight: 650; }
  .note { color: var(--dim); font-size: 12px; margin: 0 0 10px; }
  .subcard { border: 1px solid var(--border); border-radius: 8px;
             padding: 10px 12px 4px; margin-bottom: 12px; }
  .subcard:last-child { margin-bottom: 0; }
  .subcard h3 { margin: 0 0 4px; font-size: 13px; font-weight: 600; color: #334155; }
  .chart { width: 100%; height: 340px; }
  .empty { color: var(--dim); font-style: italic; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 5px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--dim); font-weight: 600; position: sticky; top: 0; background: var(--panel); }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr.err td { color: #dc2626; }
  footer { color: var(--dim); font-size: 12px; padding: 4px 24px 20px; }
  @media (max-width: 900px) {
    .layout { flex-direction: column; }
    .sidebar { width: 100%; height: auto; position: static;
               border-right: none; border-bottom: 1px solid var(--border); }
  }
</style>
</head>
<body>
<header>
  <div class="head">
    <h1>graph-bench — results dashboard</h1>
    <!-- Relative: the dashboard deploys at /dashboard/, docs at /docs/ -->
    <a class="doclink" href="../docs/">Documentation</a>
  </div>
  <div class="sub" id="subtitle"></div>
  <nav class="gtabs" id="gtabs"></nav>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="side-title">Filters</div>
    <div id="sidebar-content"></div>
  </aside>
  <main class="main">
    <section class="card" id="group-card">
      <h2 id="group-title"></h2>
      <p class="note" id="group-note"></p>
      <div id="charts"></div>
    </section>
    <section class="card" id="hosts-card">
      <h2>Hosts</h2>
      <p class="note" id="hosts-note"></p>
      <div class="tablewrap"><table id="htbl">
        <thead><tr>
          <th>host</th><th>OS</th><th>CPU</th><th>RAM</th><th>GPUs</th>
        </tr></thead>
        <tbody></tbody>
      </table></div>
    </section>
    <section class="card" id="table-card">
      <h2>Records</h2>
      <p class="note" id="table-note"></p>
      <div class="tablewrap"><table id="tbl">
        <thead><tr>
          <th>algo</th><th>graph</th><th>host</th><th>device</th><th>tool</th>
          <th class="num">avg ms</th><th class="num">sd</th><th class="num">min</th>
          <th class="num">max</th><th>status</th><th>ts</th>
        </tr></thead>
        <tbody></tbody>
      </table></div>
    </section>
  </main>
</div>

<footer id="footer"></footer>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);

const TOOL_COLORS = { spla: "#2563eb", gunrock: "#ea580c", lagraph: "#16a34a" };
const SYMBOLS = ["circle", "rect", "roundRect", "triangle", "diamond", "pin", "arrow", "capsule"];
const ALGO_ORDER = ["bfs", "sssp", "pr", "tc"];

// ---- derived indexes -------------------------------------------------------
const hostIds = Object.keys(DATA.hosts).sort();
const deviceIds = [...new Set(hostIds.flatMap(h => Object.keys(DATA.hosts[h].devices)))].sort();
const tools = [...new Set(DATA.runs.map(r => r.t))].sort();
// only offer graphs that actually have records
const graphs = [...new Set(DATA.runs.map(r => r.g))]
  .filter(g => DATA.graphs[g])
  .sort((a, b) => DATA.graphs[a].edges - DATA.graphs[b].edges);
const ALGOS = ALGO_ORDER.filter(a => DATA.runs.some(r => r.a === a));
const okRuns = DATA.runs.filter(r => r.st === "ok");

const devSymbol = {};
deviceIds.forEach((d, i) => devSymbol[d] = SYMBOLS[i % SYMBOLS.length]);
const devName = (h, d) => DATA.hosts[h]?.devices[d]?.label
  ?? DATA.hosts[h]?.devices[d]?.name ?? d;
const devHostsOf = (d) => hostIds.filter(h => DATA.hosts[h].devices[d]);
const devMulti = {};
deviceIds.forEach(d => devMulti[d] = devHostsOf(d).length > 1);

// physical CPU model, cleaned for display ("... CPU @ 3.40GHz" -> "...")
const cpuLabel = h => (DATA.hosts[h]?.cpu || h)
  .replace(/\s+CPU @ [\d.]+GHz$/, "")
  .replace(/\s+with Radeon Graphics$/, "");

// device attributes (from the registry): vendor group + form-factor badge
const VENDOR_LABEL = { nvidia: "NVIDIA", amd: "AMD", intel: "Intel",
                       img: "Imagination", unknown: "Other" };
const VENDOR_ORDER = ["nvidia", "amd", "intel", "img", "unknown"];
const devInfo = (d) => {
  for (const h of hostIds)
    if (DATA.hosts[h].devices[d]) return DATA.hosts[h].devices[d];
  return { name: d, vendor: "unknown", type: "" };
};
// "host, host, ..." — or "host: vendor, ..." when the vendor differs per host
const devHosts = (d) => {
  const hs = devHostsOf(d);
  const vendors = new Set(hs.map(h => DATA.hosts[h].devices[d].vendor || "unknown"));
  return vendors.size <= 1
    ? hs.join(", ")
    : hs.map(h => `${h}: ${DATA.hosts[h].devices[d].vendor || "unknown"}`).join(", ");
};
const devBadge = (info) => {
  if (info.type === "cpu") return "CPU";
  if (info.ff === "integrated") return "GPU · integrated";
  if (info.ff === "discrete") return info.mob ? "GPU · mobile" : "GPU · desktop";
  return "GPU";
};
// hosts that carry an integrated GPU (the iGPU is defined by the processor)
const iGPUHosts = hostIds.filter(h =>
  Object.values(DATA.hosts[h].devices).some(d => d.type === "gpu" && d.ff === "integrated"));
const allGPUs = deviceIds.filter(d => devInfo(d).type === "gpu");

const fmt = (v, nd = 3) => v == null ? "—" : Number(v).toFixed(nd);
const el = (id) => document.getElementById(id);

// ---- plot groups -------------------------------------------------------------
// Each group is a top-level tab with its own filter panel and its own chart
// builder. x = graph (category), y = log scale, one bar chart per selected
// algo. Series encoding: color = tool; a device present on several hosts
// gets one series per host, disambiguated as "tool · device (host)".
const GROUPS = [
  ["gpu-cpu", "GPU vs CPU",
   "Pick one CPU (by physical model) and one GPU. Bars per graph: spla on the CPU (PoCL), spla on the GPU, gunrock on the GPU. y = speedup vs LAGraph on the selected CPU (1.0× = LAGraph's speed)."],
  ["scalability", "GPU scalability",
   "spla throughput normalized by shader-core count (registry cores); one color per device. x = graph, y = nnz/s/core."],
  ["igpu-cpu", "iGPU vs CPU",
   "Per selected CPU (a processor with an integrated GPU): spla on the iGPU + spla on the CPU (PoCL), grouped per processor. y = speedup vs LAGraph on the same CPU."],
  ["absolute", "Absolute time",
   "Average runtime (ms, log scale) for each selected CPU × tool and GPU × tool pair."],
  ["data", "Data",
   "Raw records table (respects all filters)."],
];
const Y_LABEL = { "gpu-cpu": "speedup ×", "scalability": "nnz/s/core",
                  "igpu-cpu": "speedup ×", "absolute": "ms" };

// which devices may appear in a group's device list (scalability / data)
const HW_ELIGIBLE = {
  "scalability": d => devInfo(d).type === "gpu",
  "data":        () => true,
};

// ---- state (independent per plot group) --------------------------------------
// Hardware selection lives in state[gid].cpu / state[gid].gpu, shaped per group:
//   gpu-cpu:     single-select (string | null)
//   igpu-cpu:    cpu = Set of hosts carrying an iGPU
//   absolute:    cpu = Set of hosts, gpu = Set of devices
//   scalability/data: hw = Set of device ids
const state = {};
for (const [gid] of GROUPS) {
  state[gid] = {
    algo: new Set(ALGOS),
    graph: new Set(graphs),
    tools: new Set(tools),
    attr: { type: new Set(), vendor: new Set(), form: new Set(), cls: new Set() },
    hw: new Set(deviceIds),
    cpu: null, gpu: null,
  };
}
// Default selections (need at least one host; an empty registry is
// handled at the bottom of this script).
if (hostIds.length) {
  state["gpu-cpu"].cpu = hostIds[0];
  state["gpu-cpu"].gpu = Object.keys(DATA.hosts[hostIds[0]].devices)
    .find(d => DATA.hosts[hostIds[0]].devices[d].type === "gpu") || null;
  state["igpu-cpu"].cpu = new Set(iGPUHosts);
  state["absolute"].cpu = new Set(hostIds);
  state["absolute"].gpu = new Set(allGPUs);
}
let activeGroup = "gpu-cpu";

// ---- attribute chips (per group, per (host, device) instance) -----------------
// Semantics: OR within a row, AND across rows; a row with no active chip is
// unconstrained. Attributes are per (host, device) INSTANCE — the same device
// id can differ across hosts — so the filter matches instances: a record is
// included when its instance matches, and a device row is hidden only when
// NONE of its instances match. Checkbox state is preserved.
const ATTR_ROWS = [
  ["type",   "Type",   [["cpu", "CPU"], ["gpu", "GPU"]]],
  ["vendor", "Vendor", [["nvidia", "NVIDIA"], ["amd", "AMD"], ["intel", "Intel"], ["img", "IMG"]]],
  ["form",   "Form",   [["integrated", "integrated"], ["discrete", "discrete"]]],
  ["cls",    "Class",  [["desktop", "desktop"], ["mobile", "mobile"]]],
];
const devClass = (info) =>
  info.type === "gpu" && info.ff === "discrete" ? (info.mob ? "mobile" : "desktop") : null;
const hwAttrMatch = (gid, h, d) => {
  const info = DATA.hosts[h]?.devices[d];
  if (!info) return false;
  const af = state[gid].attr;
  if (af.type.size && !af.type.has(info.type)) return false;
  if (af.vendor.size && !af.vendor.has(info.vendor || "unknown")) return false;
  if (af.form.size && !af.form.has(info.ff || "unknown")) return false;
  if (af.cls.size) {
    const cls = devClass(info);
    if (!cls || !af.cls.has(cls)) return false;
  }
  return true;
};
const hwVisible = (gid, d) =>
  HW_ELIGIBLE[gid](d) && hostIds.some(h => DATA.hosts[h].devices[d] && hwAttrMatch(gid, h, d));

// ---- top-level group tabs ------------------------------------------------------
function buildGroupTabs() {
  const nav = el("gtabs");
  for (const [gid, label] of GROUPS) {
    const b = document.createElement("button");
    b.className = "gtab" + (gid === activeGroup ? " active" : "");
    b.textContent = label;
    b.onclick = () => switchGroup(gid);
    nav.append(b);
  }
}

function switchGroup(gid) {
  activeGroup = gid;
  document.querySelectorAll(".gtab").forEach((b, i) =>
    b.classList.toggle("active", GROUPS[i][0] === gid));
  buildSidebar();
  renderMain();
}

// ---- filter sidebar (rebuilt per group) ----------------------------------------
function sectionsFor(gid) {
  switch (gid) {
    case "gpu-cpu":
      return [["algo", "Algorithms"], ["graph", "Graphs"],
              ["cpu", "CPU"], ["gpu", "GPU"]];
    case "scalability":
      return [["algo", "Algorithms"], ["graph", "Graphs"], ["hw", "Hardware"]];
    case "igpu-cpu":
      return [["algo", "Algorithms"], ["graph", "Graphs"], ["cpu", "CPU"]];
    case "absolute":
      return [["algo", "Algorithms"], ["graph", "Graphs"],
              ["cpu", "CPU"], ["gpu", "GPU"], ["tools", "Tools"]];
    default: // data
      return [["algo", "Algorithms"], ["graph", "Graphs"],
              ["hw", "Devices"], ["tools", "Tools"]];
  }
}

// multi-select row: state[gid][key] is a Set of values
function makeItem(gid, key, value, labelNode) {
  const l = document.createElement("label");
  const c = document.createElement("input");
  c.type = "checkbox"; c.checked = state[gid][key].has(value); c.value = value;
  c.onchange = () => {
    c.checked ? state[gid][key].add(value) : state[gid][key].delete(value);
    updateSectionCounts();
    renderMain();
  };
  l.append(c, labelNode);
  return l;
}

// single-select row: state[gid][key] is a plain value (or null)
function makeRadio(gid, key, value, labelNode) {
  const l = document.createElement("label");
  const c = document.createElement("input");
  c.type = "checkbox"; c.checked = state[gid][key] === value; c.value = value;
  c.onchange = () => {
    state[gid][key] = c.checked ? value : null;
    syncChecks(key);
    updateSectionCounts();
    renderMain();
  };
  l.append(c, labelNode);
  return l;
}

function buildSidebar() {
  const gid = activeGroup, st = state[gid];
  const side = el("sidebar-content");
  side.innerHTML = "";
  for (const [key, label] of sectionsFor(gid)) {
    const sec = document.createElement("div");
    sec.className = "fsec";
    sec.dataset.sec = key;
    const hdr = document.createElement("div");
    hdr.className = "panehdr";
    const seclbl = document.createElement("span");
    seclbl.className = "seclbl";
    seclbl.textContent = label;
    const aAll = document.createElement("a"); aAll.textContent = "all";
    const aNone = document.createElement("a"); aNone.textContent = "none";
    const cnt = document.createElement("span");
    cnt.className = "sec-cnt";
    if (key === "hw") {
      // all/none act on the attribute-filter-visible devices only
      aAll.onclick = () => {
        for (const d of deviceIds) if (hwVisible(gid, d)) st.hw.add(d);
        syncChecks("hw"); updateSectionCounts(); renderMain();
      };
      aNone.onclick = () => {
        for (const d of deviceIds) if (hwVisible(gid, d)) st.hw.delete(d);
        syncChecks("hw"); updateSectionCounts(); renderMain();
      };
    } else if (key === "cpu" || key === "gpu") {
      const store = st[key];
      const values = key === "cpu" ? (gid === "igpu-cpu" ? iGPUHosts : hostIds) : allGPUs;
      aAll.onclick = () => { store.clear(); values.forEach(v => store.add(v));
                             syncChecks(key); updateSectionCounts(); renderMain(); };
      aNone.onclick = () => { store.clear();
                              syncChecks(key); updateSectionCounts(); renderMain(); };
    } else {
      const values = key === "algo" ? ALGOS : key === "graph" ? graphs : tools;
      aAll.onclick = () => { st[key] = new Set(values); syncChecks(key); updateSectionCounts(); renderMain(); };
      aNone.onclick = () => { st[key] = new Set(); syncChecks(key); updateSectionCounts(); renderMain(); };
    }
    hdr.append(seclbl);
    const single = gid === "gpu-cpu" && (key === "cpu" || key === "gpu");
    if (!single)
      hdr.append(aAll, document.createTextNode(" / "), aNone);
    hdr.append(cnt);
    sec.append(hdr);

    if (key === "hw") {
      // attribute filter chips (OR within a row, AND across rows); the Type
      // row is pointless where HW_ELIGIBLE already restricts to one type
      for (const [attr, alabel, opts] of ATTR_ROWS) {
        if (gid === "scalability" && attr === "type") continue;
        const row = document.createElement("div");
        row.className = "attrrow";
        const lb = document.createElement("span");
        lb.className = "attrlbl";
        lb.textContent = alabel;
        row.append(lb);
        for (const [val, txt] of opts) {
          const ch = document.createElement("span");
          ch.className = "chip" + (st.attr[attr].has(val) ? " active" : "");
          ch.textContent = txt;
          ch.onclick = () => {
            st.attr[attr].has(val) ? st.attr[attr].delete(val) : st.attr[attr].add(val);
            ch.classList.toggle("active");
            applyHwVisibility();
          };
          row.append(ch);
        }
        sec.append(row);
      }
      // device rows: CPU group first, then GPU groups by vendor
      const eligible = deviceIds.filter(d => HW_ELIGIBLE[gid](d));
      const addGroup = (title, ds) => {
        if (!ds.length) return;
        const gh = document.createElement("div");
        gh.className = "devgroup";
        gh.textContent = title;
        sec.append(gh);
        for (const d of ds.sort()) {
          const info = devInfo(d);
          const idSpan = document.createElement("span");
          idSpan.textContent = info.label ?? info.name;
          idSpan.style.flex = "1";
          const l = makeItem(gid, "hw", d, idSpan);
          const b = document.createElement("span");
          b.className = "badge";
          b.textContent = devBadge(info);
          l.title = `${d} — ${devHosts(d)}`;
          l.append(b);
          sec.append(l);
        }
      };
      addGroup("CPU", eligible.filter(d => devInfo(d).type === "cpu"));
      for (const v of VENDOR_ORDER)
        addGroup(VENDOR_LABEL[v] || v,
                 eligible.filter(d => devInfo(d).type === "gpu"
                                       && (devInfo(d).vendor || "unknown") === v));
    } else if (key === "cpu") {
      // CPUs are physical: one row per host, labelled by CPU model
      const hosts = gid === "igpu-cpu" ? iGPUHosts : hostIds;
      const single = gid === "gpu-cpu";
      for (const h of hosts) {
        const idSpan = document.createElement("span");
        idSpan.textContent = cpuLabel(h);
        idSpan.style.flex = "1";
        const l = single ? makeRadio(gid, "cpu", h, idSpan)
                         : makeItem(gid, "cpu", h, idSpan);
        const b = document.createElement("span");
        b.className = "badge";
        b.textContent = h;
        l.title = `${DATA.hosts[h].cpu} — host ${h}`;
        l.append(b);
        sec.append(l);
      }
    } else if (key === "gpu") {
      const single = gid === "gpu-cpu";
      for (const d of allGPUs) {
        const info = devInfo(d);
        const idSpan = document.createElement("span");
        idSpan.textContent = info.label ?? info.name;
        idSpan.style.flex = "1";
        const l = single ? makeRadio(gid, "gpu", d, idSpan)
                         : makeItem(gid, "gpu", d, idSpan);
        const b = document.createElement("span");
        b.className = "badge";
        b.textContent = devHosts(d);
        l.title = `${d} — ${devHosts(d)}`;
        l.append(b);
        sec.append(l);
      }
    } else {
      const items = key === "algo"
        ? ALGOS.map(a => [a, a])
        : key === "graph"
          ? graphs.map(g => [g, `${g} (${DATA.graphs[g].edges})`])
          : tools.map(t => [t, t]);
      for (const [value, lbl] of items)
        sec.append(makeItem(gid, key, value, document.createTextNode(lbl)));
    }
    side.append(sec);
  }
  applyHwVisibility();
  updateSectionCounts();
}

function syncChecks(key) {
  const val = state[activeGroup][key];
  document.querySelectorAll(`.fsec[data-sec="${key}"] input`).forEach(c => {
    c.checked = val instanceof Set ? val.has(c.value) : val === c.value;
  });
}

function applyHwVisibility() {
  const gid = activeGroup;
  const sec = document.querySelector('.fsec[data-sec="hw"]');
  if (!sec) return;
  sec.querySelectorAll("label").forEach(l =>
    l.classList.toggle("hidden", !hwVisible(gid, l.querySelector("input").value)));
  sec.querySelectorAll(".devgroup").forEach(gh => {
    let empty = true, n = gh.nextElementSibling;
    while (n && !n.classList.contains("devgroup")) {
      if (n.tagName === "LABEL" && !n.classList.contains("hidden")) empty = false;
      n = n.nextElementSibling;
    }
    gh.classList.toggle("hidden", empty);
  });
  updateSectionCounts();
  renderMain();
}

function updateSectionCounts() {
  const gid = activeGroup, st = state[gid];
  for (const [key] of sectionsFor(gid)) {
    const cnt = document.querySelector(`.fsec[data-sec="${key}"] .sec-cnt`);
    if (!cnt) continue;
    if (key === "hw") {
      const vis = deviceIds.filter(d => hwVisible(gid, d));
      cnt.textContent = `${vis.filter(d => st.hw.has(d)).length}/${vis.length}`;
    } else if (key === "cpu") {
      const total = gid === "igpu-cpu" ? iGPUHosts.length : hostIds.length;
      const sel = st.cpu instanceof Set ? st.cpu.size : (st.cpu ? 1 : 0);
      cnt.textContent = `${sel}/${total}`;
    } else if (key === "gpu") {
      const sel = st.gpu instanceof Set ? st.gpu.size : (st.gpu ? 1 : 0);
      cnt.textContent = `${sel}/${allGPUs.length}`;
    } else {
      const total = key === "algo" ? ALGOS.length : key === "graph" ? graphs.length : tools.length;
      cnt.textContent = `${st[key].size}/${total}`;
    }
  }
}

// ---- charts --------------------------------------------------------------------
const instances = new Map();
function chartFor(div) {
  if (!instances.has(div.id)) instances.set(div.id, echarts.init(div));
  return instances.get(div.id);
}

const AXIS = { axisLine: { lineStyle: { color: "#cbd5e1" } },
               axisLabel: { color: "#64748b" }, splitLine: { lineStyle: { color: "#eef2f7" } } };

// ---- bottom-to-top bars on a log scale -----------------------------------------
// ECharts anchors bars at 1.0 (log=0) on a true log axis, so values < 1 hang from
// the top. Instead we plot log10(value) on a LINEAR axis: bars then grow from the
// axis floor (bottom) up to the value, and the axis is labelled with powers of 10.
const toLog = v => (v != null && v > 0) ? Math.log10(v) : null;
const fromLog = v => 10 ** v;
function fmtLogTick(logv) {
  const v = 10 ** logv;
  if (v >= 1000) return (v / 1000) + "K";
  if (v >= 1 && Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
  return parseFloat(v.toPrecision(2)).toString();
}
// linear (log10) axis bounds: data extent padded 1.5x, snapped to half-decade.
// The axis is SHIFTED so its floor is 0 — ECharts anchors bars at 0 whenever 0
// is inside the axis range, so an unshifted range containing 0 (i.e. values
// spanning 1.0) would make sub-1.0 bars hang from the 1.0 line instead of
// growing from the bottom. shift = the log10 value at the axis floor.
function logAxisBounds(vals) {
  const v = vals.filter(x => x != null && x > 0);
  if (!v.length) return { max: 1, shift: 0 };
  const lo = Math.floor(Math.log10(Math.min(...v) / 1.5) * 2) / 2;
  const hi = Math.ceil(Math.log10(Math.max(...v) * 1.5) * 2) / 2;
  return { max: hi - lo, shift: lo };
}

// distinct color per competitor series — stable across filter changes
const PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2",
                 "#db2777", "#ca8a04", "#4f46e5", "#059669", "#dc2626",
                 "#7c3aed", "#0d9488", "#b45309", "#be185d", "#1d4ed8",
                 "#65a30d", "#9f1239", "#0369a1", "#7e22ce", "#4d7c0f",
                 "#c2410c", "#15803d", "#a21caf", "#334155"];
const colorMap = keys => {
  const m = {};
  keys.forEach((k, i) => m[k] = PALETTE[i % PALETTE.length]);
  return m;
};
// scalability: one color per device
const devColor = colorMap(deviceIds);
// iGPU vs CPU: one color per (host, device) competitor
const igpuKeys = [];
for (const h of iGPUHosts)
  for (const d of Object.keys(DATA.hosts[h].devices)) {
    const info = DATA.hosts[h].devices[d];
    const competitor = (info.type === "gpu" && info.ff === "integrated") || d === "pocl-cpu";
    if (competitor && okRuns.some(r => r.t === "spla" && r.d === d && r.h === h))
      igpuKeys.push(`${h}:${d}`);
  }
const igpuColor = colorMap(igpuKeys);
// absolute: one color per (host, device, tool) series that has data
const absKeys = [];
for (const h of hostIds)
  for (const d of Object.keys(DATA.hosts[h].devices))
    if (DATA.hosts[h].devices[d].type === "cpu")
      for (const t of tools)
        if (okRuns.some(r => r.t === t && r.d === d && r.h === h))
          absKeys.push(`${h}:${d}:${t}`);
for (const d of allGPUs)
  for (const hh of devHostsOf(d))
    for (const t of tools)
      if (okRuns.some(r => r.t === t && r.d === d && r.h === hh))
        absKeys.push(`${hh}:${d}:${t}`);
const absColor = colorMap(absKeys);

// (tool, device[, host]) combos implied by the selected hardware of a group
function seriesCombos(gid) {
  const st = state[gid];
  const combos = [], seen = new Set();
  const add = (t, d, h) => {
    const k = `${t}|${d}|${h ?? "*"}`;
    if (!seen.has(k)) { seen.add(k); combos.push({ t, d, h }); }
  };
  if (gid === "gpu-cpu") {
    // one CPU (host) + one GPU: spla on the CPU (PoCL), spla + gunrock on the GPU
    const h = st.cpu, g = st.gpu;
    if (h && g) {
      if (DATA.hosts[h].devices["pocl-cpu"]) add("spla", "pocl-cpu", h);
      for (const hh of devHostsOf(g)) add("spla", g, hh);
      for (const hh of devHostsOf(g)) add("gunrock", g, hh);
    }
  } else if (gid === "igpu-cpu") {
    // per selected CPU (host): spla on each iGPU + spla on the PoCL CPU
    for (const h of st.cpu) {
      for (const d of Object.keys(DATA.hosts[h].devices)) {
        const info = DATA.hosts[h].devices[d];
        if (info.type === "gpu" && info.ff === "integrated") add("spla", d, h);
      }
      if (DATA.hosts[h].devices["pocl-cpu"]) add("spla", "pocl-cpu", h);
    }
  } else if (gid === "scalability") {
    for (const d of deviceIds)
      if (HW_ELIGIBLE[gid](d) && st.hw.has(d)) add("spla", d);
  } else if (gid === "absolute") {
    for (const h of st.cpu)
      for (const t of tools) if (st.tools.has(t))
        for (const d of Object.keys(DATA.hosts[h].devices))
          if (DATA.hosts[h].devices[d].type === "cpu") add(t, d, h);
    for (const d of st.gpu)
      for (const t of tools) if (st.tools.has(t))
        for (const hh of devHostsOf(d)) add(t, d, hh);
  } else { // data
    for (const d of deviceIds)
      if (HW_ELIGIBLE[gid](d) && st.hw.has(d))
        for (const t of tools) if (st.tools.has(t)) add(t, d);
  }
  return combos;
}

function seriesName(gid, t, d, h) {
  if (gid === "gpu-cpu")
    return d === "pocl-cpu" ? "spla on PoCL (CPU)" : `${t} on ${d}`;
  if (gid === "igpu-cpu")
    return d === "pocl-cpu" ? `spla on PoCL (${h})` : `spla on ${d} (${h})`;
  if (gid === "absolute")
    return DATA.hosts[h]?.devices[d]?.type === "cpu"
      ? `${t} on ${cpuLabel(h)}`
      : `${t} on ${d}`;
  return `${t} · ${d}${devMulti[d] ? ` (${h})` : ""}`;
}

function seriesColor(gid, t, d, h) {
  if (gid === "scalability") return devColor[d];        // one color per device
  if (gid === "gpu-cpu")
    return d === "pocl-cpu" ? "#64748b" : (TOOL_COLORS[t] || "#888");
  if (gid === "igpu-cpu") return igpuColor[`${h}:${d}`] || "#888";
  if (gid === "absolute") return absColor[`${h}:${d}:${t}`] || "#888";
  return TOOL_COLORS[t] || "#888";
}

// expand combos into per-host series with per-graph values
function buildSeries(gid, a) {
  const st = state[gid];
  const gs = graphs.filter(g => st.graph.has(g));
  if (!gs.length) return [];
  // speedup baseline: LAGraph on the host CPU.
  // gpu-cpu: taken on the selected CPU's host and applied to EVERY series —
  // the GPU may live on a different host than the CPU.
  // igpu-cpu: per host (the iGPU/PoCL series share the host with the baseline).
  const baseline = {};
  if (gid === "gpu-cpu") {
    const b = {};
    for (const r of okRuns)
      if (r.a === a && r.t === "lagraph" && r.d === "host-cpu" && r.h === st.cpu)
        b[r.g] = r.av;
    for (const h of hostIds) baseline[h] = b;
  } else if (gid === "igpu-cpu") {
    for (const r of okRuns)
      if (r.a === a && r.t === "lagraph" && r.d === "host-cpu")
        (baseline[r.h] ||= {})[r.g] = r.av;
  }
  const series = [];
  for (const { t, d, h } of seriesCombos(gid)) {
    for (const hh of (h ? [h] : devHostsOf(d))) {
      const orig = gs.map(g => {
        const r = okRuns.find(r => r.a === a && r.t === t && r.d === d && r.h === hh && r.g === g);
        if (!r) return null;
        if (gid === "gpu-cpu" || gid === "igpu-cpu") {
          const b = baseline[hh]?.[g];
          // b == 0 means the baseline run was too fast to measure
          return (b != null && b > 0) ? +(b / r.av).toFixed(3) : null;
        }
        if (gid === "scalability") {
          const cores = DATA.hosts[hh].devices[d]?.cores;
          return cores ? +(DATA.graphs[g].nnz * 1000 / r.av / cores) : null;
        }
        return r.av;
      });
      const data = orig.map(toLog);  // log10 -> bars grow bottom-to-top
      if (!data.some(v => v != null)) continue;
      series.push({
        name: seriesName(gid, t, d, hh),
        color: seriesColor(gid, t, d, hh),
        symbol: devSymbol[d],
        data,
        orig,
        d,
      });
    }
  }
  // disambiguate accidental name collisions (same tool on two CPU devices)
  const seenNames = new Map();
  for (const s of series) {
    const n = seenNames.get(s.name) || 0;
    seenNames.set(s.name, n + 1);
    if (n > 0) s.name = `${s.name} (${s.d})`;
  }
  return series;
}

function groupOption(gid, a, series) {
  const st = state[gid];
  const gs = graphs.filter(g => st.graph.has(g));
  const isSpeed = gid === "gpu-cpu" || gid === "igpu-cpu";
  const allVals = series.flatMap(s => s.orig).filter(v => v != null && v > 0);
  const b = logAxisBounds(allVals);
  const markPos = -b.shift;  // axis position of 1.0 (log10 = 0)
  const showMark = isSpeed && markPos >= 0 && markPos <= b.max;
  // Rotate the x labels when many graphs are selected (the edge count moves
  // to the hover tooltip, keeping labels short). The "1.0× LAGraph baseline"
  // label is anchored at the line's END, in a reserved right margin outside
  // the plot area, so bars can never cover it.
  const rot = gs.length > 8;
  return {
    grid: { left: 70, right: showMark ? 148 : 16, top: 42, bottom: rot ? 100 : 46 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow",
      label: { formatter: p => DATA.graphs[p.axisValue]
        ? `${p.axisValue} (${DATA.graphs[p.axisValue].edges})` : p.axisValue } },
      valueFormatter: v => v == null ? "n/a"
        : isSpeed ? fmt(fromLog(b.shift + v), 2) + "×"
        : gid === "scalability" ? fromLog(b.shift + v).toExponential(2) + " nnz/s/core"
        : fmt(fromLog(b.shift + v)) + " ms" },
    legend: { type: "scroll", top: 4, left: 70, data: series.map(s => s.name) },
    xAxis: { type: "category", data: gs, ...AXIS,
             axisLabel: { color: "#64748b", interval: 0, fontSize: 11,
                          rotate: rot ? 60 : 0, align: rot ? "right" : "center" } },
    yAxis: { type: "value", name: Y_LABEL[gid], nameLocation: "middle",
             nameGap: 50, nameRotate: 90, nameTextStyle: { color: "#64748b" },
             min: 0, max: b.max, interval: 0.5, ...AXIS,
             axisLabel: { formatter: v => {
               const k = b.shift + v;  // unshifted log10 value at this tick
               return Number.isInteger(k) ? fmtLogTick(k) : "";
             }, color: "#64748b" } },
    series: series.map((s, i) => ({
      name: s.name, type: "bar",
      data: s.data.map(v => v == null ? null : v - b.shift),
      barMaxWidth: 22, barCategoryGap: "25%", barGap: "15%",
      itemStyle: { color: s.color },
      ...(showMark && i === 0 ? {
        markLine: { silent: true, symbol: "none",
          lineStyle: { type: "dashed", color: "#94a3b8" },
          label: { formatter: "1.0× LAGraph baseline", position: "end", color: "#64748b" },
          data: [{ yAxis: markPos }] }
      } : {}),
    })),
  };
}

function renderGroupCharts() {
  const gid = activeGroup, st = state[gid];
  const cont = el("charts");
  for (const [id, inst] of [...instances])
    if (id.startsWith("ch-")) { inst.dispose(); instances.delete(id); }
  cont.innerHTML = "";
  let any = false;
  for (const a of ALGOS.filter(a => st.algo.has(a))) {
    const series = buildSeries(gid, a);
    if (!series.length) continue;
    any = true;
    const sc = document.createElement("div");
    sc.className = "subcard";
    const h3 = document.createElement("h3");
    h3.textContent = a;
    const div = document.createElement("div");
    div.className = "chart";
    div.id = `ch-${gid}-${a}`;
    sc.append(h3, div);
    cont.append(sc);
    chartFor(div).setOption(groupOption(gid, a, series), true);
  }
  if (!any) cont.innerHTML = '<p class="empty">No records match the current filters.</p>';
}

function renderHosts() {
  el("hosts-note").textContent =
    "Benchmark hosts from results/hosts.json (OS as deployed for this campaign)";
  const tb = el("htbl").querySelector("tbody");
  tb.innerHTML = hostIds.map(h => {
    const H = DATA.hosts[h];
    const gpus = Object.values(H.devices)
      .filter(d => d.type === "gpu").map(d => d.label ?? d.name).join(", ") || "—";
    let ram = H.ram != null ? H.ram + " GiB" : "—";
    if (H.swap > 0) ram += ` + ${H.swap} GiB swap`;
    else if (H.swap === 0) ram += " (no swap)";
    return `<tr><td>${h}</td><td>${H.os || "—"}</td><td>${cpuLabel(h)}</td>` +
           `<td>${ram}</td><td>${gpus}</td></tr>`;
  }).join("");
}

function renderTable() {
  const st = state["data"];
  const rows = DATA.runs
    .filter(r => st.algo.has(r.a) && st.graph.has(r.g)
                 && st.tools.has(r.t) && st.hw.has(r.d) && hwAttrMatch("data", r.h, r.d))
    .sort((a, b) => (a.a + a.g + a.h + a.d + a.t).localeCompare(b.a + b.g + b.h + b.d + b.t));
  el("table-note").textContent = `${rows.length} record(s) match the current filters`;
  const tb = el("tbl").querySelector("tbody");
  tb.innerHTML = rows.map(r =>
    `<tr class="${r.st === "ok" ? "" : "err"}">` +
    `<td>${r.a}</td><td>${r.g}</td><td>${r.h}</td><td>${r.d}</td><td>${r.t}</td>` +
    `<td class="num">${fmt(r.av)}</td><td class="num">${fmt(r.sd)}</td>` +
    `<td class="num">${fmt(r.mn)}</td><td class="num">${fmt(r.mx)}</td>` +
    `<td>${r.st}</td><td>${r.ts.slice(0, 16).replace("T", " ")}</td></tr>`).join("");
}

function renderMeta() {
  // Count statuses explicitly: 'skipped' (infeasible graphs) is not an
  // error. Show a count only when nonzero, to keep the subtitle tidy.
  const nOk = okRuns.length;
  const nErr = DATA.runs.filter(r => r.st === "error").length;
  const nSkip = DATA.runs.filter(r => r.st === "skipped").length;
  const parts = [];
  if (nOk) parts.push(`${nOk} ok`);
  if (nErr) parts.push(`${nErr} error`);
  if (nSkip) parts.push(`${nSkip} skipped`);
  el("subtitle").textContent =
    `${DATA.runs.length} records` + (parts.length ? ` (${parts.join(", ")})` : "") +
    ` · ${hostIds.length} hosts · ${deviceIds.length} devices · generated ${DATA.generated}`;
  el("footer").textContent =
    "Data: results/runs.jsonl + results/hosts.json · smoke graphs are synthetic (mock data) · " +
    "rendered by graphbench render dashboard";
}

function renderMain() {
  const gid = activeGroup;
  const isData = gid === "data";
  el("group-card").style.display = isData ? "none" : "";
  el("hosts-card").style.display = isData ? "" : "none";
  el("table-card").style.display = isData ? "" : "none";
  if (isData) { renderHosts(); renderTable(); return; }
  const [, title, note] = GROUPS.find(g => g[0] === gid);
  el("group-title").textContent = title;
  el("group-note").textContent = note;
  renderGroupCharts();
}

if (hostIds.length) {
  buildGroupTabs();
  buildSidebar();
  renderMeta();
  renderMain();
  window.addEventListener("resize", () => instances.forEach(c => c.resize()));
} else {
  // An empty registry would otherwise throw (hostIds[0] is undefined)
  // and blank the whole page; show a visible no-data message instead.
  el("subtitle").textContent = "No data: results/hosts.json lists no hosts.";
  el("group-title").textContent = "No data";
  el("group-note").textContent =
    "The host registry is empty — nothing to display. Register a host " +
    "(graphbench register) and re-render the dashboard.";
}
</script>
</body>
</html>
"""


def main(argv=None):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    payload = load_payload()
    # Escape '</' so a registry string containing '</script>' cannot
    # terminate the data script early and blank the published page
    # ('\/' is a valid JSON escape for '/', so the payload still parses).
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(html)
    n = len(payload["runs"])
    try:
        shown = OUT_FILE.relative_to(config.ROOT)
    except ValueError:
        shown = OUT_FILE  # rendered to a non-default location (e.g. a test)
    print(f"wrote {shown} ({OUT_FILE.stat().st_size / 1024:.0f} KiB, {n} records)")


if __name__ == "__main__":
    main()
