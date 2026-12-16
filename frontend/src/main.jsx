import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import { Background, Controls, ReactFlow, Position } from "@xyflow/react";
import PdfViewer from "./PdfViewer";
import records from "./demo.json";
import riskFigure from "../../paper_artifacts/figures/fig2_risk_coverage.pdf?url";
import replayTable from "../../paper_artifacts/tables/t3_cache_and_provenance.md?url";
import "./style.css";

function Provenance({ record, selected, select }) {
  const nodes = [], edges = [];
  record.claims.forEach((claim, i) => {
    nodes.push({ id: "claim-" + i, position: {x: 0, y: i * 100},
      sourcePosition: Position.Right, data: {label: "Claim " + (i + 1)} });
    claim.sources.forEach(id => edges.push({id: i + "-" + id, source: "claim-" + i, target: id}));
  });
  record.sources.forEach((source, i) => {
    nodes.push({id: source.id, position: {x: 250, y: i * 80}, targetPosition: Position.Left,
      className: source.id === selected ? "active-node" : "", data: {label: "Evidence · p. " + source.pages.join(", ")}});
  });
  return <div className="graph"><ReactFlow nodes={nodes} edges={edges} fitView nodesDraggable={false}
    nodesConnectable={false} onNodeClick={(_, n) => {
      if (record.sources.some(s => s.id === n.id)) select(n.id);
    }}><Background color="#d6deda"/><Controls showInteractive={false}/></ReactFlow></div>;
}

function Source({ source }) {
  const [bytes, setBytes] = useState(null), [msg, setMsg] = useState("");
  const [page,setPage] = useState(source.pages[0]);
  async function openFile(file) {
    if (!file) return;
    setBytes(null);
    try {
      const data = new Uint8Array(await file.arrayBuffer());
      const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
        x => x.toString(16).padStart(2,"0")).join("");
      if (hash !== source.sha256) { setMsg("The file hash differs from the source manifest."); return; }
      setBytes(data); setMsg("");
    } catch { setMsg("Unable to open the selected file."); }
  }
  return <section><h2>Cited passage</h2><p className="meta">{source.doc} · p. {source.pages.join(", ")}</p>
    <blockquote>{source.text}</blockquote><label>Open matching source PDF
      <input type="file" accept="application/pdf" onChange={e => openFile(e.target.files[0])}/></label>
    <p role="status">{msg}</p>{bytes && <><label>Page <select value={page} onChange={e=>setPage(Number(e.target.value))}>
      {source.pages.map(p=><option key={p}>{p}</option>)}</select></label><PdfViewer input={bytes} page={page}/></>}
  </section>;
}

function App() {
  const [tab, setTab] = useState("Evidence"), [idx, setIdx] = useState(0);
  const [selected, select] = useState(null), [health, setHealth] = useState("Offline demo");
  const r = records[idx], source = r.sources.find(s=>s.id===selected) ?? r.sources[0];
  async function check() {
    setHealth("Checking…");
    try { const response = await fetch("/health", {signal: AbortSignal.timeout(5000)});
      if (!response.ok) throw Error();
      const data = await response.json();
      if (!data.schema_revision) throw Error();
      setHealth("Schema " + data.schema_revision);
    } catch { setHealth("Local API unavailable"); }
  }
  return <><header><strong>VeriHeal</strong><span>Research workbench</span>
    <button onClick={check} title="Check local PostgreSQL-backed API">Check connection</button>
    <small role="status">{health}</small></header>
    <main><nav aria-label="Views">{["Evidence","Risk–coverage","Replay record"].map(t=>
      <button aria-pressed={t===tab} onClick={()=>setTab(t)} key={t}>{t}</button>)}</nav>
    {tab==="Evidence" && <><div className="heading"><div><p className="meta">FinanceBench · Phase 1</p>
      <h1>Claim provenance</h1></div><label>Query<select value={idx} onChange={e=>{setIdx(Number(e.target.value));select(null);}}>
        {records.map((rec,i)=><option value={i} key={rec.id}>{rec.id}</option>)}</select></label></div>
      <div className="columns"><article><h2>Recorded claims</h2>{r.claims.map((c,i)=>
        <p key={i}><b>Claim {i+1}</b> {c.text}</p>)}<Provenance key={r.id} record={r} selected={source?.id} select={select}/>
      <p className="meta">Run {r.run}</p></article>{source && <Source source={source} key={source.id}/>}</div></>}
    {tab==="Risk–coverage" && <section><p className="meta">Static ablation · Phase 2</p><h1>Risk–coverage</h1>
      <PdfViewer input={riskFigure} page={1}/></section>}
    {tab==="Replay record" && <section><p className="meta">RBI · Phase 3</p><h1>Cache replay</h1>
      <p>The frozen replay missed its acceptance gate. Table 3 records cache lookup, open-gap false hits and provenance timings.</p>
      <a href={replayTable} download="t3_cache_and_provenance.md">Download frozen Table 3</a></section>}
    </main></>;
}
createRoot(document.getElementById("root")).render(<App/>);
