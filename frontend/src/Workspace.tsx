import { useEffect, useRef, useState } from "react";
import Papa from "papaparse";
import { percent } from "./ModelBar";
import Recommendations, { type Choice } from "./Recommendations";
import "./workspace.css";

const api = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function previewCsv(file: File) {
  if (!/\.csv$/i.test(file.name)) throw Error("Choose a .csv file.");
  if (file.size > 10 * 1024 * 1024) throw Error("The file exceeds 10 MiB.");
  const bytes = await file.arrayBuffer();
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw Error("Save the CSV as UTF-8 and try again.");
  }
  if (!text.trim() || text.includes("\0")) throw Error("Choose a nonempty UTF-8 CSV.");
  const { data, errors } = Papa.parse<string[]>(text, {
    delimiter: ",", preview: 6, skipEmptyLines: true,
  });
  const [columns, ...rows] = data;
  if (errors.length || !columns || rows.some(row => row.length !== columns.length))
    throw Error("Check the quotes and column counts in the first six rows.");
  if (columns.length < 2 || !rows.length) throw Error("Include a feature, a target and at least one data row.");
  if (columns.some(name => !name.trim()) || new Set(columns).size !== columns.length)
    throw Error("Give each column a unique, nonempty name.");
  return { file, columns, rows };
}

export default function Workspace() {
  const [dataset, setDataset] = useState<Awaited<ReturnType<typeof previewCsv>>>();
  const [target, setTarget] = useState("");
  const [budget, setBudget] = useState("6");
  const [gpu, setGpu] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const selection = useRef(0);
  const preview = useRef<HTMLDivElement>(null);
  const validBudget = Number.isFinite(Number(budget)) && Number(budget) > 0;

  useEffect(() => {
    const table = preview.current;
    const column = table?.querySelector("th.selected");
    if (!table || !column) return;
    const bounds = table.getBoundingClientRect();
    const cell = column.getBoundingClientRect();
    if (cell.left < bounds.left || cell.right > bounds.right)
      table.scrollLeft += cell.left - bounds.left - (bounds.width - cell.width) / 2;
  }, [target]);

  async function selectFile(files?: FileList) {
    const id = ++selection.current;
    setDataset(undefined);
    setTarget("");
    setError("");
    setLoading(false);
    if (!files) return;
    if (files.length !== 1) return setError("Choose one CSV at a time.");
    setLoading(true);
    try {
      const preview = await previewCsv(files[0]);
      if (id === selection.current) setDataset(preview);
    } catch (err) {
      if (id === selection.current)
        setError(err instanceof Error ? err.message : "Could not read this CSV.");
    } finally {
      if (id === selection.current) setLoading(false);
    }
  }

  return (
    <main className="container workspace">
      <h1>Analysis workspace</h1>
      <p>Preview a CSV locally. Selecting Analyze dataset sends the full file and settings to the TabPrism API. Use non-sensitive data only.</p>
      <div className="layout">
        <aside aria-label="Configuration">
          <div className="panel-title">
            <h2>Configuration</h2>
            <button onClick={() => { selectFile(); setBudget("6"); setGpu(false); }}>Reset</button>
          </div>
          <label className="drop" onDragOver={e => e.preventDefault()} onDrop={e => {
            e.preventDefault();
            selectFile(e.dataTransfer.files);
          }}>
            <input type="file" accept=".csv" aria-label="Choose CSV" onChange={e => {
              if (e.target.files?.length) selectFile(e.target.files);
              e.target.value = "";
            }} />
            <strong>{loading ? "Reading CSV…" : dataset?.file.name ?? "Drop a CSV or browse"}</strong>
            <small>{dataset ? `${dataset.file.size.toLocaleString()} bytes · Replace file` : "UTF-8 · Up to 10 MiB"}</small>
          </label>
          {dataset && <button onClick={() => selectFile()}>Remove file</button>}
          {error && <p role="alert">{error}</p>}
          <label htmlFor="target">Target column</label>
          <select id="target" disabled={!dataset} value={target} onChange={e => setTarget(e.target.value)}>
            <option value="">Select a column</option>
            {dataset?.columns.map(name => <option key={name} value={name}>{name}</option>)}
          </select>
          <label htmlFor="budget">Seconds per validation fold</label>
          <input id="budget" type="number" step="any" required value={budget}
            aria-invalid={!validBudget} onChange={e => setBudget(e.target.value)} />
          {!validBudget && <p role="alert">Enter a number greater than zero.</p>}
          <div className="options">
            {["1", "3", "6", "10"].map(s => <button key={s} aria-pressed={budget === s}
              onClick={() => setBudget(s)}>{s} s</button>)}
          </div>
          <fieldset>
            <legend>Available hardware</legend>
            <div className="options">
              <button aria-pressed={!gpu} onClick={() => setGpu(false)}>CPU only</button>
              <button aria-pressed={gpu} onClick={() => setGpu(true)}>CPU + GPU</button>
            </div>
            <small>CPU + GPU includes eligible GPU benchmarks alongside CPU options. Each result shows the training device. No GPU session starts.</small>
          </fieldset>
        </aside>
        <section>
          <div className="panel-title">
            <h2>Dataset preview</h2>
            {dataset && <small>{dataset.columns.length} columns</small>}
          </div>
          {dataset ? (
            <div className="preview" ref={preview} tabIndex={0} aria-label="CSV preview" role="region">
              <table>
                <caption>First {dataset.rows.length} data rows</caption>
                <thead><tr>{dataset.columns.map(name =>
                  <th key={name} scope="col" className={target === name ? "selected" : ""}>
                    {name}{target === name && " · Target"}
                  </th>
                )}</tr></thead>
                <tbody>{dataset.rows.map((row, i) => <tr key={i}>{row.map((value, j) =>
                  <td key={j} className={target === dataset.columns[j] ? "selected" : ""}>{value || "—"}</td>
                )}</tr>)}</tbody>
              </table>
            </div>
          ) : <div className="empty">
            <img src="/prism.svg" alt="" width="48" />
            <h3>Choose a CSV to preview its rows</h3>
            <p>For the Titanic demo, choose titanic.csv and select survived as the target.</p>
          </div>}
          <p className="configuration" role="status">{target && validBudget
            ? `Predict ${target} · ${budget} s per fold · ${gpu ? "CPU + GPU" : "CPU only"}`
            : "Select a file, target and positive time budget to finish setup."}</p>
          {dataset && target && validBudget &&
            <Analysis key={JSON.stringify([target, budget, gpu])}
              file={dataset.file} target={target} budget={budget} gpu={gpu} />}
        </section>
      </div>
    </main>
  );
}

type Profile = {
  rows: number; features: number; classes: number; missing_share: number;
  categorical_share: number; minority_share: number;
  cardinality_mean: number; cardinality_median: number; cardinality_max: number;
};

type Result = { profile: Profile; choices: Choice[]; reason: string; overhead_s: number };
type Settings = { file: File; target: string; budget: string; gpu: boolean };

function Analysis({ file, target, budget, gpu }: Settings) {
  const [result, setResult] = useState<Result>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function analyze() {
    const form = new FormData();
    form.set("file", file);
    form.set("target", target);
    form.set("budget", budget);
    form.set("gpu", String(gpu));
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      const response = await fetch(api + "/recommend", { method: "POST", body: form });
      if (response.status === 422) {
        const { detail } = await response.json();
        setError(typeof detail === "string" ? detail : "Check the file, target and budget.");
        return;
      }
      if (!response.ok) throw Error();
      const data = await response.json();
      if (!data.profile || !Array.isArray(data.choices) || !Number.isFinite(data.overhead_s)) {
        setError("The response is missing dataset details. Restart the updated API and retry.");
        return;
      }
      setResult(data);
    } catch {
      setError("Analysis failed. The server may be starting up. Please try again shortly.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="analysis">
      <button className="button" disabled={busy} aria-busy={busy} onClick={analyze}>
        {busy ? "Analyzing…" : "Analyze dataset"}
      </button>
      {busy && api && <p role="status">The first request may take a minute while the server starts.</p>}
      {error && <p role="alert">{error}</p>}
      {result && <>
        {result.choices.length > 0
          ? <Recommendations choices={result.choices} overhead={result.overhead_s} budget={budget} />
          : <p role="status">No recommendation. {result.reason}. Try a larger budget or check hardware availability.</p>}
        <Statistics profile={result.profile} />
      </>}
    </div>
  );
}

function Statistics({ profile: p }: { profile: Profile }) {
  return (
    <>
      <h2>Dataset overview</h2>
      <dl className="stats">
        <div><dt>Rows</dt><dd>{p.rows.toLocaleString()}</dd></div>
        <div><dt>Features</dt><dd>{p.features}</dd></div>
        <div><dt>Classes</dt><dd>{p.classes}</dd></div>
        <div><dt>Missing values</dt><dd>{percent(p.missing_share)}</dd></div>
      </dl>
      <details>
        <summary>More dataset characteristics</summary>
        <dl className="characteristics">
          <dt>Categorical features</dt><dd>{percent(p.categorical_share)}</dd>
          <dt>Smallest class share</dt><dd>{percent(p.minority_share)}</dd>
          <dt>Mean unique values per feature</dt><dd>{p.cardinality_mean.toFixed(2)}</dd>
          <dt>Median unique values per feature</dt><dd>{p.cardinality_median}</dd>
          <dt>Most unique values in a feature</dt><dd>{p.cardinality_max}</dd>
        </dl>
      </details>
    </>
  );
}
