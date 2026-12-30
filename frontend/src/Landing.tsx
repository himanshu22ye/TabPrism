import { useState } from "react";
import Papa from "papaparse";
import comparison from "../../results/model_comparison.csv?raw";
import evaluation from "../../results/evaluation_summary.csv?raw";
import "./landing.css";

import { ModelBar } from "./ModelBar";
const csv = { header: true, skipEmptyLines: true };
const results = Papa.parse<{ model: string; mean_score: string; median_seconds: string }>(comparison, csv).data;
const expanded = results.some(row => row.model.endsWith("_gpu"));
const coverage = Papa.parse<{ scenario: string; method: string; feasible: string; budget_s: string }>(evaluation, csv)
  .data.filter(row => row.scenario === "cpu");

const estimates = [
  ["Logistic Regression", "79.28%", "0.046 s"],
  ["LightGBM", "78.78%", "0.068 s"],
  ["Random Forest", "78.54%", "0.384 s"],
];

const steps = [
  ["Choose a target", "Select the column you want to predict in a labeled CSV. Set a time budget per fold and choose CPU or CPU + GPU."],
  ["Profile the data", "Nine measurements describe the table, including its size, missing values and class balance."],
  ["Find similar datasets", "For each eligible classifier, TabPrism finds up to five benchmark datasets with similar profiles."],
  ["Compare the shortlist", "See up to three models ranked by estimated balanced accuracy within budget. Validate your pick on your own data."],
];

const examples = [
  <label>Target column<select disabled defaultValue="survived"><option>survived</option></select></label>,
  <dl><dt>Rows</dt><dd>891</dd><dt>Features</dt><dd>7</dd><dt>Missing values</dt><dd>2.87%</dd></dl>,
  <div>Similar OpenML datasets
    <div className="neighbors">{[15, 37, 1480, 29, 53].map(id => <b key={id}>{id}</b>)}</div>
  </div>,
  <dl>{estimates.map(([model, score]) =>
    <div key={model}><dt>{model}</dt><dd>{score}</dd></div>
  )}</dl>,
];

function Example() {
  return (
    <figure className="example">
      <figcaption><strong><span>Example</span> titanic.csv</strong><span>CPU · 6 s per fold</span></figcaption>
      <div className="pick">
        <div><small>Top recommendation</small><strong>Logistic Regression</strong></div>
        <small>Highest estimated accuracy within 6 s</small>
      </div>
      <table aria-label="Example estimates for Titanic survival">
        <thead><tr><th>Classifier</th><th>Balanced accuracy</th><th>Runtime</th></tr></thead>
        <tbody>
          {estimates.map(([model, score, time]) =>
            <tr key={model}><td>{model}</td><td>{score}</td><td>{time}</td></tr>
          )}
        </tbody>
      </table>
      <small>Scores are close. Validate all three on your data.</small>
      <small>Example estimates based on five similar datasets.</small>
    </figure>
  );
}

function Benchmarks() {
  const [runtime, setRuntime] = useState(false);
  const metric = runtime ? "median_seconds" : "mean_score";
  const ordered = [...results].sort((a, b) => (Number(b[metric]) - Number(a[metric])) * (runtime ? -1 : 1));
  const scale = runtime ? Math.max(...results.map(row => Number(row[metric]))) : 1;

  return (
    <section id="benchmarks">
      <h2>Six classifiers across 40 datasets{expanded && " · nine hardware configurations"}</h2>
      <div className="charts">
        <div>
          <div className="toggle">
            <button aria-pressed={!runtime} onClick={() => setRuntime(false)}>Balanced accuracy</button>
            <button aria-pressed={runtime} onClick={() => setRuntime(true)}>Runtime</button>
          </div>
          <p>{runtime ? "Median time per fold · faster first" : "Mean balanced accuracy · higher first"}</p>
          {ordered.map(({ model, ...row }) => {
            const value = Number(row[metric]);
            return <ModelBar key={model} model={model} value={value} scale={scale} runtime={runtime} />;
          })}
          <p>{expanded
            ? "TabPFN and the GPU variants trained on a Tesla T4. CPU results come from an AMD processor. Times include preprocessing and prediction on the benchmark system."
            : "TabPFN ran on a Tesla T4 GPU. The other five models ran on an AMD CPU."}</p>
        </div>
        <div>
          <h3>How often did the pick fit the budget?</h3>
          <p>CPU results on 35 held-out datasets. Single Best uses the same classifier for every dataset in a holdout.</p>
          <table aria-label="Datasets within CPU budget out of 35">
            <thead><tr><th>Per fold</th><th>TabPrism</th><th>Single Best</th></tr></thead>
            <tbody>{coverage.filter(row => row.method === "selector").map(row =>
              <tr key={row.budget_s}>
                <td>{Number(row.budget_s)} s</td><td>{row.feasible} / 35</td>
                <td>{coverage.find(b => b.method === "single_best" && b.budget_s === row.budget_s)?.feasible} / 35</td>
              </tr>
            )}</tbody>
          </table>
          <details>
            <summary>View methodology</summary>
            <p>Each model ran on three stratified folds per dataset. Balanced accuracy averages recall across classes. We tested recommendations in 34 group holdouts, keeping similar sources together. The five pilot datasets stayed in training.</p>
            <p>Coverage counts picks whose measured fit and prediction time plus selection overhead stayed within budget. A missing pick counts as a miss.</p>
          </details>
        </div>
      </div>
    </section>
  );
}

export default function Landing() {
  return (
    <>
      <main className="container landing">
        <section className="hero" id="overview">
          <div>
            <h1>Find the right model <br />for your dataset.</h1>
            <p>Compare classifiers before you train them. TabPrism uses similar datasets to estimate accuracy and runtime for your hardware and time budget.</p>
            <div className="actions"><a className="button" href="/workspace">Try it with your CSV</a><a href="#how">How it works</a></div>
          </div>
          <Example />
        </section>
        <dl className="stats">
          {[[40, "OpenML datasets"], [6, "Classifiers"], [40 * results.length * 3, "Benchmark runs"], [9, "Meta-features"]].map(([value, label]) =>
            <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
          )}
        </dl>
        <section id="how">
          <h2>Which model should you try first?</h2>
          <p>Training every candidate takes time. TabPrism uses earlier experiments to narrow the field before your first training run.</p>
          <ol>{steps.map(([title, text], i) =>
            <li key={title}>
              <span aria-hidden="true">0{i + 1}</span><h3>{title}</h3><p>{text}</p>
              <div className="step-demo" role="group" aria-label="Titanic example">{examples[i]}</div>
            </li>
          )}</ol>
        </section>
        <Benchmarks />
        <section className="closing"><h2>Ready to explore your dataset?</h2><a className="button" href="/workspace">Try it with your CSV</a></section>
      </main>
      <footer className="container"><strong>TabPrism</strong><a href="#benchmarks">Benchmarks</a><a href="https://github.com/himanshu22ye/TabPrism">GitHub ↗</a></footer>
    </>
  );
}
