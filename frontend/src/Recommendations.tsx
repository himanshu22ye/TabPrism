import { useState } from "react";
import { ModelBar, models, percent, seconds } from "./ModelBar";

export type Choice = {
  rank: number;
  model: string;
  estimated_balanced_accuracy: number;
  estimated_fold_s: number;
  device: string;
  hardware: string;
  neighbors: number[];
  neighbors_over_budget: number;
};

type Props = { choices: Choice[]; overhead: number; budget: string };
const device = (choice: Choice) => choice.device === "cuda" ? "GPU" : "CPU";

export default function Recommendations({ choices, overhead, budget }: Props) {
  const [runtime, setRuntime] = useState(false);
  const best = choices[0];
  const scale = runtime ? Math.max(...choices.map(c => c.estimated_fold_s)) : 1;

  return (
    <section className="recommendations" aria-label="Model recommendations">
      <div className="pick" role="status">
        <div>
          <small>Top recommendation · {device(best)}</small>
          <strong>{models[best.model]}</strong>
          <span>{percent(best.estimated_balanced_accuracy)} estimated balanced accuracy</span>
        </div>
        <div>
          <small>Estimated per fold</small>
          <strong>{seconds(best.estimated_fold_s)}</strong>
          <span>Estimated to fit {budget} s</span>
        </div>
      </div>
      {best.neighbors_over_budget > 0 && (
        <small>With current overhead, {best.neighbors_over_budget} of {best.neighbors.length} similar
          datasets would exceed your budget using this model.</small>
      )}
      <details>
        <summary>Why this recommendation?</summary>
        <p>TabPrism compares nine standardized dataset characteristics and finds up to five
          similar datasets per eligible classifier. It averages their balanced accuracy
          and takes the median time to fit and predict for one validation fold.</p>
        <p>Each estimate must fit your budget including {seconds(overhead)} of profiling and
          selection time. The highest estimated balanced accuracy wins, with faster models
          preferred on ties. Up to three models are shown.</p>
        {choices.map(c => (
          <p key={c.model}>
            <b>{models[c.model]}</b> · {c.hardware}<br />
            Similar OpenML datasets · {c.neighbors.map(id =>
              <a key={id} href={`https://www.openml.org/d/${id}`} target="_blank" rel="noreferrer">{id}</a>
            )}
          </p>
        ))}
      </details>
      {choices.length > 1 && <>
        <h2>Model comparison</h2>
        <div className="comparison" tabIndex={0} role="region" aria-label="Model comparison">
        <table aria-label="Ranked model estimates">
          <thead><tr><th>Rank</th><th>Model</th><th>Balanced accuracy</th><th>Time per fold</th><th>Device</th></tr></thead>
          <tbody>{choices.map(c => (
            <tr key={c.model}>
              <td>{c.rank}</td><td>{models[c.model]}</td>
              <td>{percent(c.estimated_balanced_accuracy)}</td>
              <td>{seconds(c.estimated_fold_s)}</td><td>{device(c)}</td>
            </tr>
          ))}</tbody>
        </table>
        </div>
        <div className="toggle">
          <button aria-pressed={!runtime} onClick={() => setRuntime(false)}>Balanced accuracy</button>
          <button aria-pressed={runtime} onClick={() => setRuntime(true)}>Runtime</button>
        </div>
        <small>{runtime ? "Estimated seconds per fold · shorter is faster" : "Estimated balanced accuracy · higher is better"}</small>
        {choices.map(c => <ModelBar key={c.model} model={c.model} runtime={runtime} scale={scale}
          value={runtime ? c.estimated_fold_s : c.estimated_balanced_accuracy} />)}
      </>}
      <small>Estimates use historical benchmarks. Validate the model on your own data and hardware before relying on it.</small>
    </section>
  );
}
