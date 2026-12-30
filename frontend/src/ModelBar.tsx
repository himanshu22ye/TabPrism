export const models: Record<string, string> = {
  logistic: "Logistic Regression", forest: "Random Forest", tabpfn: "TabPFN",
  catboost: "CatBoost", lightgbm: "LightGBM", xgboost: "XGBoost",
  catboost_gpu: "CatBoost (GPU)", lightgbm_gpu: "LightGBM (GPU)", xgboost_gpu: "XGBoost (GPU)",
};

export const percent = (value: number) => (value * 100).toFixed(2) + "%";
export const seconds = (value: number) => value.toFixed(3) + " s";

type BarProps = { model: string; value: number; scale: number; runtime: boolean };

export function ModelBar({ model, value, scale, runtime }: BarProps) {
  return (
    <div className="bar">
      <span>{models[model] ?? model}</span>
      <div><i style={{ width: value / scale * 100 + "%" }} /></div>
      <span>{runtime ? seconds(value) : percent(value)}</span>
    </div>
  );
}
