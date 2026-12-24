// Saved experiment results (written by `uv run python -m driftsense.serve.dashboard_data`).
import data from './data/results.json'

export interface MeanStd {
  mean: number
  std: number
}

export interface E2Row {
  model: string
  operator: string
  rate: number
  seeds: number
  f1: number
  f1_std: number
  drop: number
  drop_ci: [number, number]
  /** v1.1 only: its lowest, highest and served training run */
  f1_min?: number
  f1_max?: number
  f1_served?: number
}

export const results = data as unknown as {
  e1: {
    model: string
    name: string
    seeds: number
    f1: MeanStd
    pr_auc: MeanStd
    false_alarm_rate: number
    f1_ci: [number, number]
  }[]
  e2: { rows: E2Row[]; share_lines_changed: Record<string, number> }
  e5: {
    model: string
    setting: string
    seeds: number
    labelled_windows: number
    pr_auc: MeanStd
    f1: MeanStd
  }[]
  e7: {
    engines: {
      engine: string
      f1: number
      alerts: number
      alert_diff: number
      max_abs_diff: number
      latency_ms_p50: number
      latency_ms_p95: number
      sessions_per_s: number
      peak_extra_ram_mb: number
    }[]
    size_bytes: Record<string, number>
  }
  e8: {
    variant: string
    seeds: number
    clean: MeanStd
    synonym: MeanStd | null
    merge: MeanStd | null
    unseen: MeanStd | null
  }[]
}

/** The models compared under drift, in a fixed colour order (never by rank). v1.1 takes
 * slot 6 so the five original colours do not move. */
export const MODELS = [
  { id: 'driftsense', name: 'DriftSense v1.0' },
  { id: 'lightgbm', name: 'LightGBM' },
  { id: 'deeplog', name: 'DeepLog' },
  { id: 'iforest_unsup', name: 'Isolation Forest' },
  { id: 'pca_semi', name: 'PCA' },
  { id: 'driftsense_v11', name: 'DriftSense v1.1' },
] as const

export const modelColor = (id: string) =>
  MODELS.some((m) => m.id === id) ? `var(--m-${id})` : 'var(--muted)'

export const modelName = (id: string) => MODELS.find((m) => m.id === id)?.name ?? id

export const f3 = (x: number) => x.toFixed(3)
