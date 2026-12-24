// Typed client for the DriftSense API (see src/driftsense/serve/schemas.py).

export interface ModelInfo {
  templates_trained: number
  templates_learned_online: number
  alert_threshold: number
  alert_rule: string
  conformal_alpha: number
  conformal_threshold: number
  calibration_sessions: number
  max_lines_per_session: number
  semantic_embedder: boolean
  drift_monitor?: boolean
  drift_window?: number
}

export interface Health {
  status: string
  version: string
  model: ModelInfo
}

export interface LineResult {
  position: number
  text: string
  template_id: number
  template: string
  is_new_template: boolean
  attention: number
}

export interface ScoreResult {
  score: number
  probability: number
  alert: boolean
  threshold: number
  p_value: number
  n_lines: number
  n_new_templates: number
  truncated: boolean
  top_lines: LineResult[]
  lines: LineResult[]
}

export interface ReplayInfo {
  blocks: number
  anomalies: number
  lines: number
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail ? String(body.detail) : `${path} answered ${response.status}`)
  }
  return response.json() as Promise<T>
}

/** The static online demo (`npm run build:demo`) has no Python server: it plays back a
 * recording of the real model, made by `python -m driftsense.serve.record_demo`. */
export const DEMO = import.meta.env.VITE_DEMO === '1'

const demoUrl = (file: string) => `${import.meta.env.BASE_URL}demo/${file}`

interface Snapshot {
  health: Health
  replay: ReplayInfo
  scores: Record<string, ScoreResult>
}

let snapshot: Promise<Snapshot> | null = null
const loadSnapshot = () => (snapshot ??= getJson<Snapshot>(demoUrl('snapshot.json')))

export const DEMO_NO_SERVER =
  'Scoring your own log lines needs the DriftSense server, which this free online demo ' +
  'does not run. Load one of the two example sessions, or run DriftSense on your own ' +
  'computer (see the README).'

export const api = {
  health: () => (DEMO ? loadSnapshot().then((s) => s.health) : getJson<Health>('/health')),
  replay: () => (DEMO ? loadSnapshot().then((s) => s.replay) : getJson<ReplayInfo>('/replay')),
  score: async (lines: string[], topK = 3, example?: string) => {
    if (DEMO) {
      const recorded = example ? (await loadSnapshot()).scores[example] : undefined
      if (!recorded) throw new Error(DEMO_NO_SERVER)
      return recorded
    }
    return getJson<ScoreResult>('/score', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lines, top_k: topK }),
    })
  },
  replayEvents: (update: Update = 'none') =>
    getJson<StreamEvent[]>(
      demoUrl(update === 'none' ? 'replay_events.json' : `replay_events_${update}.json`),
    ),
}

// ---- live stream (/ws/stream), see src/driftsense/serve/replay.py ----

export interface StreamLine {
  position: number
  text: string
  attention: number
  is_new_template?: boolean
}

export interface StreamSession {
  type: 'session'
  block_id: string
  final: boolean
  n_lines: number
  score: number
  alert: boolean
  p_value: number
  changed: boolean
  n_new_templates: number
  label: 0 | 1 | null
  first_seen: string
  log_time: string
  top_lines: StreamLine[]
  lines: StreamLine[] | null
}

export interface StreamTick {
  type: 'tick'
  log_time: string | null
  lines: number
  blocks: number
  scored: number
  alerts: number
}

export interface StreamDone {
  type: 'done'
  blocks: number
  anomalies: number
  alerts: number
  true_alerts: number
  false_alerts: number
  missed: number
  precision: number
  recall: number
  provisional_verdicts: number
  normal_blocks_with_a_provisional_alert: number
  drift?: Update
  drift_checks?: number
  drift_alarms?: number
  first_drift_alarm?: number | null
}

/** A simulated software update in the replay (none = the real logs, unchanged). */
export type Update = 'none' | 'reword' | 'new_message'

export type DriftSignal = 'unknown_rate' | 'mmd' | 'score_ks'

export type ChangeType = 'reworded' | 'new_message' | 'frequency' | 'sequence'

/** What changed since the last check (drift fingerprint, E11); at most 3 entries per kind. */
export interface DriftChanges {
  types: ChangeType[]
  counts: Record<ChangeType, number>
  reworded: { id: number; text: string; lines: number; similarity: number; was: string; diff: string }[]
  new_message: { id: number; text: string; lines: number }[]
  frequency: { id: number; text: string; share_before: number; share_now: number }[]
  sequence: { ids: [number, number]; first: string; then: string; share_before: number; share_now: number }[]
}

/** Drift Impact Score (E12): a label-free proxy, how much the alerts depend on the new texts, over `sessions` verdicts. */
export interface DriftImpact {
  score: number
  band: 'none' | 'low' | 'medium' | 'high'
  alerts: number
  caused_by_new_texts: number
  hidden_by_new_texts: number
  not_covered: ChangeType[]
  sessions: number
  few_alerts: boolean
}

/** One drift-monitor check over the last `sessions` verdicts (C3). */
export interface StreamDrift {
  type: 'drift'
  check: number
  sessions: number
  unknown_rate: number
  mmd: number
  score_ks: number
  thresholds: Record<DriftSignal, number>
  alarm: boolean
  fired: DriftSignal[]
  log_time: string | null
  changes?: DriftChanges
  impact?: DriftImpact
}

export interface StreamUpdate {
  type: 'update'
  drift: Update
  from_line: number
  of_lines: number
}

export type StreamEvent =
  | StreamSession
  | StreamTick
  | StreamDone
  | StreamDrift
  | StreamUpdate
  | { type: 'error'; detail: string }

export function streamUrl(speed: number, update: Update = 'none'): string {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}/ws/stream?speed=${speed}&idle_s=60&drift=${update}`
}
