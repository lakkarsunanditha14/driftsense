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

export const api = {
  health: () => getJson<Health>('/health'),
  replay: () => getJson<ReplayInfo>('/replay'),
  score: (lines: string[], topK = 3) =>
    getJson<ScoreResult>('/score', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lines, top_k: topK }),
    }),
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
}

export type StreamEvent =
  | StreamSession
  | StreamTick
  | StreamDone
  | { type: 'error'; detail: string }

export function streamUrl(speed: number): string {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}/ws/stream?speed=${speed}&idle_s=60`
}
