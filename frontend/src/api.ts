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
