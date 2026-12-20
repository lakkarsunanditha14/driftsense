import { useEffect, useState } from 'react'
import { api, type Health, type ReplayInfo } from './api'
import './app.css'
import { LiveMonitor } from './LiveMonitor'
import { ScoreLogs } from './ScoreLogs'

type Status =
  | { kind: 'checking' }
  | { kind: 'online'; health: Health; replay: ReplayInfo | null }
  | { kind: 'offline'; error: string }

const number = new Intl.NumberFormat('en')

type View = 'live' | 'score' | 'model'

const VIEWS: { id: View; name: string }[] = [
  { id: 'live', name: 'Live monitor' },
  { id: 'score', name: 'Score logs' },
  { id: 'model', name: 'Model' },
]

function App() {
  const [status, setStatus] = useState<Status>({ kind: 'checking' })
  const [attempt, setAttempt] = useState(0)
  const [view, setView] = useState<View>('live')

  // Ask the API for its status whenever `attempt` changes (first load, "Check again").
  useEffect(() => {
    let cancelled = false
    api
      .health()
      .then(async (health) => {
        const replay = await api.replay().catch(() => null)
        if (!cancelled) setStatus({ kind: 'online', health, replay })
      })
      .catch((error: Error) => {
        if (!cancelled) setStatus({ kind: 'offline', error: error.message })
      })
    return () => {
      cancelled = true
    }
  }, [attempt])

  const checkAgain = () => {
    setStatus({ kind: 'checking' })
    setAttempt((n) => n + 1)
  }

  return (
    <div className="shell">
      <header className="bar">
        <span className="wordmark">DriftSense</span>
        <nav className="views" aria-label="Views">
          {VIEWS.map((v) => (
            <button
              key={v.id}
              type="button"
              aria-current={view === v.id ? 'page' : undefined}
              onClick={() => setView(v.id)}
            >
              {v.name}
            </button>
          ))}
        </nav>
        <span className={`link-state link-${status.kind}`} role="status">
          {status.kind === 'online' && 'Scoring service connected'}
          {status.kind === 'offline' && 'Scoring service unreachable'}
          {status.kind === 'checking' && 'Connecting…'}
        </span>
      </header>

      <main className="page">
        {status.kind === 'online' && view === 'live' && (
          <LiveMonitor threshold={status.health.model.alert_threshold} replay={status.replay} />
        )}
        {status.kind === 'online' && view === 'score' && <ScoreLogs />}
        {status.kind === 'online' && view === 'model' && (
          <Ready health={status.health} replay={status.replay} />
        )}
        {status.kind === 'offline' && (
          <section className="lead">
            <h1>The dashboard can’t reach the scoring service.</h1>
            <p>
              Start it in a terminal with{' '}
              <code>uv run uvicorn driftsense.serve.app:app --port 8000</code>, then check again.
            </p>
            <p className="detail">Error: {status.error}</p>
            <button type="button" onClick={checkAgain}>
              Check again
            </button>
          </section>
        )}
        {status.kind === 'checking' && <p className="lead">Checking the scoring service…</p>}
      </main>
    </div>
  )
}

function Ready({ health, replay }: { health: Health; replay: ReplayInfo | null }) {
  const m = health.model
  return (
    <section className="lead">
      <h1>The model is loaded and ready to score log sessions.</h1>
      <p>
        Each session is read as a sequence of message meanings, so reworded or brand-new
        messages are understood instead of ignored.
      </p>
      <dl className="facts">
        <div>
          <dt>Known message types</dt>
          <dd>{m.templates_trained}</dd>
        </div>
        <div>
          <dt>Learned while running</dt>
          <dd className={m.templates_learned_online ? 'learned' : undefined}>
            {m.templates_learned_online}
          </dd>
        </div>
        <div>
          <dt>Alert above score</dt>
          <dd>{m.alert_threshold.toFixed(2)}</dd>
        </div>
        <div>
          <dt>Normal sessions used for p-values</dt>
          <dd>{number.format(m.calibration_sessions)}</dd>
        </div>
        <div>
          <dt>Lines read per session</dt>
          <dd>up to {m.max_lines_per_session}</dd>
        </div>
        {replay && (
          <div>
            <dt>Real log sessions ready to replay</dt>
            <dd>
              {number.format(replay.blocks)}{' '}
              <span className="aside">({replay.anomalies} known anomalies)</span>
            </dd>
          </div>
        )}
      </dl>
      <p className="detail">
        API version {health.version}. New messages are embedded on arrival:{' '}
        {m.semantic_embedder ? 'on' : 'off'}.
      </p>
    </section>
  )
}

export default App
