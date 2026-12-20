import { useState } from 'react'
import { DEMO, type ReplayInfo } from './api'
import { ScorePlot } from './ScorePlot'
import { SessionInspector } from './SessionInspector'
import { useStream, type Flagged } from './useStream'

const SPEEDS = [
  { value: 60, label: '1 min per second' },
  { value: 600, label: '10 min per second' },
  { value: 3000, label: '50 min per second' },
]
const number = new Intl.NumberFormat('en')
const LIST_LIMIT = 300

function stateOf(f: Flagged): 'alert' | 'provisional' | 'cleared' {
  if (!f.latest.alert) return 'cleared'
  return f.latest.final ? 'alert' : 'provisional'
}

const STATE_NAME = { alert: 'Alert', provisional: 'Provisional', cleared: 'Cleared' }

export function LiveMonitor({ threshold, replay }: { threshold: number; replay: ReplayInfo | null }) {
  const stream = useStream()
  const [speed, setSpeed] = useState(600)
  const [selected, setSelected] = useState<string | null>(null)
  const running = stream.phase === 'running'
  const chosen = stream.flagged.find((f) => f.latest.block_id === selected) ?? null
  const active = stream.flagged.filter((f) => f.latest.alert).length

  if (!replay) {
    return (
      <section className="lead">
        <h1>No replay log is in the model bundle.</h1>
        <p>
          Build it with <code>uv run python -m driftsense.serve.replay --config configs/serve.yaml</code>,
          then restart the scoring service.
        </p>
      </section>
    )
  }

  return (
    <div className="monitor">
      <div className="monitor-head">
        <div>
          <h1 className="title">Live monitor</h1>
          <p className="sub">
            Replays {number.format(replay.lines)} real HDFS log lines from {number.format(replay.blocks)}{' '}
            storage blocks, scoring each block as its lines arrive.
            {DEMO &&
              ' This online demo plays back a recording of the real model doing exactly that on a laptop.'}
          </p>
        </div>
        <div className="controls">
          <label>
            Speed
            <select value={speed} disabled={running} onChange={(e) => setSpeed(Number(e.target.value))}>
              {SPEEDS.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          {running ? (
            <button type="button" className="secondary" onClick={stream.stop}>
              Stop replay
            </button>
          ) : (
            <button
              type="button"
              onClick={() => {
                setSelected(null)
                stream.start(speed)
              }}
            >
              {stream.phase === 'idle' ? 'Start replay' : 'Replay again'}
            </button>
          )}
        </div>
      </div>

      {stream.error && <p className="error">{stream.error}</p>}

      <div className="plot-frame">
        <ScorePlot points={stream.points} version={stream.version} threshold={threshold} />
        {stream.phase === 'idle' && (
          <p className="plot-empty">
            Each dot will be one verdict. Dots above the red line are alerts.
          </p>
        )}
      </div>

      <div className="legend" aria-hidden="true">
        <span className="key key-normal">Normal</span>
        <span className="key key-provisional">Provisional alert, block still open</span>
        <span className="key key-alert">Final alert</span>
      </div>

      {stream.done ? (
        <p className="summary">
          Replay finished. {stream.done.true_alerts} of {stream.done.anomalies} real anomalies caught,{' '}
          {stream.done.missed} missed, {stream.done.false_alerts} false alarms in the final verdicts.{' '}
          {stream.done.normal_blocks_with_a_provisional_alert} normal blocks had a provisional alert
          that cleared once their remaining lines arrived.
        </p>
      ) : (
        <dl className="counters">
          <div>
            <dt>Log time</dt>
            <dd>{stream.tick?.log_time?.slice(11) ?? '–'}</dd>
          </div>
          <div>
            <dt>Lines read</dt>
            <dd>{number.format(stream.tick?.lines ?? 0)}</dd>
          </div>
          <div>
            <dt>Blocks seen</dt>
            <dd>{number.format(stream.tick?.blocks ?? 0)}</dd>
          </div>
          <div>
            <dt>Alerting now</dt>
            <dd className={active ? 'hot' : undefined}>{active}</dd>
          </div>
        </dl>
      )}

      <div className="workbench">
        <section className="feed" aria-label="Blocks that raised an alert">
          <h2>Alerts</h2>
          {stream.flagged.length === 0 ? (
            <p className="muted">No alerts yet.</p>
          ) : (
            <ul>
              {stream.flagged.slice(0, LIST_LIMIT).map((f) => {
                const state = stateOf(f)
                return (
                  <li key={f.latest.block_id}>
                    <button
                      type="button"
                      className={`feed-item state-${state}`}
                      aria-pressed={selected === f.latest.block_id}
                      onClick={() => setSelected(f.latest.block_id)}
                    >
                      <span className="feed-state">{STATE_NAME[state]}</span>
                      <span className="feed-id">{f.latest.block_id}</span>
                      <span className="feed-score">{f.latest.score.toFixed(1)}</span>
                      {f.latest.label === 0 && f.latest.alert && (
                        <span className="feed-truth">labelled normal</span>
                      )}
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
        </section>
        <SessionInspector flagged={chosen} threshold={threshold} />
      </div>
    </div>
  )
}
