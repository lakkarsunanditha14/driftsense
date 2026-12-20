import { useState } from 'react'
import { api, DEMO, type ScoreResult } from './api'
import { normal, withError } from './examples'
import { LineList } from './LineList'

export function ScoreLogs() {
  const [text, setText] = useState('')
  const [result, setResult] = useState<ScoreResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [example, setExample] = useState<string | undefined>(undefined)

  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean)

  const score = async () => {
    setBusy(true)
    setError(null)
    try {
      setResult(await api.score(lines, 3, example))
    } catch (e) {
      setResult(null)
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const load = (name: 'normal' | 'withError') => {
    setText((name === 'normal' ? normal : withError).join('\n'))
    setExample(name)
    setResult(null)
    setError(null)
  }

  return (
    <div className="score-page">
      <h1 className="title">Score log lines</h1>
      <p className="sub">
        Paste the lines of one HDFS block session, oldest first. Timestamps in the lines are
        used for the gaps between them.
      </p>
      {DEMO && (
        <p className="demo-note">
          In this online demo the two examples show the real model’s recorded answers.
          Scoring other lines needs DriftSense running on your own computer.
        </p>
      )}
      <div className="examples">
        <button type="button" className="secondary" onClick={() => load('normal')}>
          Load a normal session
        </button>
        <button type="button" className="secondary" onClick={() => load('withError')}>
          Load it with a write error added
        </button>
      </div>
      <label className="paste">
        <span className="visually-hidden">Log lines</span>
        <textarea
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            setExample(undefined)
          }}
          rows={10}
          spellCheck={false}
          placeholder="081111 075650 23691 INFO dfs.DataNode$DataXceiver: Receiving block blk_…"
        />
      </label>
      <button type="button" disabled={busy || lines.length === 0} onClick={() => void score()}>
        {busy ? 'Scoring…' : `Score ${lines.length || ''} ${lines.length === 1 ? 'line' : 'lines'}`}
      </button>
      {error && <p className="error">{error}</p>}
      {result && (
        <section className={`result state-${result.alert ? 'alert' : 'normal'}`} aria-live="polite">
          <h2>{result.alert ? 'Alert: this session looks anomalous.' : 'No alert: this session looks normal.'}</h2>
          <dl className="mini-facts">
            <div>
              <dt>Score</dt>
              <dd>{result.score.toFixed(2)}</dd>
            </div>
            <div>
              <dt>Alert line</dt>
              <dd>{result.threshold.toFixed(2)}</dd>
            </div>
            <div>
              <dt>p-value</dt>
              <dd>{result.p_value < 0.0001 ? '< 0.0001' : result.p_value.toFixed(4)}</dd>
            </div>
            <div>
              <dt>New message types</dt>
              <dd>{result.n_new_templates}</dd>
            </div>
          </dl>
          {result.truncated && <p className="muted">Only the first 128 lines were read.</p>}
          <h3>Log lines, with the model’s attention</h3>
          <LineList lines={result.lines} top={result.top_lines.map((l) => l.position)} />
        </section>
      )}
    </div>
  )
}
