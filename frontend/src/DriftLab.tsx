import { useMemo, useState } from 'react'
import { MODELS, f3, modelColor, results } from './results'

const OPERATORS = [
  { id: 'synonym', name: 'Reworded', what: 'A word in a message is swapped for a synonym: “Served block” becomes “Sent block”.' },
  { id: 'insert', name: 'Word added', what: 'A message gains a word: “Receiving block” becomes “Receiving data block”.' },
  { id: 'delete', name: 'Word removed', what: 'A message loses a word: “Deleting block … file” becomes “Deleting … file”.' },
  { id: 'split', name: 'Split', what: 'One message starts appearing in two new wordings.' },
  { id: 'merge', name: 'Merged', what: 'A message is replaced by the most similar other message the model already knows.' },
  { id: 'unseen', name: 'New message', what: 'A brand-new harmless message appears in some sessions. Here the rate is the share of sessions.' },
  { id: 'order', name: 'Reordered', what: 'Neighbouring log lines swap places.' },
] as const

const RATES = [0, 0.05, 0.1, 0.2, 0.3]
const W = 640
const H = 300
const PAD = { left: 44, right: 128, top: 16, bottom: 40 }
const pct = (r: number) => `${Math.round(r * 100)}%`

export function DriftLab() {
  const [operator, setOperator] = useState<string>('synonym')
  const [hover, setHover] = useState<number | null>(null)
  const op = OPERATORS.find((o) => o.id === operator)!

  // F1 for every model at every rate of the chosen change (rate 0 = unchanged logs)
  const series = useMemo(
    () =>
      MODELS.map((m) => {
        const rows = results.e2.rows.filter((r) => r.model === m.id)
        const clean = rows.find((r) => r.operator === 'clean')!
        const points = RATES.map((rate) =>
          rate === 0 ? clean : rows.find((r) => r.operator === operator && r.rate === rate)!,
        )
        return { ...m, points }
      }),
    [operator],
  )

  const x = (rate: number) => PAD.left + (rate / 0.3) * (W - PAD.left - PAD.right)
  const y = (f1: number) => PAD.top + (1 - f1) * (H - PAD.top - PAD.bottom)

  // end labels: nudge apart so names never overlap
  const ends = series
    .map((s) => ({ id: s.id, name: s.name, y: y(s.points[4].f1), f1: s.points[4].f1 }))
    .sort((a, b) => a.y - b.y)
  for (let i = 1; i < ends.length; i += 1) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15)
  // then keep the lowest label above the axis, pushing the others up if needed
  ends[ends.length - 1].y = Math.min(ends[ends.length - 1].y, y(0) - 2)
  for (let i = ends.length - 2; i >= 0; i -= 1) ends[i].y = Math.min(ends[i].y, ends[i + 1].y - 15)

  const at20 = series
    .map((s) => ({ name: s.name, clean: s.points[0].f1, f1: s.points[3].f1 }))
    .sort((a, b) => b.f1 - a.f1)
  const ds = at20.find((s) => s.name === 'DriftSense v1.1')!
  const old = at20.find((s) => s.name === 'DriftSense v1.0')!
  const best = at20[0]
  const runs = series.find((s) => s.id === 'driftsense_v11')!.points[3]

  return (
    <div className="lab">
      <h1 className="title">Drift lab</h1>
      <p className="sub">
        Software updates change log messages. These results replay the HDFS test logs with
        one kind of change applied to a growing share of lines, and measure each model’s F1.
        Labels never change, so a robust model should hold its score.
      </p>

      <div className="op-picker" role="radiogroup" aria-label="Kind of change">
        {OPERATORS.map((o) => (
          <button
            key={o.id}
            type="button"
            role="radio"
            aria-checked={operator === o.id}
            onClick={() => setOperator(o.id)}
          >
            {o.name}
          </button>
        ))}
      </div>
      <p className="op-what">{op.what}</p>

      <p className="takeaway">
        With 20% of lines changed, DriftSense v1.1 scores {f3(ds.f1)} on average{' '}
        (unchanged logs: {f3(ds.clean)}; v1.0: {f3(old.f1)}).{' '}
        {best.name === 'DriftSense v1.1'
          ? `The next best, ${at20[1].name}, scores ${f3(at20[1].f1)}.`
          : `${best.name} does better here, at ${f3(best.f1)}.`}{' '}
        Every value is a mean over training runs.
      </p>
      <p className="takeaway-note">
        The {runs.seeds} runs of v1.1 range from {f3(runs.f1_min!)} to {f3(runs.f1_max!)} here. The
        live monitor uses one of them, which scores {f3(runs.f1_served!)}. It was picked with a check
        that shared its word lists with this test, so do not read that score as the expected result.
      </p>

      <div className="legend chart-legend">
        {MODELS.map((m) => (
          <span key={m.id} className="line-key">
            <span style={{ background: modelColor(m.id) }} />
            {m.name}
          </span>
        ))}
      </div>

      <div className="chart-box">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`F1 of five models as more log lines are changed (${op.name}). The table below has every value.`}
          onPointerLeave={() => setHover(null)}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={PAD.left - 8} y={y(t)} textAnchor="end" dominantBaseline="middle">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {RATES.map((r) => (
            <text key={r} className="tick" x={x(r)} y={H - PAD.bottom + 18} textAnchor="middle">
              {r === 0 ? 'none' : pct(r)}
            </text>
          ))}
          <text className="axis-title" x={(PAD.left + W - PAD.right) / 2} y={H - 4} textAnchor="middle">
            {operator === 'unseen' ? 'Sessions with a new message' : 'Log lines changed'}
          </text>
          {hover !== null && (
            <line className="crosshair" x1={x(RATES[hover])} x2={x(RATES[hover])} y1={PAD.top} y2={H - PAD.bottom} />
          )}
          {series.map((s) => (
            <g key={s.id} style={{ color: modelColor(s.id) }}>
              <polyline
                className="series"
                points={s.points.map((p, i) => `${x(RATES[i])},${y(p.f1)}`).join(' ')}
              />
              {s.points.map((p, i) => (
                <circle key={i} className="marker" cx={x(RATES[i])} cy={y(p.f1)} r={4} />
              ))}
            </g>
          ))}
          {ends.map((e) => (
            <text key={e.id} className="end-label" x={W - PAD.right + 10} y={e.y} dominantBaseline="middle">
              {e.name} {e.f1.toFixed(2)}
            </text>
          ))}
          {RATES.map((r, i) => (
            <rect
              key={r}
              className="hit"
              x={x(r) - 24}
              y={PAD.top}
              width={48}
              height={H - PAD.top - PAD.bottom}
              tabIndex={0}
              aria-label={`${r === 0 ? 'Unchanged logs' : pct(r)}: ${series.map((s) => `${s.name} ${f3(s.points[i].f1)}`).join(', ')}`}
              onPointerEnter={() => setHover(i)}
              onFocus={() => setHover(i)}
              onBlur={() => setHover(null)}
            />
          ))}
        </svg>
        {hover !== null && (
          <div
            className="tooltip"
            style={{ left: `${(x(RATES[hover]) / W) * 100}%` }}
            role="presentation"
          >
            <p className="tip-title">{RATES[hover] === 0 ? 'Unchanged logs' : `${pct(RATES[hover])} changed`}</p>
            {[...series]
              .sort((a, b) => b.points[hover].f1 - a.points[hover].f1)
              .map((s) => (
                <p key={s.id} className="tip-row">
                  <span className="tip-key" style={{ background: modelColor(s.id) }} />
                  <strong>{f3(s.points[hover].f1)}</strong> {s.name}
                </p>
              ))}
          </div>
        )}
      </div>

      <details className="table-view">
        <summary>Show as a table</summary>
        <table>
          <caption>
            Test F1, mean over seeds ({op.name}). Under each value: the 95% interval of the
            drop from unchanged logs (a negative end means F1 may have risen).
          </caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              {RATES.map((r) => (
                <th key={r} scope="col">
                  {r === 0 ? 'Unchanged' : pct(r)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {series.map((s) => (
              <tr key={s.id}>
                <th scope="row">
                  {s.name} <span className="muted">({s.points[0].seeds} {s.points[0].seeds === 1 ? 'seed' : 'seeds'})</span>
                </th>
                {s.points.map((p, i) => (
                  <td key={i}>
                    {f3(p.f1)}
                    {i > 0 && p.seeds > 1 && (
                      <span className="ci">
                        drop {f3(p.drop_ci[0])} to {f3(p.drop_ci[1])}
                      </span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}
