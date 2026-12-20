import type { Flagged } from './useStream'
import { LineList } from './LineList'

function verdictText(f: Flagged): string {
  const v = f.latest
  if (!v.alert) return `Alert cleared once more lines arrived. Latest score ${v.score.toFixed(2)}.`
  return v.final
    ? 'Alert. This is the final verdict on all of the block’s lines.'
    : 'Provisional alert. More lines for this block may still arrive.'
}

function truthText(f: Flagged): string {
  const { label, alert } = f.latest
  if (label === 1) return alert ? 'The dataset labels this block a real anomaly.' : 'The dataset labels this block a real anomaly, but it is not alerting now.'
  if (label === 0)
    return alert ? 'The dataset labels this block normal, so this alert is a false alarm.' : 'The dataset labels this block normal.'
  return 'This block has no label in the dataset.'
}

export function SessionInspector({ flagged, threshold }: { flagged: Flagged | null; threshold: number }) {
  if (!flagged) {
    return (
      <section className="inspector empty">
        <p>Select an alert to see its log lines and the lines the model weighed most.</p>
      </section>
    )
  }
  const v = flagged.latest
  const shown = flagged.lastAlert
  const state = v.alert ? (v.final ? 'alert' : 'provisional') : 'cleared'
  return (
    <section className={`inspector state-${state}`} aria-live="polite">
      <h2 className="block-id">{v.block_id}</h2>
      <p className="verdict">{verdictText(flagged)}</p>
      <p className="truth">{truthText(flagged)}</p>
      <dl className="mini-facts">
        <div>
          <dt>Score</dt>
          <dd>{v.score.toFixed(2)}</dd>
        </div>
        <div>
          <dt>Alert line</dt>
          <dd>{threshold.toFixed(2)}</dd>
        </div>
        <div>
          <dt>p-value</dt>
          <dd>{v.p_value < 0.0001 ? '< 0.0001' : v.p_value.toFixed(4)}</dd>
        </div>
        <div>
          <dt>Lines</dt>
          <dd>{v.n_lines}</dd>
        </div>
      </dl>
      {shown.lines && (
        <>
          <h3>
            {v.alert ? 'Log lines' : `Log lines at the time of the alert (${shown.n_lines})`}
          </h3>
          <LineList lines={shown.lines} top={shown.top_lines.map((l) => l.position)} />
        </>
      )}
    </section>
  )
}
