import type { DriftChanges, DriftImpact } from './api'

const number = new Intl.NumberFormat('en')
const percent = (v: number) => `${(v * 100).toFixed(1)}%`
const plural = (n: number, word: string) => `${number.format(n)} ${word}${n === 1 ? '' : 's'}`

/** What each band means for the person on duty. The score is a proxy: it never proves harm or safety. */
const BANDS: Record<DriftImpact['band'], { name: string; advice: string }> = {
  none: {
    name: 'Almost no change in alerts',
    advice: 'The alerts hardly depend on the new texts. That does not prove they are right, so look at a few of them, and include the new wording in the next retraining.',
  },
  low: {
    name: 'Small change in alerts',
    advice: 'A few alerts depend on the new texts. Check the messages listed here when you have time.',
  },
  medium: {
    name: 'Medium change in alerts',
    advice: 'Check the messages listed here. If they are harmless, some alerts are probably false until the model is retrained with them.',
  },
  high: {
    name: 'Large change in alerts',
    advice: 'Do not rely on the alerts alone. Check the messages listed here first: if they are harmless, retrain the model with them.',
  },
}

function Impact({ impact, guessed }: { impact: DriftImpact; guessed: boolean }) {
  const { score, alerts, caused_by_new_texts: caused, hidden_by_new_texts: hidden } = impact
  const rated = !impact.few_alerts
  const band = BANDS[impact.band]
  return (
    <div className="impact">
      <h3>Drift impact (label-free proxy)</h3>
      <p className={`impact-score band-${rated ? impact.band : 'unrated'}`}>
        {rated ? (
          <>
            <strong>{Math.round(score)}</strong> of 100 <span>{band.name}</span>
          </>
        ) : (
          <span>Too few alerts to rate</span>
        )}
      </p>
      {rated && (
        <div className="impact-meter" aria-hidden="true">
          <i className={`band-${impact.band}`} style={{ width: `${Math.min(score, 100)}%` }} />
        </div>
      )}
      <p>
        The last {number.format(impact.sessions)} verdicts gave {plural(alerts, 'alert')}.{' '}
        {alerts === 0 && hidden === 0
          ? 'With no alerts to compare, the score cannot say anything about harm.'
          : caused === 0 && hidden === 0
          ? 'All stay the same when the new texts are undone.'
          : `When the new texts are undone, ${caused} of them disappear and ${plural(hidden, 'new one')} would be raised.`}
      </p>
      {rated && <p>{band.advice}</p>}
      <p className="muted">
        The score compares the alerts with and without the new texts. It uses no labels, so it is an
        indication, not a measurement of lost accuracy.
      </p>
      {guessed && (
        <p className="muted">
          The score trusts the match shown under “What changed”. If a text is really a new message,
          it can cause false alerts that this score misses.
        </p>
      )}
      {impact.not_covered.length > 0 && (
        <p className="muted">
          The score does not include changes in how often, or in which order, messages are logged.
        </p>
      )}
    </div>
  )
}

function More({ total, shown }: { total: number; shown: number }) {
  return total > shown ? <li className="muted">and {total - shown} more</li> : null
}

function Changes({ changes }: { changes: DriftChanges }) {
  const { reworded, new_message: added, frequency, sequence, counts } = changes
  return (
    <div className="changes">
      <h3>What changed</h3>
      {reworded.length > 0 && (
        <>
          <h4>Looks like a rewording of a known message</h4>
          <ul>
            {reworded.map((e) => (
              <li key={e.id}>
                <code>{e.text}</code>
                <span>
                  was <code>{e.was}</code> ({plural(e.lines, 'line')})
                </span>
              </li>
            ))}
            <More total={counts.reworded} shown={reworded.length} />
          </ul>
        </>
      )}
      {added.length > 0 && (
        <>
          <h4>New message</h4>
          <ul>
            {added.map((e) => (
              <li key={e.id}>
                <code>{e.text}</code>
                <span>{plural(e.lines, 'line')}</span>
              </li>
            ))}
            <More total={counts.new_message} shown={added.length} />
          </ul>
        </>
      )}
      {frequency.length > 0 && (
        <>
          <h4>Logged more or less often than usual</h4>
          <ul>
            {frequency.map((e) => (
              <li key={e.id}>
                <code>{e.text}</code>
                <span>
                  {percent(e.share_before)} of lines before, {percent(e.share_now)} now
                </span>
              </li>
            ))}
            <More total={counts.frequency} shown={frequency.length} />
          </ul>
        </>
      )}
      {sequence.length > 0 && (
        <>
          <h4>Unusual order</h4>
          <ul>
            {sequence.map((e) => (
              <li key={e.ids.join('-')}>
                <code>{e.first}</code>
                <span>
                  directly followed by <code>{e.then}</code>
                </span>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}

/** Shown on an alarm, or when new texts appear before the monitor raises one. */
export function DriftExplanation({
  changes,
  impact,
  alarm,
}: {
  changes: DriftChanges
  impact: DriftImpact
  alarm: boolean
}) {
  const newTexts = changes.reworded.length + changes.new_message.length > 0
  if (!alarm && !newTexts) return null
  return (
    <div className="drift-explain">
      <Impact impact={impact} guessed={changes.reworded.length > 0} />
      {changes.types.length > 0 && <Changes changes={changes} />}
    </div>
  )
}
