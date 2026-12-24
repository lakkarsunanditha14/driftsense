import type { DriftChanges, DriftImpact } from './api'

const number = new Intl.NumberFormat('en')
const percent = (v: number) => `${(v * 100).toFixed(1)}%`
const plural = (n: number, word: string) => `${number.format(n)} ${word}${n === 1 ? '' : 's'}`

/** What each band means for the person on duty. */
const BANDS: Record<DriftImpact['band'], { name: string; advice: string }> = {
  none: {
    name: 'No impact',
    advice: 'The new texts change almost no alert. Keep using the alerts, and include the new wording in the next retraining.',
  },
  low: {
    name: 'Low impact',
    advice: 'The new texts change a few alerts. Check the messages listed here when you have time.',
  },
  medium: {
    name: 'Medium impact',
    advice: 'Check the messages listed here. If they are harmless, expect false alerts until the model is retrained with them.',
  },
  high: {
    name: 'High impact',
    advice: 'Do not rely on the alerts alone. Check the messages listed here first: if they are harmless, retrain the model with them.',
  },
}

function Impact({ impact, guessed }: { impact: DriftImpact; guessed: boolean }) {
  const { score, alerts, caused_by_new_texts: caused, hidden_by_new_texts: hidden } = impact
  const rated = !impact.few_alerts
  const band = BANDS[impact.band]
  return (
    <div className="impact">
      <h3>How much it hurts</h3>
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
        {caused === 0 && hidden === 0
          ? 'All stay the same when the new texts are undone.'
          : `When the new texts are undone, ${caused} of them disappear and ${plural(hidden, 'new one')} would be raised.`}
      </p>
      {rated && <p>{band.advice}</p>}
      {guessed && (
        <p className="muted">
          The score trusts the match shown under “What changed”. If a text is really a new message,
          the true impact can be higher.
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
