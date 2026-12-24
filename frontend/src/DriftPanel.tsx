import { DriftExplanation } from './DriftExplanation'
import type { DriftSignal, StreamDrift, StreamUpdate } from './api'

const number = new Intl.NumberFormat('en')

/** What each monitor signal means, in the operator's words. */
const SIGNALS: { id: DriftSignal; name: string; show: (v: number) => string }[] = [
  { id: 'unknown_rate', name: 'Lines with a message type not seen in training', show: (v) => `${(v * 100).toFixed(1)}%` },
  { id: 'mmd', name: 'Change in what the sessions say (MMD)', show: (v) => v.toFixed(3) },
  { id: 'score_ks', name: 'Change in the model’s scores (KS)', show: (v) => v.toFixed(3) },
]

const UPDATE_TEXT = {
  reword: 'three common messages are reworded (“Receiving block” becomes “Getting block”)',
  new_message: 'a harmless new message (“Checksum verified”) appears in about 20% of blocks',
} as const

export function DriftPanel({
  checks,
  update,
  window,
}: {
  checks: StreamDrift[]
  update: StreamUpdate | null
  window: number | undefined
}) {
  const latest = checks.at(-1)
  const alarms = checks.filter((c) => c.alarm).length

  return (
    <section className="drift" aria-label="Drift monitor" aria-live="polite">
      <div className="drift-head">
        <h2>Drift monitor</h2>
        {latest ? (
          <p className={`drift-status ${latest.alarm ? 'is-alarm' : 'is-clear'}`}>
            <span aria-hidden="true">{latest.alarm ? '!' : '✓'}</span>
            {latest.alarm
              ? 'Drift alarm: the logs no longer look like the training period'
              : latest.changes && latest.changes.reworded.length + latest.changes.new_message.length > 0
                ? 'No alarm: a few new texts appeared, below the alarm limit'
                : 'No drift in the latest check'}
          </p>
        ) : (
          <p className="drift-status">
            Waiting for the first check
            {window ? ` (one every ${window} scored blocks)` : ''}
          </p>
        )}
      </div>

      {update && update.drift !== 'none' && (
        <p className="drift-update">
          Simulated software update from line {number.format(update.from_line)} of{' '}
          {number.format(update.of_lines)}: {UPDATE_TEXT[update.drift]}. Labels do not change.
        </p>
      )}

      {checks.length > 0 && (
        <>
          <ol className="drift-strip" aria-label={`${alarms} of ${checks.length} checks raised a drift alarm`}>
            {checks.map((c) => (
              <li
                key={c.check}
                className={c.alarm ? 'is-alarm' : 'is-clear'}
                title={`Check ${c.check}${c.log_time ? ` at ${c.log_time.slice(11)}` : ''}: ${c.alarm ? 'alarm' : 'no drift'}`}
              />
            ))}
          </ol>
          <p className="drift-count">
            {alarms} of {checks.length} checks raised an alarm. Each check compares the last{' '}
            {latest!.sessions} scored blocks with normal traffic from the validation period; no
            labels are used.
          </p>
          {latest!.changes && latest!.impact && (
            <DriftExplanation changes={latest!.changes} impact={latest!.impact} alarm={latest!.alarm} />
          )}
          <table className="drift-signals">
            <caption>Latest check (check {latest!.check})</caption>
            <thead>
              <tr>
                <th scope="col">Signal</th>
                <th scope="col">Now</th>
                <th scope="col">Alarm above</th>
              </tr>
            </thead>
            <tbody>
              {SIGNALS.map((s) => {
                const fired = latest!.fired.includes(s.id)
                return (
                  <tr key={s.id} className={fired ? 'is-alarm' : undefined}>
                    <th scope="row">{s.name}</th>
                    <td>
                      {s.show(latest![s.id])}
                      {fired && <span className="fired"> over the limit</span>}
                    </td>
                    <td>{s.show(latest!.thresholds[s.id])}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {latest!.alarm && !latest!.impact && (
            <p className="drift-advice">
              Session alerts may be less reliable until this is handled. Check whether a software
              update was deployed; then reset the alert line on recent traffic without labels (A1,
              evaluated offline in E4) or retrain with the new messages.
            </p>
          )}
        </>
      )}
    </section>
  )
}
