import type { StreamLine } from './api'

/** A session's log lines, each with the model's attention on it. The most-attended
 * lines are the ones the model leaned on for its verdict. */
export function LineList({ lines, top }: { lines: StreamLine[]; top: number[] }) {
  const most = Math.max(...lines.map((l) => l.attention), 1e-9)
  return (
    <ol className="lines">
      {lines.map((line) => (
        <li key={line.position} className={top.includes(line.position) ? 'top' : undefined}>
          <span className="pos">{line.position + 1}</span>
          <span className="weight" title={`attention ${line.attention.toFixed(3)}`}>
            <span style={{ width: `${(line.attention / most) * 100}%` }} />
          </span>
          <code className="text">
            {line.text}
            {line.is_new_template && <span className="new">new message type</span>}
          </code>
        </li>
      ))}
    </ol>
  )
}
