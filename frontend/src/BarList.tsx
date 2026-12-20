export interface Bar {
  key: string
  label: string
  value: number
  std?: number
  color: string
  note?: string
}

/** Horizontal bars on a 0–1 scale with a ±1 std whisker; every value is printed. */
export function BarList({ bars, caption }: { bars: Bar[]; caption: string }) {
  return (
    <figure className="bars">
      <figcaption className="visually-hidden">{caption}</figcaption>
      {bars.map((b) => (
        <div key={b.key} className="bar-row">
          <span className="bar-label">
            {b.label}
            {b.note && <span className="bar-note">{b.note}</span>}
          </span>
          <span className="bar-track" aria-hidden="true">
            <span className="bar-fill" style={{ width: `${b.value * 100}%`, background: b.color }} />
            {!!b.std && (
              <span
                className="whisker"
                style={{
                  left: `${Math.max(0, b.value - b.std) * 100}%`,
                  width: `${(Math.min(1, b.value + b.std) - Math.max(0, b.value - b.std)) * 100}%`,
                }}
              />
            )}
          </span>
          <span className="bar-value">
            {b.value.toFixed(3)}
            {!!b.std && <span className="muted"> ± {b.std.toFixed(3)}</span>}
          </span>
        </div>
      ))}
    </figure>
  )
}
