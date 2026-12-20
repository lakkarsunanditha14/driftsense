import { useEffect, useRef, useState, type RefObject } from 'react'
import type { Point } from './useStream'

const Y_MIN = -24
const Y_MAX = 18
const PAD = { left: 40, right: 12, top: 14, bottom: 24 }

function token(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

/** Every verdict in arrival order: x = verdict number, y = anomaly score. */
export function ScorePlot({
  points,
  version,
  threshold,
}: {
  points: RefObject<Point[]>
  version: number
  threshold: number
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [width, setWidth] = useState(0)

  useEffect(() => {
    const element = canvas.current?.parentElement
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const element = canvas.current
    if (!element || width === 0) return
    const height = element.clientHeight
    const ratio = window.devicePixelRatio || 1
    element.width = width * ratio
    element.height = height * ratio
    const ctx = element.getContext('2d')
    if (!ctx) return
    ctx.scale(ratio, ratio)
    ctx.clearRect(0, 0, width, height)

    const data = points.current ?? []
    const plotW = width - PAD.left - PAD.right
    const plotH = height - PAD.top - PAD.bottom
    const x = (i: number) => PAD.left + (data.length > 1 ? (i / (data.length - 1)) * plotW : 0)
    const y = (s: number) =>
      PAD.top + (1 - (Math.min(Y_MAX, Math.max(Y_MIN, s)) - Y_MIN) / (Y_MAX - Y_MIN)) * plotH
    const ui = token('--ui')

    // grid and score axis
    ctx.font = `12px ${ui}`
    ctx.textBaseline = 'middle'
    ctx.textAlign = 'right'
    for (const s of [-20, -10, 0, 10]) {
      ctx.strokeStyle = token('--rule')
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(PAD.left, Math.round(y(s)) + 0.5)
      ctx.lineTo(width - PAD.right, Math.round(y(s)) + 0.5)
      ctx.stroke()
      ctx.fillStyle = token('--muted')
      ctx.fillText(String(s), PAD.left - 8, y(s))
    }

    // the alert line: sessions above it raise an alert
    const alertColor = token('--alert')
    ctx.fillStyle = alertColor
    ctx.globalAlpha = 0.06
    ctx.fillRect(PAD.left, PAD.top, plotW, y(threshold) - PAD.top)
    ctx.globalAlpha = 1
    ctx.strokeStyle = alertColor
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(PAD.left, y(threshold))
    ctx.lineTo(width - PAD.right, y(threshold))
    ctx.stroke()
    ctx.textAlign = 'right'
    ctx.textBaseline = 'bottom'
    ctx.fillText(`alert line ${threshold.toFixed(2)}`, width - PAD.right, y(threshold) - 3)

    // verdicts: normal first, alerts on top
    const styles = {
      normal: { color: token('--normal'), r: 1.6, alpha: 0.35 },
      provisional: { color: token('--provisional'), r: 2.4, alpha: 0.8 },
      alert: { color: alertColor, r: 3, alpha: 0.95 },
    }
    for (const kind of ['normal', 'provisional', 'alert'] as const) {
      const style = styles[kind]
      ctx.fillStyle = style.color
      ctx.globalAlpha = style.alpha
      data.forEach((p, i) => {
        if (p.kind !== kind) return
        ctx.beginPath()
        ctx.arc(x(i), y(p.score), style.r, 0, Math.PI * 2)
        ctx.fill()
      })
    }
    ctx.globalAlpha = 1

    // log-time labels along the bottom
    ctx.fillStyle = token('--muted')
    ctx.textBaseline = 'top'
    if (data.length > 1) {
      const labels = Math.max(2, Math.min(6, Math.floor(plotW / 140)))
      for (let k = 0; k < labels; k += 1) {
        const i = Math.round((k / (labels - 1)) * (data.length - 1))
        ctx.textAlign = k === 0 ? 'left' : k === labels - 1 ? 'right' : 'center'
        ctx.fillText(data[i].time.slice(11), x(i), height - PAD.bottom + 8)
      }
    }
  }, [points, version, threshold, width])

  const data = points.current ?? []
  const alerts = data.filter((p) => p.kind !== 'normal').length
  return (
    <div className="plot">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`Live score plot: ${data.length} verdicts, ${alerts} of them alerts.`}
      />
    </div>
  )
}
