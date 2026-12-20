import { useCallback, useEffect, useRef, useState } from 'react'
import {
  streamUrl,
  type StreamDone,
  type StreamEvent,
  type StreamSession,
  type StreamTick,
} from './api'

export type PointKind = 'normal' | 'provisional' | 'alert'

/** One verdict as it happened: drawn on the live score plot. */
export interface Point {
  score: number
  kind: PointKind
  time: string
}

/** A block that raised an alert at least once during the replay. */
export interface Flagged {
  latest: StreamSession
  lastAlert: StreamSession
  seq: number
}

export type Phase = 'idle' | 'running' | 'stopped' | 'done'

const FLUSH_MS = 200

/** Connects to the live stream. Messages can arrive hundreds per second, so they are
 * collected in refs and copied into React state a few times per second. */
export function useStream() {
  const [phase, setPhase] = useState<Phase>('idle')
  const [tick, setTick] = useState<StreamTick | null>(null)
  const [done, setDone] = useState<StreamDone | null>(null)
  const [flagged, setFlagged] = useState<Flagged[]>([])
  const [error, setError] = useState<string | null>(null)
  const [version, setVersion] = useState(0)

  const points = useRef<Point[]>([])
  const flaggedMap = useRef(new Map<string, Flagged>())
  const latestTick = useRef<StreamTick | null>(null)
  const dirty = useRef(false)
  const socket = useRef<WebSocket | null>(null)

  const flush = useCallback(() => {
    if (!dirty.current) return
    dirty.current = false
    setTick(latestTick.current)
    // alerting blocks first, then cleared ones; newest first within each group
    setFlagged(
      [...flaggedMap.current.values()].sort(
        (a, b) => Number(b.latest.alert) - Number(a.latest.alert) || b.seq - a.seq,
      ),
    )
    setVersion((v) => v + 1)
  }, [])

  useEffect(() => () => socket.current?.close(), [])

  const start = useCallback(
    (speed: number) => {
      socket.current?.close()
      points.current = []
      flaggedMap.current = new Map()
      latestTick.current = null
      dirty.current = true
      setDone(null)
      setError(null)
      setPhase('running')
      flush()

      const ws = new WebSocket(streamUrl(speed))
      socket.current = ws
      let seq = 0
      let finished = false
      const timer = window.setInterval(flush, FLUSH_MS)

      ws.onmessage = (message) => {
        const event = JSON.parse(message.data as string) as StreamEvent
        dirty.current = true
        if (event.type === 'session') {
          seq += 1
          const kind: PointKind = event.alert ? (event.final ? 'alert' : 'provisional') : 'normal'
          points.current.push({ score: event.score, kind, time: event.log_time })
          const known = flaggedMap.current.get(event.block_id)
          if (event.alert || known) {
            flaggedMap.current.set(event.block_id, {
              latest: event,
              lastAlert: event.alert ? event : known!.lastAlert,
              seq,
            })
          }
        } else if (event.type === 'tick') {
          latestTick.current = event
        } else if (event.type === 'done') {
          finished = true
          setDone(event)
        } else {
          setError(event.detail)
        }
      }
      ws.onerror = () => {
        setError('The live stream could not connect. Check that the scoring service is running.')
      }
      ws.onclose = () => {
        window.clearInterval(timer)
        if (socket.current !== ws) return // a newer replay has started
        flush()
        setPhase(finished ? 'done' : 'stopped')
      }
    },
    [flush],
  )

  const stop = useCallback(() => socket.current?.close(), [])

  return { phase, tick, done, flagged, error, version, points, start, stop }
}
