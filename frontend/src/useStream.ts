import { useCallback, useEffect, useRef, useState } from 'react'
import {
  api,
  DEMO,
  streamUrl,
  type StreamDone,
  type StreamDrift,
  type StreamEvent,
  type StreamUpdate,
  type Update,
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
  const [checks, setChecks] = useState<StreamDrift[]>([])
  const [update, setUpdate] = useState<StreamUpdate | null>(null)

  const points = useRef<Point[]>([])
  const flaggedMap = useRef(new Map<string, Flagged>())
  const latestTick = useRef<StreamTick | null>(null)
  const driftChecks = useRef<StreamDrift[]>([])
  const dirty = useRef(false)
  const stopper = useRef<() => void>(() => {})

  const flush = useCallback(() => {
    if (!dirty.current) return
    dirty.current = false
    setTick(latestTick.current)
    setChecks([...driftChecks.current])
    // alerting blocks first, then cleared ones; newest first within each group
    setFlagged(
      [...flaggedMap.current.values()].sort(
        (a, b) => Number(b.latest.alert) - Number(a.latest.alert) || b.seq - a.seq,
      ),
    )
    setVersion((v) => v + 1)
  }, [])

  useEffect(() => () => stopper.current(), [])

  const start = useCallback(
    (speed: number, change: Update = 'none') => {
      stopper.current()
      points.current = []
      flaggedMap.current = new Map()
      latestTick.current = null
      driftChecks.current = []
      setUpdate(null)
      dirty.current = true
      setDone(null)
      setError(null)
      setPhase('running')
      flush()

      let seq = 0
      let clock = ''
      let finished = false
      let stopped = false
      const timer = window.setInterval(flush, FLUSH_MS)

      const handle = (event: StreamEvent) => {
        dirty.current = true
        if (event.type === 'session') {
          seq += 1
          const kind: PointKind = event.alert ? (event.final ? 'alert' : 'provisional') : 'normal'
          // the axis shows the replay clock: final verdicts carry each block's own
          // last-seen time, which can be earlier than lines already replayed
          if (event.log_time > clock) clock = event.log_time
          points.current.push({ score: event.score, kind, time: clock })
          const known = flaggedMap.current.get(event.block_id)
          if (event.alert || known) {
            flaggedMap.current.set(event.block_id, {
              latest: event,
              lastAlert: event.alert ? event : known!.lastAlert,
              seq,
            })
          }
        } else if (event.type === 'tick') {
          if (event.log_time && event.log_time > clock) clock = event.log_time
          latestTick.current = event
        } else if (event.type === 'drift') {
          driftChecks.current.push(event)
        } else if (event.type === 'update') {
          setUpdate(event)
        } else if (event.type === 'done') {
          finished = true
          setDone(event)
        } else {
          setError(event.detail)
        }
      }
      const end = () => {
        window.clearInterval(timer)
        if (stopped) return // a newer replay has started
        stopped = true
        flush()
        setPhase(finished ? 'done' : 'stopped')
      }

      if (DEMO) {
        // play the recording against its own log clock, like the server does
        let cancelled = false
        stopper.current = () => {
          cancelled = true
          end()
        }
        void api
          .replayEvents(change)
          .then(async (events) => {
            const pace = playbackClock(speed)
            for (const event of events) {
              if (cancelled) return
              const wait = pace(event)
              if (wait > 0) await new Promise((r) => window.setTimeout(r, wait))
              if (cancelled) return
              handle(event)
            }
            end()
          })
          .catch((e: Error) => {
            setError(e.message)
            end()
          })
        return
      }

      const ws = new WebSocket(streamUrl(speed, change))
      stopper.current = () => ws.close()
      ws.onmessage = (message) => handle(JSON.parse(message.data as string) as StreamEvent)
      ws.onerror = () => {
        setError('The live stream could not connect. Check that the scoring service is running.')
      }
      ws.onclose = end
    },
    [flush],
  )

  const stop = useCallback(() => stopper.current(), [])

  return { phase, tick, done, flagged, error, version, points, checks, update, start, stop }
}

/** Milliseconds to wait before playing `event`: log time / speed, never more than 2 s
 * for a quiet stretch of the log (the server's replay does the same). */
function playbackClock(speed: number) {
  const MAX_WAIT_MS = 2000
  let logStart: number | null = null
  let wallStart = 0
  let clock = 0
  return (event: StreamEvent): number => {
    if (!('log_time' in event) || !event.log_time) return 0
    clock = Math.max(clock, Date.parse(event.log_time.replace(' ', 'T')))
    if (logStart === null) {
      logStart = clock
      wallStart = performance.now()
      return 0
    }
    const due = wallStart + (clock - logStart) / speed
    let wait = due - performance.now()
    if (wait > MAX_WAIT_MS) {
      wallStart -= wait - MAX_WAIT_MS
      wait = MAX_WAIT_MS
    }
    return wait
  }
}
