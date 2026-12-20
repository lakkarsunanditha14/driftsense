import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API (uvicorn) runs on port 8000. In development the dashboard runs on Vite's port
// and forwards API calls there, so the browser only ever talks to one address.
// Set DRIFTSENSE_API to point at a service on another address.
const API = process.env.DRIFTSENSE_API ?? 'http://127.0.0.1:8000'

export default defineConfig(({ mode }) => ({
  // the static demo is served from a sub-path, so it uses relative asset paths
  base: mode === 'demo' ? './' : '/',
  plugins: [react()],
  server: {
    proxy: {
      '/health': API,
      '/score': API,
      '/templates': API,
      '/replay': API,
      '/ws': { target: API, ws: true },
    },
  },
}))
