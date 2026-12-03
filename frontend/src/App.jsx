import { useEffect, useState } from 'react'
import { apiGet } from './lib/api'

// Phase 1 placeholder: proves the frontend runs, Tailwind works, and the
// backend is reachable. Real pages (Dashboard, Upload Center, ...) come in Phase 4.
export default function App() {
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    apiGet('/health').then(setHealth).catch((err) => setError(err.message))
  }, [])

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto max-w-2xl px-6 py-16">
        <h1 className="text-2xl font-semibold">AI Incident Intelligence Platform</h1>
        <p className="mt-2 text-slate-600">Phase 1 foundation: frontend is running.</p>

        <section className="mt-8 rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="text-sm font-medium uppercase tracking-wide text-slate-500">
            Backend status
          </h2>
          {error && <p className="mt-2 text-red-600">Backend unreachable: {error}</p>}
          {!error && !health && <p className="mt-2 text-slate-500">Checking...</p>}
          {health && (
            <pre className="mt-2 overflow-x-auto text-sm">{JSON.stringify(health, null, 2)}</pre>
          )}
        </section>
      </div>
    </main>
  )
}
