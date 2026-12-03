// Base URL for the backend API.
// In development this is "/api", which the Vite dev server proxies to FastAPI
// (see vite.config.js). Override with VITE_API_URL for other environments.
export const API_BASE_URL = import.meta.env.VITE_API_URL ?? '/api'

export async function apiGet(path) {
  const response = await fetch(`${API_BASE_URL}${path}`)
  if (!response.ok) {
    throw new Error(`Request to ${path} failed with status ${response.status}`)
  }
  return response.json()
}
