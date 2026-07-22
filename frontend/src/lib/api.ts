import { supabase } from './supabase'

const localHosts = new Set(['localhost', '127.0.0.1'])

function resolveBaseUrl() {
  const configured = (import.meta.env.VITE_API_URL as string | undefined)?.trim()

  if (!configured) {
    return import.meta.env.DEV ? 'http://localhost:8000/api/v1' : '/api/v1'
  }

  try {
    const parsed = new URL(configured, window.location.origin)
    const runtimeIsLocal = localHosts.has(window.location.hostname)
    const configuredIsLocal = localHosts.has(parsed.hostname)

    if (!import.meta.env.DEV && configuredIsLocal && !runtimeIsLocal) {
      return '/api/v1'
    }

    return parsed.toString().replace(/\/$/, '')
  } catch {
    return configured.replace(/\/$/, '')
  }
}

const baseUrl = resolveBaseUrl()

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message) }
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = (await supabase?.auth.getSession())?.data.session?.access_token
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const response = await fetch(`${baseUrl}${path}`, { ...init, headers })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(body?.detail ?? body?.message ?? 'The request failed.', response.status)
  }
  return response.json() as Promise<T>
}

export function uploadForm(file: File, fields: Record<string, string> = {}): FormData {
  const form = new FormData()
  form.append('file', file)
  Object.entries(fields).forEach(([key, value]) => form.append(key, value))
  return form
}

