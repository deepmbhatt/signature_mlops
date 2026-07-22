import {
  createClient,
  type SupabaseClient,
} from '@supabase/supabase-js'

const url = import.meta.env.VITE_SUPABASE_URL as
  | string
  | undefined

const key = import.meta.env.VITE_SUPABASE_ANON_KEY as
  | string
  | undefined

export const devBypass =
  import.meta.env.VITE_DEV_AUTH_BYPASS === 'true'

if (!devBypass && !url) {
  throw new Error(
    'VITE_SUPABASE_URL is missing from frontend/.env',
  )
}

if (!devBypass && !key) {
  throw new Error(
    'VITE_SUPABASE_ANON_KEY is missing from frontend/.env',
  )
}

export const supabase: SupabaseClient | null =
  url && key ? createClient(url, key) : null