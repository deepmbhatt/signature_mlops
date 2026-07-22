import {
  createContext,
  useContext,
  useEffect,
  useState,
  type PropsWithChildren,
} from 'react'
import type { Session } from '@supabase/supabase-js'
import { devBypass, supabase } from './lib/supabase'

interface AuthValue {
  session: Session | null
  ready: boolean
  signedIn: boolean
  signIn(email: string, password: string): Promise<void>
  signOut(): Promise<void>
}

const AuthContext = createContext<AuthValue | null>(null)

export function AuthProvider({
  children,
}: PropsWithChildren) {
  const [session, setSession] = useState<Session | null>(
    null,
  )
  const [ready, setReady] = useState(devBypass)

  useEffect(() => {
    if (devBypass) {
      setReady(true)
      return
    }

    if (!supabase) {
      console.error(
        'Supabase environment variables are not configured.',
      )
      setReady(true)
      return
    }

    let mounted = true

    async function restoreSession() {
      if (!supabase) {
        return
      }

      const { data, error } =
        await supabase.auth.getSession()

      if (!mounted) {
        return
      }

      if (error) {
        console.error(
          'Failed to restore Supabase session:',
          error.message,
        )
        setSession(null)
      } else {
        setSession(data.session)

        console.log(
          'Existing session found:',
          Boolean(data.session),
        )
        console.log(
          'Access token exists:',
          Boolean(data.session?.access_token),
        )
      }

      setReady(true)
    }

    void restoreSession()

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange(
      (event, nextSession) => {
        if (!mounted) {
          return
        }

        console.log('Supabase auth event:', event)
        console.log(
          'Session exists:',
          Boolean(nextSession),
        )
        console.log(
          'Access token exists:',
          Boolean(nextSession?.access_token),
        )

        setSession(nextSession)
        setReady(true)
      },
    )

    return () => {
      mounted = false
      subscription.unsubscribe()
    }
  }, [])

  const value: AuthValue = {
    session,
    ready,

    signedIn: devBypass || Boolean(session),

    async signIn(email, password) {
      if (devBypass) {
        return
      }

      if (!supabase) {
        throw new Error(
          'Supabase environment variables are not configured.',
        )
      }

      const { data, error } =
        await supabase.auth.signInWithPassword({
          email,
          password,
        })

      if (error) {
        throw error
      }

      if (!data.session) {
        throw new Error(
          'Login succeeded, but Supabase did not create a session.',
        )
      }

      setSession(data.session)

      console.log('Login successful:', true)
      console.log(
        'Logged-in user:',
        data.session.user.email,
      )
      console.log(
        'Access token exists:',
        Boolean(data.session.access_token),
      )
    },

    async signOut() {
      if (devBypass) {
        setSession(null)
        return
      }

      if (!supabase) {
        throw new Error(
          'Supabase environment variables are not configured.',
        )
      }

      const { error } = await supabase.auth.signOut()

      if (error) {
        throw error
      }

      setSession(null)
    },
  }

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  const context = useContext(AuthContext)

  if (!context) {
    throw new Error(
      'useAuth must be used inside AuthProvider',
    )
  }

  return context
}