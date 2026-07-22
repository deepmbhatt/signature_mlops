import { useState, type FormEvent } from 'react'
import { Navigate } from 'react-router-dom'
import { useAuth } from '../auth'
import { Notice } from '../components'

export function Login() {
  const auth = useAuth()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  if (auth.signedIn) return <Navigate to="/" replace />
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('')
    try { await auth.signIn(email, password) } catch (reason) { setError(reason instanceof Error ? reason.message : 'Sign in failed.') } finally { setBusy(false) }
  }
  return <div className="login-page"><div className="login-art"><div className="art-content"><p className="eyebrow">Signature intelligence</p><h1>Trust, measured.<br />Evidence, preserved.</h1><p>Enroll references, verify signatures, review predictions, and understand drift from one focused workspace.</p></div></div><form className="login-card" onSubmit={submit}><div className="brand"><span className="brand-mark">S</span><strong>SignaSure</strong></div><h2>Welcome back</h2><p>Sign in to your private verification workspace.</p>{error && <Notice tone="danger">{error}</Notice>}<label>Email<input type="email" value={email} onChange={event => setEmail(event.target.value)} required /></label><label>Password<input type="password" value={password} onChange={event => setPassword(event.target.value)} required minLength={6} /></label><button className="button primary" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button><small>Predictions assist review and are not legal proof of forgery.</small></form></div>
}

