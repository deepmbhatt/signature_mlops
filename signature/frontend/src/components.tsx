import type { PropsWithChildren, ReactNode } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { useAuth } from './auth'
import type { Decision } from './types'

export function Shell() {
  const auth = useAuth()
  const links = [['/', 'Overview'], ['/people', 'People'], ['/verify', 'Verify'], ['/batch', 'Batch'], ['/review', 'Review'], ['/history', 'History']]
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark">S</span><div><strong>SignaSure</strong><small>Model V1 Console</small></div></div>
      <nav>{links.map(([to, label]) => <NavLink key={to} to={to} end={to === '/'}>{label}</NavLink>)}</nav>
      <div className="sidebar-foot"><span className="status-dot" /> API connected<button className="link-button" onClick={() => auth.signOut()}>Sign out</button></div>
    </aside>
    <main><Outlet /></main>
  </div>
}

export function PageHeader({ eyebrow, title, action }: { eyebrow: string; title: string; action?: ReactNode }) {
  return <header className="page-header"><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1></div>{action}</header>
}

export function Card({ children, className = '' }: PropsWithChildren<{ className?: string }>) {
  return <section className={`card ${className}`}>{children}</section>
}

const decisionLabels: Record<Decision, string> = { likely_match: 'Likely match', review_required: 'Review required', no_match: 'No match', invalid_input: 'Invalid input' }
export function DecisionBadge({ decision }: { decision: Decision }) {
  return <span className={`badge ${decision}`}>{decisionLabels[decision]}</span>
}

export function Notice({ children, tone = 'info' }: PropsWithChildren<{ tone?: 'info' | 'danger' | 'success' }>) {
  return <div className={`notice ${tone}`}>{children}</div>
}

export function Spinner() { return <div className="spinner" aria-label="Loading" /> }

