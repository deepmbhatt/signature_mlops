import { useQuery } from '@tanstack/react-query'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../lib/api'
import { Card, PageHeader, Spinner } from '../components'
import { AdaptiveDashboard } from './AdaptiveDashboard'

interface Summary { total_enrolled_people: number; total_reference_signatures: number; total_predictions: number; predictions_today: number; pending_reviews: number; reviewed_samples: number; current_model_version: string; current_drift_status: string }
interface Performance { reviewed_sample_count: number; decisive_sample_count: number; accuracy: number | null; precision: number | null; recall: number | null; f1: number | null }

export function Dashboard() {
  const summary = useQuery({ queryKey: ['summary'], queryFn: () => api<Summary>('/dashboard/summary'), refetchInterval: 30000 })
  const performance = useQuery({ queryKey: ['performance'], queryFn: () => api<Performance>('/dashboard/performance'), refetchInterval: 30000 })
  const history = useQuery({ queryKey: ['history'], queryFn: () => api<{ items: { created_at: string; total_request_time_ms: number }[] }>('/verifications?limit=100') })
  if (summary.isLoading) return <Spinner />
  if (summary.isError || !summary.data) {
    return <Card><p className="eyebrow">Operational intelligence</p><h2>Verification overview</h2><p className="denominator">The dashboard could not load summary data. Check the backend URL and CORS settings, then retry.</p></Card>
  }
  const s = summary.data
  const chart = [...(history.data?.items ?? [])].reverse().map((item, index) => ({ index: index + 1, latency: Math.round(item.total_request_time_ms) }))
  return <><PageHeader eyebrow="Operational intelligence" title="Verification overview" action={<span className={`drift-pill ${s.current_drift_status}`}>{s.current_drift_status.replaceAll('_', ' ')}</span>} />
    <div className="metric-grid">{[
      ['Enrolled people', s.total_enrolled_people], ['Active references', s.total_reference_signatures], ['Predictions', s.total_predictions], ['Today', s.predictions_today], ['Pending review', s.pending_reviews], ['Reviewed evidence', s.reviewed_samples],
    ].map(([label, value]) => <Card key={label as string}><span className="metric-label">{label}</span><strong className="metric-value">{value}</strong></Card>)}</div>
    <div className="dashboard-grid"><Card><div className="card-heading"><div><p className="eyebrow">Latency</p><h2>Total response time</h2></div><span>milliseconds</span></div><div className="chart"><ResponsiveContainer><AreaChart data={chart}><defs><linearGradient id="fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#bc5b39" stopOpacity={.35}/><stop offset="1" stopColor="#bc5b39" stopOpacity={0}/></linearGradient></defs><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="index"/><YAxis/><Tooltip/><Area type="monotone" dataKey="latency" stroke="#bc5b39" fill="url(#fill)"/></AreaChart></ResponsiveContainer></div></Card>
      <Card><p className="eyebrow">Reviewed performance</p><h2>Trusted evaluation only</h2><div className="performance-score">{performance.data?.accuracy == null ? '—' : `${Math.round(performance.data.accuracy * 100)}%`}<small>decisive accuracy</small></div><div className="mini-stats"><span>Precision <b>{formatMetric(performance.data?.precision)}</b></span><span>Recall <b>{formatMetric(performance.data?.recall)}</b></span><span>F1 <b>{formatMetric(performance.data?.f1)}</b></span></div><p className="denominator">Based on {performance.data?.reviewed_sample_count ?? 0} manually reviewed samples.</p></Card></div>
    <AdaptiveDashboard />
  </>
}

function formatMetric(value: number | null | undefined) { return value == null ? '—' : value.toFixed(2) }

