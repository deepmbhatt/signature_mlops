import { useQuery } from '@tanstack/react-query'
import { api } from '../lib/api'
import { Card, DecisionBadge, PageHeader, Spinner } from '../components'
import type { Verification } from '../types'

export function History() {
  const history = useQuery({ queryKey: ['verifications'], queryFn: () => api<{ items: Verification[] }>('/verifications?limit=200') })
  return <><PageHeader eyebrow="Immutable evidence" title="Verification history" />{history.isLoading ? <Spinner /> : <Card><div className="table-wrap"><table><thead><tr><th>Created</th><th>Decision</th><th>Similarity</th><th>Distance</th><th>Latency</th><th>Model</th></tr></thead><tbody>{history.data?.items.map(item => <tr key={item.id}><td>{new Date(item.created_at).toLocaleString()}</td><td><DecisionBadge decision={item.decision}/></td><td>{item.similarity_score?.toFixed(3) ?? '—'}</td><td>{item.raw_distance?.toFixed(4) ?? '—'}</td><td>{Math.round(item.total_request_time_ms)} ms</td><td>{item.model_version}</td></tr>)}</tbody></table></div></Card>}</>
}

