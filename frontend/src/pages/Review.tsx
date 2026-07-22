import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../lib/api'
import { Card, PageHeader, Spinner } from '../components'
import type { Feedback } from '../types'

export function Review() {
  const client = useQueryClient(); const queue = useQuery({ queryKey: ['review'], queryFn: () => api<{ items: Feedback[] }>('/review-queue') })
  const review = useMutation({ mutationFn: ({ id, status, label }: { id: string; status: string; label: string }) => api(`/feedback/${id}/review`, { method: 'PATCH', body: JSON.stringify({ status, reviewed_label: label }) }), onSuccess: () => client.invalidateQueries({ queryKey: ['review'] }) })
  return <><PageHeader eyebrow="Human-in-the-loop" title="Review queue" />{queue.isLoading ? <Spinner /> : <div className="review-list">{queue.data?.items.map(item => <Card key={item.id}><div className="card-heading"><div><p className="eyebrow">Feedback submission</p><h2>{item.correctness}</h2></div><code>{item.verification_id.slice(0, 8)}</code></div><p>User label: <b>{item.actual_label}</b></p><p>{item.notes || 'No notes provided.'}</p><div className="review-actions"><button className="button primary" onClick={() => review.mutate({ id: item.id, status: 'approved', label: item.actual_label })}>Approve ground truth</button><button className="button ghost danger" onClick={() => review.mutate({ id: item.id, status: 'rejected', label: 'unknown' })}>Reject</button></div></Card>)}</div>}{!queue.data?.items.length && <Card><div className="empty">No feedback is waiting for review.</div></Card>}</>
}

