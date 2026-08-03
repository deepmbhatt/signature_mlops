import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useParams } from 'react-router-dom'
import { api, uploadForm } from '../lib/api'
import { Card, Notice, PageHeader, Spinner } from '../components'
import type { Person } from '../types'
import { AdaptiveProfileCard } from './AdaptiveProfileCard'

interface Signature { id: string; is_active: boolean; created_at: string; quality_features: { ink_ratio: number; blur_score: number } }
export function PersonDetail() {
  const { id = '' } = useParams(); const client = useQueryClient(); const [file, setFile] = useState<File | null>(null)
  const detail = useQuery({ queryKey: ['person', id], queryFn: () => api<{ person: Person; signatures: Signature[] }>(`/persons/${id}`) })
  const upload = useMutation({ mutationFn: () => api(`/persons/${id}/signatures`, { method: 'POST', body: uploadForm(file!) }), onSuccess: () => { setFile(null); client.invalidateQueries({ queryKey: ['person', id] }) } })
  const deactivate = useMutation({ mutationFn: (signatureId: string) => api(`/signatures/${signatureId}`, { method: 'PATCH' }), onSuccess: () => client.invalidateQueries({ queryKey: ['person', id] }) })
  if (detail.isLoading) return <Spinner />
  return <><PageHeader eyebrow={detail.data!.person.person_id} title={detail.data!.person.display_name} /><div className="two-column"><Card><p className="eyebrow">Add reference</p><h2>Genuine signature</h2><p>References are appended. Existing valid samples remain active.</p><label className="dropzone"><input type="file" accept="image/png,image/jpeg" onChange={event => setFile(event.target.files?.[0] ?? null)} /><b>{file?.name ?? 'Choose PNG or JPEG'}</b><span>Maximum 5 MB</span></label><button className="button primary" disabled={!file || upload.isPending} onClick={() => upload.mutate()}>{upload.isPending ? 'Validating…' : 'Add reference'}</button>{upload.error && <Notice tone="danger">{upload.error.message}</Notice>}</Card><Card><p className="eyebrow">Reference set</p><h2>{detail.data!.signatures.filter(item => item.is_active).length} active samples</h2><div className="reference-list">{detail.data!.signatures.map(item => <div key={item.id}><span className={item.is_active ? 'status-dot' : 'status-dot muted'} /><div><b>{new Date(item.created_at).toLocaleString()}</b><small>Ink {(item.quality_features.ink_ratio * 100).toFixed(1)}% · Blur {item.quality_features.blur_score.toFixed(0)}</small></div>{item.is_active && <button className="link-button danger" onClick={() => confirm('Deactivate this reference?') && deactivate.mutate(item.id)}>Deactivate</button>}</div>)}</div></Card></div><AdaptiveProfileCard personId={id} /></>
}

