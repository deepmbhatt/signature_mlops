import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { api, uploadForm } from '../lib/api'
import { Card, Notice, PageHeader } from '../components'

export function Batch() {
  const [file, setFile] = useState<File | null>(null)
  const upload = useMutation({ mutationFn: () => api<{ accepted: number; rejected: number; errors: { line: string; file_path: string; message: string }[] }>('/enrollment/batches', { method: 'POST', body: uploadForm(file!) }) })
  return <><PageHeader eyebrow="Idempotent import" title="Batch enrollment" /><div className="two-column"><Card><h2>Upload enrollment ZIP</h2><p>Include <code>manifest.csv</code> and referenced images. Existing person IDs are required.</p><label className="dropzone"><input type="file" accept=".zip,application/zip" onChange={event => setFile(event.target.files?.[0] ?? null)} /><b>{file?.name ?? 'Choose a ZIP archive'}</b><span>Maximum 50 MB · 500 entries</span></label><button className="button primary" disabled={!file || upload.isPending} onClick={() => upload.mutate()}>{upload.isPending ? 'Validating archive…' : 'Start import'}</button>{upload.error && <Notice tone="danger">{upload.error.message}</Notice>}</Card><Card><h2>Validation report</h2>{upload.data ? <><div className="mini-stats"><span>Accepted <b>{upload.data.accepted}</b></span><span>Rejected <b>{upload.data.rejected}</b></span></div>{upload.data.errors.map(error => <Notice key={`${error.line}-${error.file_path}`} tone="danger">Line {error.line}: {error.file_path} — {error.message}</Notice>)}</> : <div className="empty">Import results will appear here.</div>}</Card></div></>
}

