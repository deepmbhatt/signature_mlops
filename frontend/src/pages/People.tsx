import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api } from '../lib/api'
import { Card, Notice, PageHeader, Spinner } from '../components'
import type { Person } from '../types'

export function People() {
  const client = useQueryClient()
  const [open, setOpen] = useState(false)
  const [externalId, setExternalId] = useState('')
  const [name, setName] = useState('')
  const people = useQuery({ queryKey: ['people'], queryFn: () => api<{ items: Person[] }>('/persons') })
  const create = useMutation({ mutationFn: () => api<Person>('/persons', { method: 'POST', body: JSON.stringify({ person_id: externalId, display_name: name }) }), onSuccess: () => { client.invalidateQueries({ queryKey: ['people'] }); setOpen(false); setExternalId(''); setName('') } })
  function submit(event: FormEvent) { event.preventDefault(); create.mutate() }
  return <><PageHeader eyebrow="Enrollment registry" title="People" action={<button className="button primary" onClick={() => setOpen(!open)}>Add person</button>} />
    {open && <Card><form className="inline-form" onSubmit={submit}><label>Person ID<input value={externalId} onChange={event => setExternalId(event.target.value)} pattern="[A-Za-z0-9._\\-]+" required placeholder="P001" /></label><label>Display name<input value={name} onChange={event => setName(event.target.value)} required placeholder="Person One" /></label><button className="button primary">Create</button></form>{create.error && <Notice tone="danger">{create.error.message}</Notice>}</Card>}
    {people.isLoading ? <Spinner /> : <Card><div className="table-wrap"><table><thead><tr><th>Person ID</th><th>Name</th><th>Active references</th><th>Enrolled</th><th /></tr></thead><tbody>{people.data?.items.map(person => <tr key={person.id}><td><code>{person.person_id}</code></td><td>{person.display_name}</td><td>{person.active_reference_count}</td><td>{new Date(person.created_at).toLocaleDateString()}</td><td><Link to={`/people/${person.id}`}>Open →</Link></td></tr>)}</tbody></table></div>{!people.data?.items.length && <div className="empty">No people enrolled yet.</div>}</Card>}</>
}

