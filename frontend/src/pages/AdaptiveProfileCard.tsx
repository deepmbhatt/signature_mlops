import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../lib/api'
import type { Variability, VerificationProfile } from '../types'
import { Card, Notice, Spinner } from '../components'

export function AdaptiveProfileCard({ personId }: { personId: string }) {
  const client = useQueryClient()
  const variability = useQuery({
    queryKey: ['variability', personId],
    queryFn: () => api<Variability>(`/persons/${personId}/variability`),
  })
  const recalculate = useMutation({
    mutationFn: () =>
      api<VerificationProfile>(
        `/persons/${personId}/verification-profile/recalculate`,
        { method: 'POST' },
      ),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['variability', personId] })
      client.invalidateQueries({ queryKey: ['person', personId] })
    },
  })

  if (variability.isLoading) return <Card><Spinner /></Card>
  const data = variability.data
  const profile = data?.profile

  return (
    <Card className="adaptive-profile-card">
      <div className="card-heading">
        <div>
          <p className="eyebrow">Phase 2 · Model V1 shadow mode</p>
          <h2>Signature variability</h2>
        </div>
        <button
          className="button ghost"
          disabled={recalculate.isPending}
          onClick={() => recalculate.mutate()}
        >
          {recalculate.isPending ? 'Recalculating…' : 'Recalculate profile'}
        </button>
      </div>
      {recalculate.error && <Notice tone="danger">{recalculate.error.message}</Notice>}
      {!profile ? (
        <div className="empty">
          No profile exists yet. Enroll a valid reference, then recalculate.
        </div>
      ) : (
        <>
          <div className="profile-metrics">
            <span>Active references<b>{profile.reference_count}</b></span>
            <span>Variability<b className="capitalize">{data?.variability_level}</b></span>
            <span>Confidence<b className="capitalize">{profile.confidence_level}</b></span>
            <span>Accept threshold<b>{profile.accept_threshold.toFixed(4)}</b></span>
            <span>Reject threshold<b>{profile.reject_threshold.toFixed(4)}</b></span>
            <span>Global accept<b>{profile.global_threshold.toFixed(4)}</b></span>
            <span>Personalization<b>{Math.round(profile.personalization_weight * 100)}%</b></span>
            <span>Profile version<b>v{profile.profile_version}</b></span>
          </div>
          <p className="denominator">
            Generated {new Date(profile.created_at).toLocaleString()} using{' '}
            {profile.pair_count} genuine pairs. Threshold method:{' '}
            {profile.threshold_method.replaceAll('_', ' ')}.
          </p>
          {profile.status !== 'ready' && (
            <Notice>
              More approved references are needed; verification uses the validated global
              threshold.
            </Notice>
          )}
          {(data?.outlier_count ?? 0) > 0 && (
            <Notice tone="danger">
              {data?.outlier_count} possible statistical outlier reference(s) require
              administrator review. They were not automatically deleted.
            </Notice>
          )}
        </>
      )}
    </Card>
  )
}
