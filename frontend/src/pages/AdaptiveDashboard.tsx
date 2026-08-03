import { useQuery } from '@tanstack/react-query'
import {
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Card } from '../components'
import { api } from '../lib/api'

interface AdaptiveProfiles {
  profile_count: number
  ready_count: number
  global_threshold: number
  shadow_mode: boolean
  items: {
    person_uuid: string
    reference_count: number
    accept_threshold: number
    reject_threshold: number
    confidence_level: string
    personalization_weight: number
  }[]
}

interface Metrics {
  accuracy: number | null
  balanced_accuracy: number | null
  mcc: number | null
  far: number | null
  frr: number | null
  review_rate: number | null
  false_accepts: number
  false_rejects: number
}

interface Comparison {
  mode: string
  reviewed_sample_count: number
  disagreement_count: number
  disagreement_rate: number | null
  global: Metrics
  adaptive: Metrics
}

interface ProfileQuality {
  total: number
  by_confidence: Record<string, number>
  by_status: Record<string, number>
  outlier_references: number
  quality_warnings: number
}

export function AdaptiveDashboard() {
  const profiles = useQuery({
    queryKey: ['adaptive-thresholds'],
    queryFn: () => api<AdaptiveProfiles>('/dashboard/adaptive-thresholds'),
  })
  const comparison = useQuery({
    queryKey: ['threshold-comparison'],
    queryFn: () => api<Comparison>('/dashboard/threshold-comparison'),
  })
  const quality = useQuery({
    queryKey: ['profile-quality'],
    queryFn: () => api<ProfileQuality>('/dashboard/profile-quality'),
  })

  const global = comparison.data?.global
  const adaptive = comparison.data?.adaptive
  return (
    <section className="phase-two-dashboard">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Phase 2A · controlled experiment</p>
          <h2>Adaptive threshold shadow evaluation</h2>
        </div>
        <span className="drift-pill warning">
          {profiles.data?.shadow_mode ? 'Shadow mode' : 'Adaptive production'}
        </span>
      </div>
      <div className="dashboard-grid">
        <Card>
          <div className="card-heading">
            <div>
              <p className="eyebrow">Threshold distribution</p>
              <h2>Personalization versus evidence</h2>
            </div>
            <span>{profiles.data?.ready_count ?? 0} ready profiles</span>
          </div>
          <div className="chart">
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 10, right: 15, bottom: 10, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  dataKey="reference_count"
                  name="References"
                  type="number"
                  allowDecimals={false}
                />
                <YAxis dataKey="accept_threshold" name="Accept threshold" type="number" />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                <Legend />
                <ReferenceLine
                  y={profiles.data?.global_threshold}
                  stroke="#79776f"
                  strokeDasharray="5 5"
                  label="Global"
                />
                <Scatter
                  name="User adaptive"
                  data={profiles.data?.items ?? []}
                  fill="#b95131"
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <p className="eyebrow">Profile quality</p>
          <h2>Calibration confidence</h2>
          <div className="profile-metrics compact">
            <span>Total profiles<b>{quality.data?.total ?? 0}</b></span>
            <span>High confidence<b>{quality.data?.by_confidence.high ?? 0}</b></span>
            <span>Medium confidence<b>{quality.data?.by_confidence.medium ?? 0}</b></span>
            <span>Low confidence<b>{quality.data?.by_confidence.low ?? 0}</b></span>
            <span>Outlier warnings<b>{quality.data?.outlier_references ?? 0}</b></span>
            <span>Quality warnings<b>{quality.data?.quality_warnings ?? 0}</b></span>
          </div>
        </Card>
      </div>
      <Card>
        <div className="card-heading">
          <div>
            <p className="eyebrow">Reviewed evidence only</p>
            <h2>Global versus adaptive decisions</h2>
          </div>
          <span>
            {comparison.data?.disagreement_count ?? 0} disagreements ·{' '}
            {formatPercent(comparison.data?.disagreement_rate)}
          </span>
        </div>
        <div className="comparison-table table-wrap">
          <table>
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Accuracy</th>
                <th>Balanced accuracy</th>
                <th>MCC</th>
                <th>FAR</th>
                <th>FRR</th>
                <th>Review rate</th>
                <th>False accepts</th>
                <th>False rejects</th>
              </tr>
            </thead>
            <tbody>
              <MetricRow label="V1 + global" metrics={global} />
              <MetricRow label="V1 + adaptive" metrics={adaptive} />
            </tbody>
          </table>
        </div>
        <p className="denominator">
          Based on {comparison.data?.reviewed_sample_count ?? 0} approved live cases.
          Adaptive results remain non-production until FAR, FRR, and disagreement evidence
          pass the release gate.
        </p>
      </Card>
    </section>
  )
}

function MetricRow({ label, metrics }: { label: string; metrics?: Metrics }) {
  return (
    <tr>
      <td><b>{label}</b></td>
      <td>{formatPercent(metrics?.accuracy)}</td>
      <td>{formatPercent(metrics?.balanced_accuracy)}</td>
      <td>{formatNumber(metrics?.mcc)}</td>
      <td>{formatPercent(metrics?.far)}</td>
      <td>{formatPercent(metrics?.frr)}</td>
      <td>{formatPercent(metrics?.review_rate)}</td>
      <td>{metrics?.false_accepts ?? 0}</td>
      <td>{metrics?.false_rejects ?? 0}</td>
    </tr>
  )
}

function formatPercent(value: number | null | undefined) {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

function formatNumber(value: number | null | undefined) {
  return value == null ? '—' : value.toFixed(3)
}
