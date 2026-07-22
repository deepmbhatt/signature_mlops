export type Decision = 'likely_match' | 'review_required' | 'no_match' | 'invalid_input'

export interface Person {
  id: string
  person_id: string
  display_name: string
  active_reference_count: number
  created_at: string
}

export interface Verification {
  id: string
  person_uuid: string
  decision: Decision
  similarity_score: number | null
  raw_distance: number | null
  accept_threshold: number
  reject_threshold: number
  reference_count: number
  quality_status: string
  quality_features: { reason_codes?: string[]; warnings?: string[] }
  inference_time_ms: number
  total_request_time_ms: number
  model_version: string
  created_at: string
}

export interface Feedback {
  id: string
  verification_id: string
  correctness: 'correct' | 'incorrect' | 'unsure'
  actual_label: 'genuine' | 'forged' | 'unknown'
  notes?: string
  review_status: 'pending' | 'approved' | 'rejected'
}

