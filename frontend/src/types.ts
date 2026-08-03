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
  normalized_distance: number | null
  profile_version: number | null
  threshold_source: string
  personalization_weight: number
  profile_confidence: string
  profile_reference_count: number
  global_threshold_decision: Decision | null
  adaptive_threshold_decision: Decision | null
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


export interface ProfileReference {
  signature_sample_id: string
  quality_status: 'valid' | 'quality_warning' | 'inactive'
  outlier_status: 'inlier' | 'statistical_outlier'
}

export interface VerificationProfile {
  id: string
  person_uuid: string
  model_version: string
  profile_version: number
  reference_count: number
  pair_count: number
  genuine_distance_median: number
  genuine_distance_mad: number
  genuine_distance_mean: number
  genuine_distance_std: number
  accept_threshold: number
  reject_threshold: number
  personal_threshold: number
  global_threshold: number
  personalization_weight: number
  confidence_level: 'fallback' | 'low' | 'medium' | 'high'
  threshold_method: string
  status: 'ready' | 'insufficient_references' | 'invalid_model'
  references: ProfileReference[]
  created_at: string
}

export interface Variability {
  status: string
  variability_level: 'unknown' | 'low' | 'medium' | 'high'
  outlier_count: number
  profile: VerificationProfile | null
}
