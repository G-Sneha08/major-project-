export const STAGE_STATES = {
  NOT_STARTED: 'NOT_STARTED',
  IN_PROGRESS: 'IN_PROGRESS',
  PASSED: 'PASSED',
  FAILED: 'FAILED',
  ERROR: 'ERROR',
};

export const FACE_ENROLL_STAGE_DEFS = [
  { key: 'positioning', label: '1. Face Positioning' },
  { key: 'active_challenge', label: '2. Active Liveness Challenge' },
  { key: 'anti_spoofing', label: '3. Passive Anti-Spoofing' },
  { key: 'identity_matching', label: '4. Face Identity Extraction' },
  { key: 'final_result', label: '5. Final Result (Enrollment)' },
];

export const FACE_VERIFY_STAGE_DEFS = [
  { key: 'positioning', label: '1. Face Positioning' },
  { key: 'active_challenge', label: '2. Active Liveness Challenge' },
  { key: 'anti_spoofing', label: '3. Passive Anti-Spoofing' },
  { key: 'identity_matching', label: '4. Face Identity Matching' },
  { key: 'final_result', label: '5. Final Result' },
];

export const VOICE_ENROLL_STAGE_DEFS = [
  { key: 'challenge_capture', label: '1. Challenge Capture' },
  { key: 'audio_quality', label: '2. Audio Quality' },
  { key: 'anti_spoofing', label: '3. Anti-Spoofing' },
  { key: 'identity_matching', label: '4. Voice Identity Extraction' },
  { key: 'challenge_verification', label: '5. Spoken Phrase Verification' },
  { key: 'final_result', label: '6. Final Result (Enrollment)' },
];

export const VOICE_VERIFY_STAGE_DEFS = [
  { key: 'challenge_capture', label: '1. Challenge Capture' },
  { key: 'audio_quality', label: '2. Audio Quality' },
  { key: 'anti_spoofing', label: '3. Anti-Spoofing' },
  { key: 'identity_matching', label: '4. Voice Identity Matching' },
  { key: 'challenge_verification', label: '5. Spoken Phrase Verification' },
  { key: 'final_result', label: '6. Final Result' },
];

export function createInitialStages(defs) {
  const result = {};
  for (const { key } of defs) {
    result[key] = { state: STAGE_STATES.NOT_STARTED, message: 'Pending' };
  }
  return result;
}

export function mergeStages(currentStages, updates) {
  if (!updates || typeof updates !== 'object') return currentStages;
  const next = { ...currentStages };
  for (const [key, value] of Object.entries(updates)) {
    if (value && typeof value === 'object' && value.state) {
      next[key] = {
        state: value.state,
        message: value.message || '',
      };
    }
  }
  return next;
}

export function extractBackendStages(payload) {
  if (!payload || typeof payload !== 'object') return null;
  if (payload.stages && typeof payload.stages === 'object') return payload.stages;
  if (payload.detail && typeof payload.detail === 'object' && payload.detail.stages) {
    return payload.detail.stages;
  }
  return null;
}

export function getGuideClass(positionStatus) {
  if (!positionStatus) return '';
  if (positionStatus.error) return 'guide-error';
  if (positionStatus.valid) return 'guide-ready';
  if (positionStatus.code === 'NO_FACE_DETECTED' || positionStatus.code === 'MULTIPLE_FACES_DETECTED') {
    return 'guide-error';
  }
  return 'guide-warning';
}
