import test from 'node:test';
import assert from 'node:assert/strict';

import {
  FACE_ENROLL_STAGE_DEFS,
  STAGE_STATES,
  VOICE_VERIFY_STAGE_DEFS,
  createInitialStages,
  extractBackendStages,
  getGuideClass,
  mergeStages,
} from './stages.js';

test('createInitialStages initializes all stages to NOT_STARTED', () => {
  const faceStages = createInitialStages(FACE_ENROLL_STAGE_DEFS);
  assert.equal(Object.keys(faceStages).length, 5);
  for (const stage of Object.values(faceStages)) {
    assert.equal(stage.state, STAGE_STATES.NOT_STARTED);
  }

  const voiceStages = createInitialStages(VOICE_VERIFY_STAGE_DEFS);
  assert.equal(Object.keys(voiceStages).length, 6);
  assert.equal(voiceStages.anti_spoofing.state, STAGE_STATES.NOT_STARTED);
});

test('mergeStages preserves PAD NOT_STARTED when only positioning/active challenge updates', () => {
  const initial = createInitialStages(FACE_ENROLL_STAGE_DEFS);
  const afterPos = mergeStages(initial, {
    positioning: { state: STAGE_STATES.PASSED, message: 'Centered' },
    active_challenge: { state: STAGE_STATES.IN_PROGRESS, message: 'Performing challenge' },
  });
  assert.equal(afterPos.positioning.state, STAGE_STATES.PASSED);
  assert.equal(afterPos.active_challenge.state, STAGE_STATES.IN_PROGRESS);
  assert.equal(afterPos.anti_spoofing.state, STAGE_STATES.NOT_STARTED);
  assert.equal(afterPos.identity_matching.state, STAGE_STATES.NOT_STARTED);
});

test('extractBackendStages reads stages from both top-level responses and HTTPException detail', () => {
  const okPayload = {
    stages: {
      anti_spoofing: { state: 'PASSED', message: 'Live' },
      identity_matching: { state: 'FAILED', message: 'Mismatch' },
    },
  };
  assert.equal(extractBackendStages(okPayload).identity_matching.state, 'FAILED');

  const errorPayload = {
    detail: {
      code: 'LIVENESS_REJECTED',
      stages: {
        anti_spoofing: { state: 'FAILED', message: 'Spoof rejected' },
        identity_matching: { state: 'NOT_STARTED', message: 'Blocked' },
      },
    },
  };
  assert.equal(extractBackendStages(errorPayload).anti_spoofing.state, 'FAILED');
  assert.equal(extractBackendStages(errorPayload).identity_matching.state, 'NOT_STARTED');
});

test('getGuideClass maps positioning status to visual circle classes', () => {
  assert.equal(getGuideClass(null), '');
  assert.equal(getGuideClass({ valid: true }), 'guide-ready');
  assert.equal(getGuideClass({ valid: false, code: 'NO_FACE_DETECTED' }), 'guide-error');
  assert.equal(getGuideClass({ valid: false, code: 'MULTIPLE_FACES_DETECTED' }), 'guide-error');
  assert.equal(getGuideClass({ valid: false, code: 'FACE_OUTSIDE_GUIDE' }), 'guide-warning');
  assert.equal(getGuideClass({ valid: false, error: true }), 'guide-error');
});
