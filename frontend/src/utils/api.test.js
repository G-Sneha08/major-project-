import test from 'node:test';
import assert from 'node:assert/strict';

import {
  apiFetch,
  buildAuthenticatedRequestInit,
  extractApiErrorMessage,
  getCsrfToken,
  readCookie,
} from './api.js';

test('readCookie extracts named cookie value cleanly', () => {
  const cookieHeader = 'foo=bar; biometric_csrf=csrf%2Dtoken%2B123; other=baz';
  assert.equal(readCookie('biometric_csrf', cookieHeader), 'csrf-token+123');
  assert.equal(readCookie('missing', cookieHeader), '');
});

test('getCsrfToken prefers currentUser.csrf_token and falls back to cookie', () => {
  assert.equal(
    getCsrfToken({ csrf_token: 'from-user' }, 'biometric_csrf=from-cookie'),
    'from-user',
  );
  assert.equal(
    getCsrfToken(null, 'biometric_csrf=from-cookie'),
    'from-cookie',
  );
});

test('buildAuthenticatedRequestInit always sets credentials=include and attaches X-CSRF-Token on POST', () => {
  const postInit = buildAuthenticatedRequestInit(
    { method: 'post', body: 'payload' },
    { user_id: 'alice', csrf_token: 'secret-csrf' },
  );
  assert.equal(postInit.credentials, 'include');
  assert.equal(postInit.method, 'POST');
  assert.equal(postInit.headers.get('X-CSRF-Token'), 'secret-csrf');

  const getInit = buildAuthenticatedRequestInit(
    { method: 'GET' },
    { user_id: 'alice', csrf_token: 'secret-csrf' },
  );
  assert.equal(getInit.credentials, 'include');
  assert.equal(getInit.headers.has('X-CSRF-Token'), false);
});

test('buildAuthenticatedRequestInit preserves existing headers and FormData compatibility', () => {
  const formData = new FormData();
  formData.append('challenge_id', 'ch-1');
  const postForm = buildAuthenticatedRequestInit(
    { method: 'POST', body: formData },
    { csrf_token: 'token-abc' },
  );
  assert.equal(postForm.headers.get('X-CSRF-Token'), 'token-abc');
  assert.equal(postForm.headers.has('Content-Type'), false);

  const customHeader = buildAuthenticatedRequestInit(
    { method: 'POST', headers: { 'X-CSRF-Token': 'explicit-token' } },
    { csrf_token: 'ignored-token' },
  );
  assert.equal(customHeader.headers.get('X-CSRF-Token'), 'explicit-token');
});

test('apiFetch delegates to fetch with credentials and CSRF header', async () => {
  const originalFetch = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return { ok: true, status: 200 };
  };
  try {
    await apiFetch('/api/v1/face/enroll', { method: 'POST' }, { csrf_token: 'csrf-999' });
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, '/api/v1/face/enroll');
    assert.equal(calls[0].init.credentials, 'include');
    assert.equal(calls[0].init.headers.get('X-CSRF-Token'), 'csrf-999');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('extractApiErrorMessage handles strings, Pydantic 422 arrays, objects, and fallbacks', () => {
  assert.equal(
    extractApiErrorMessage({ detail: 'Invalid account credentials.' }, 'Fallback'),
    'Invalid account credentials.',
  );
  assert.equal(
    extractApiErrorMessage(
      { detail: [{ loc: ['body', 'password'], msg: 'String should have at least 12 characters' }] },
      'Fallback',
    ),
    'password: String should have at least 12 characters',
  );
  assert.equal(
    extractApiErrorMessage({ detail: { message: 'Nested error detail.' } }, 'Fallback'),
    'Nested error detail.',
  );
  assert.equal(extractApiErrorMessage(null, 'Fallback'), 'Fallback');
});
