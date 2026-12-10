const CSRF_COOKIE_NAME = 'biometric_csrf';
const STATE_CHANGING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

export function readCookie(name, cookieHeader = typeof document !== 'undefined' ? document.cookie : '') {
  if (!cookieHeader) return '';
  const prefix = `${name}=`;
  for (const part of cookieHeader.split(';')) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return '';
}

export function getCsrfToken(currentUser = null, cookieHeader = undefined) {
  if (currentUser?.csrf_token) {
    return currentUser.csrf_token;
  }
  return readCookie(CSRF_COOKIE_NAME, cookieHeader);
}

export function buildAuthenticatedRequestInit(options = {}, currentUser = null, cookieHeader = undefined) {
  const method = (options.method || 'GET').toUpperCase();
  const headers = new Headers(options.headers || {});

  if (STATE_CHANGING_METHODS.has(method)) {
    const csrfToken = getCsrfToken(currentUser, cookieHeader);
    if (csrfToken && !headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', csrfToken);
    }
  }

  return {
    ...options,
    method,
    credentials: 'include',
    headers,
  };
}

export function apiFetch(url, options = {}, currentUser = null) {
  return fetch(url, buildAuthenticatedRequestInit(options, currentUser));
}
