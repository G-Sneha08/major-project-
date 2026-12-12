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

export function extractApiErrorMessage(data, fallback = 'Request failed.') {
  const detail = data?.detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item && typeof item.msg === 'string') {
          const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : null;
          return field && field !== 'body' ? `${field}: ${item.msg}` : item.msg;
        }
        return null;
      })
      .filter(Boolean);
    if (messages.length > 0) {
      return messages.join(' ');
    }
  }
  if (detail && typeof detail === 'object' && typeof detail.message === 'string' && detail.message.trim()) {
    return detail.message;
  }
  if (typeof data?.message === 'string' && data.message.trim()) {
    return data.message;
  }
  return fallback;
}
