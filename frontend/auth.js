/**
 * ResearchLens — Custom Authentication Layer
 *
 * Talks to our own /api/v1/auth/register and /api/v1/auth/login endpoints.
 * Stores the JWT in localStorage under 'rl_token'.
 * Exposes window.ResearchLensAuth for use by app.js.
 */

(function () {
  const TOKEN_KEY    = 'rl_token';
  const USER_KEY     = 'rl_user';
  const BASE_URL     = window.location.origin;

  // -------------------------------------------------------------------------
  // Session helpers
  // -------------------------------------------------------------------------
  function _saveSession(data) {
    localStorage.setItem(TOKEN_KEY, data.access_token);
    localStorage.setItem(USER_KEY, JSON.stringify({
      id:    data.user_id,
      name:  data.name,
      email: data.email,
    }));
  }

  function _clearSession() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  }

  function _getUser() {
    try {
      return JSON.parse(localStorage.getItem(USER_KEY) || 'null');
    } catch {
      return null;
    }
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  function isSignedIn() {
    return !!localStorage.getItem(TOKEN_KEY) && !!_getUser();
  }

  async function getToken() {
    return localStorage.getItem(TOKEN_KEY);
  }

  function getUserId()      { return _getUser()?.id    || null; }
  function getDisplayName() { return _getUser()?.name  || 'User'; }
  function getAvatarUrl()   { return null; }
  function getInitials() {
    const name = getDisplayName();
    const parts = name.trim().split(/\s+/);
    if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
    return name.slice(0, 2).toUpperCase() || '?';
  }

  /**
   * register({ name, email, password })
   * Returns { ok: true } or { ok: false, error: '...' }
   */
  async function register({ name, email, password }) {
    try {
      const res = await fetch(`${BASE_URL}/api/v1/auth/register`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ name, email, password }),
      });
      const data = await res.json();
      if (!res.ok) return { ok: false, error: data.detail || 'Registration failed.' };
      _saveSession(data);
      return { ok: true };
    } catch (err) {
      return { ok: false, error: 'Network error. Is the server running?' };
    }
  }

  /**
   * login({ email, password })
   * Returns { ok: true } or { ok: false, error: '...' }
   */
  async function login({ email, password }) {
    try {
      const res = await fetch(`${BASE_URL}/api/v1/auth/login`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ email, password }),
      });
      const data = await res.json();
      if (!res.ok) return { ok: false, error: data.detail || 'Login failed.' };
      _saveSession(data);
      return { ok: true };
    } catch (err) {
      return { ok: false, error: 'Network error. Is the server running?' };
    }
  }

  function signOut() {
    _clearSession();
    window.location.reload();
  }

  window.ResearchLensAuth = {
    isSignedIn,
    getToken,
    getUserId,
    getDisplayName,
    getAvatarUrl,
    getInitials,
    register,
    login,
    signOut,
  };
})();
