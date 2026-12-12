import React, { useState } from 'react';
import { LogIn, AlertCircle, ShieldCheck } from 'lucide-react';
import { extractApiErrorMessage } from '../utils/api';

export default function LoginPage({ onLoginSuccess }) {
  const [userId, setUserId] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleLogin = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/auth/login', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId.trim(), password }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(extractApiErrorMessage(data, 'Login failed.'));
      onLoginSuccess?.({ ...data.user, csrf_token: data.csrf_token });
    } catch (loginError) {
      setError(loginError.message || 'Login failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: '440px', margin: '4rem auto' }} className="glass-card">
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1.25rem' }}>
        <ShieldCheck size={22} color="var(--primary)" />
        <h2>Account Login</h2>
      </div>
      <form onSubmit={handleLogin}>
        <div className="form-group">
          <label className="form-label">Subject ID</label>
          <input className="form-input" value={userId} onChange={(event) => setUserId(event.target.value)} required />
        </div>
        <div className="form-group">
          <label className="form-label">Password</label>
          <input
            className="form-input"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            minLength={12}
            required
            autoComplete="current-password"
          />
        </div>
        {error && (
          <div className="badge badge-danger" style={{ marginBottom: '1rem', display: 'flex', gap: '0.5rem' }}>
            <AlertCircle size={14} /> {error}
          </div>
        )}
        <button className="btn btn-primary" type="submit" disabled={loading} style={{ width: '100%' }}>
          <LogIn size={16} /> {loading ? 'Signing in...' : 'Sign In'}
        </button>
      </form>
    </div>
  );
}
