import React from 'react';
import { AlertTriangle, CheckCircle2, Circle, Loader2, XCircle } from 'lucide-react';
import { STAGE_STATES } from '../utils/stages';

function getBadgeClass(state) {
  switch (state) {
    case STAGE_STATES.PASSED:
      return 'badge-success';
    case STAGE_STATES.FAILED:
      return 'badge-danger';
    case STAGE_STATES.ERROR:
      return 'badge-warning';
    case STAGE_STATES.IN_PROGRESS:
      return 'badge-info';
    default:
      return '';
  }
}

function StageIcon({ state }) {
  switch (state) {
    case STAGE_STATES.PASSED:
      return <CheckCircle2 size={16} color="#34d399" />;
    case STAGE_STATES.FAILED:
      return <XCircle size={16} color="#fb7185" />;
    case STAGE_STATES.ERROR:
      return <AlertTriangle size={16} color="#fbbf24" />;
    case STAGE_STATES.IN_PROGRESS:
      return <Loader2 size={16} color="#22d3ee" className="pulse-indicator" />;
    default:
      return <Circle size={15} color="#64748b" />;
  }
}

export default function VerificationStages({ title = 'Verification Pipeline Stages', definitions, stages }) {
  return (
    <div className="glass-card" style={{ padding: '1.1rem 1.25rem' }}>
      <h4 style={{ fontSize: '0.92rem', fontWeight: 700, marginBottom: '0.75rem', color: '#fff' }}>
        {title}
      </h4>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
        {definitions.map(({ key, label }) => {
          const stage = stages?.[key] || { state: STAGE_STATES.NOT_STARTED, message: 'Pending' };
          const badgeClass = getBadgeClass(stage.state);
          return (
            <div
              key={key}
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                justifyContent: 'space-between',
                gap: '0.75rem',
                padding: '0.55rem 0.7rem',
                borderRadius: 'var(--radius-sm)',
                backgroundColor: 'rgba(255, 255, 255, 0.025)',
                border: '1px solid rgba(255, 255, 255, 0.06)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.55rem', minWidth: 0 }}>
                <div style={{ marginTop: '0.15rem', flexShrink: 0 }}>
                  <StageIcon state={stage.state} />
                </div>
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: '0.82rem', fontWeight: 600, color: '#f8fafc' }}>{label}</div>
                  {stage.message && (
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', wordBreak: 'break-word' }}>
                      {stage.message}
                    </div>
                  )}
                </div>
              </div>
              <span
                className={`badge ${badgeClass}`}
                style={{
                  flexShrink: 0,
                  fontSize: '0.68rem',
                  ...(badgeClass ? {} : { background: 'rgba(100,116,139,0.16)', color: '#94a3b8', border: '1px solid rgba(100,116,139,0.3)' }),
                }}
              >
                {stage.state}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
