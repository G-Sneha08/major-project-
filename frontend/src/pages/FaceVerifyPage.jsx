import React, { useCallback, useState, useEffect } from 'react';
import { CheckCircle2, XCircle, AlertTriangle, Camera, Upload, ScanFace, RefreshCw, KeyRound, LogIn } from 'lucide-react';
import LivenessCameraCapture from '../components/LivenessCameraCapture';
import VerificationStages from '../components/VerificationStages';
import { apiFetch } from '../utils/api';
import {
  FACE_VERIFY_STAGE_DEFS,
  STAGE_STATES,
  createInitialStages,
  extractBackendStages,
  mergeStages,
} from '../utils/stages';

export default function FaceVerifyPage({ currentUser, onRequireLogin }) {
  const authenticatedUserId = currentUser?.user_id || '';
  const [captureMode, setCaptureMode] = useState('camera');
  const [capturedFrames, setCapturedFrames] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [challenge, setChallenge] = useState(null);
  const [challengeLoading, setChallengeLoading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [verifyResult, setVerifyResult] = useState(null);
  const [error, setError] = useState(null);
  const [stages, setStages] = useState(() => createInitialStages(FACE_VERIFY_STAGE_DEFS));

  const requiredFrames = challenge?.required_frames || 12;

  const refreshChallenge = useCallback(async ({ preserveStages = false } = {}) => {
    if (!currentUser) {
      setChallenge(null);
      return;
    }
    setChallengeLoading(true);
    try {
      const response = await apiFetch('/api/v1/face/challenge?purpose=verification', {}, currentUser);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : data?.detail?.message || 'Could not generate active challenge.');
      }
      setChallenge(data);
      setCapturedFrames([]);
      if (!preserveStages) {
        setStages(mergeStages(createInitialStages(FACE_VERIFY_STAGE_DEFS), {
          active_challenge: { state: STAGE_STATES.NOT_STARTED, message: data.instructions },
        }));
      }
    } catch (challengeError) {
      setChallenge(null);
      setError(challengeError.message || 'Could not fetch active face challenge.');
    } finally {
      setChallengeLoading(false);
    }
  }, [currentUser]);

  useEffect(() => {
    setVerifyResult(null);
    setError(null);
    setStages(createInitialStages(FACE_VERIFY_STAGE_DEFS));
    refreshChallenge();
  }, [authenticatedUserId, refreshChallenge]);

  const handlePositionUpdate = useCallback((pos) => {
    if (!pos) {
      setStages(createInitialStages(FACE_VERIFY_STAGE_DEFS));
      return;
    }
    setStages((prev) => {
      if (pos.stages) {
        return mergeStages(createInitialStages(FACE_VERIFY_STAGE_DEFS), pos.stages);
      }
      if (pos.error) {
        return mergeStages(prev, {
          positioning: { state: STAGE_STATES.ERROR, message: pos.message },
          active_challenge: { state: STAGE_STATES.NOT_STARTED, message: 'Pending positioning check.' },
        });
      }
      return prev;
    });
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      const supportedVideo = /\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(file.name);
      if (!supportedVideo || (file.type && !file.type.startsWith('video/'))) {
        setSelectedFile(null);
        setError('A video with at least ten decodable frames is required. Still images cannot pass liveness verification.');
        setStages(mergeStages(createInitialStages(FACE_VERIFY_STAGE_DEFS), {
          positioning: { state: STAGE_STATES.FAILED, message: 'Unsupported media type. Upload a video file.' },
          final_result: { state: STAGE_STATES.FAILED, message: 'Invalid verification media.' },
        }));
        e.target.value = '';
        return;
      }
      if (file.size > 24 * 1024 * 1024) {
        setSelectedFile(null);
        setError('The video exceeds the 24 MiB upload limit.');
        setStages(mergeStages(createInitialStages(FACE_VERIFY_STAGE_DEFS), {
          positioning: { state: STAGE_STATES.FAILED, message: 'Video exceeds 24 MiB limit.' },
          final_result: { state: STAGE_STATES.FAILED, message: 'Video too large.' },
        }));
        e.target.value = '';
        return;
      }
      setSelectedFile(file);
      setCapturedFrames([]);
      setError(null);
      setVerifyResult(null);
      setStages(mergeStages(createInitialStages(FACE_VERIFY_STAGE_DEFS), {
        positioning: { state: STAGE_STATES.NOT_STARTED, message: `Selected video ${file.name}; awaiting server validation.` },
      }));
    }
  };

  const handleVerify = async () => {
    if (!currentUser) {
      setError("Please sign in before verifying face biometrics.");
      return;
    }
    if (!challenge?.challenge_id) {
      setError("Fetch a fresh active challenge before verifying.");
      return;
    }
    if (captureMode === 'camera' && capturedFrames.length < requiredFrames) {
      setError(`Capture all ${requiredFrames} live challenge frames before verifying.`);
      return;
    }
    if (captureMode === 'upload' && !selectedFile) {
      setError('Select a video with at least ten decodable frames.');
      return;
    }

    setLoading(true);
    setError(null);
    setVerifyResult(null);
    setStages((prev) => mergeStages(prev, {
      positioning: captureMode === 'upload'
        ? { state: STAGE_STATES.IN_PROGRESS, message: 'Checking single face in uploaded video…' }
        : prev.positioning,
      active_challenge: { state: STAGE_STATES.IN_PROGRESS, message: 'Validating blink / head movement sequence…' },
      anti_spoofing: { state: STAGE_STATES.NOT_STARTED, message: 'Waiting for active challenge to pass.' },
      identity_matching: { state: STAGE_STATES.NOT_STARTED, message: 'Waiting for passive anti-spoofing to pass.' },
      final_result: { state: STAGE_STATES.IN_PROGRESS, message: 'Evaluating verification…' },
    }));

    try {
      let res;
      if (selectedFile && captureMode === 'upload') {
        const formData = new FormData();
        formData.append('challenge_id', challenge.challenge_id);
        formData.append('file', selectedFile);
        res = await apiFetch('/api/v1/face/verify', {
          method: 'POST',
          body: formData
        }, currentUser);
      } else if (capturedFrames.length >= requiredFrames) {
        const formData = new FormData();
        formData.append('challenge_id', challenge.challenge_id);
        capturedFrames.forEach((dataUrl, index) => {
          const [header, encoded] = dataUrl.split(',', 2);
          const mimeType = header.match(/^data:(.*?);base64$/)?.[1] || 'image/jpeg';
          const binary = atob(encoded);
          const bytes = Uint8Array.from(binary, character => character.charCodeAt(0));
          formData.append('liveness_frames', new Blob([bytes], { type: mimeType }), `frame-${index + 1}.jpg`);
        });
        res = await apiFetch('/api/v1/face/verify', { method: 'POST', body: formData }, currentUser);
      } else {
        throw new Error(`Capture ${requiredFrames} webcam frames or upload a video for liveness verification.`);
      }

      const data = await res.json();
      const backendStages = extractBackendStages(data);
      if (backendStages) {
        setStages((prev) => mergeStages(prev, backendStages));
      }
      if (!res.ok) {
        const detail = data.detail;
        const message = typeof detail === 'string' ? detail : detail?.message || 'Face verification failed.';
        const padInfo = detail?.pad_comparison
          ? ` [ROSE-Youtu: ${detail.pad_comparison.rose_youtu?.is_live ? 'LIVE' : 'SPOOF'} | MiniFASNetV2: ${detail.pad_comparison.minifasnet_v2?.is_live ? 'LIVE' : 'SPOOF'}]`
          : '';
        if (!backendStages) {
          setStages((prev) => mergeStages(prev, {
            anti_spoofing: { state: res.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message },
            identity_matching: { state: STAGE_STATES.NOT_STARTED, message: 'Blocked before identity matching.' },
            final_result: { state: res.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message },
          }));
        }
        throw new Error(`${message}${padInfo}`);
      }
      if (data.liveness_status !== 'PASS') {
        throw new Error('The server did not confirm face liveness; identity verification was not accepted.');
      }

      setVerifyResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      refreshChallenge({ preserveStages: true });
    }
  };

  return (
    <div style={{ maxWidth: '1150px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      <div>
        <div className="badge badge-info" style={{ marginBottom: '0.5rem' }}>Module 1: Biometric Verification</div>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 800 }}>Face Identity Verification</h2>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', maxWidth: '750px' }}>
          ROSE-Youtu liveness runs server-side before ArcFace identity matching. Capture five webcam frames
          or provide a video; still-image verification is not accepted.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr minmax(360px, 440px)', gap: '1.75rem', alignItems: 'start' }}>
        {/* Left Column: Probe Input */}
        <div className="glass-card">
          <div className="form-group">
            <label className="form-label">Authenticated Account</label>
            {currentUser ? (
              <input
                type="text"
                className="form-input"
                value={`${authenticatedUserId} (${currentUser.full_name})`}
                readOnly
                disabled
              />
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem', padding: '0.75rem 1rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(245, 158, 11, 0.12)', border: '1px solid rgba(245, 158, 11, 0.3)', color: '#fbbf24', fontSize: '0.85rem' }}>
                <span>Sign in to verify against your enrolled face template.</span>
                {onRequireLogin && (
                  <button type="button" className="btn btn-primary" onClick={onRequireLogin} style={{ padding: '0.35rem 0.75rem' }}>
                    <LogIn size={14} /> Sign In
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Mode Switcher */}
          <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '0.75rem' }}>
            <button
              type="button"
              className={`btn ${captureMode === 'camera' ? 'btn-primary' : 'btn-secondary'}`}
              style={{ fontSize: '0.82rem', padding: '0.45rem 0.85rem' }}
              onClick={() => {
                setCaptureMode('camera');
                setSelectedFile(null);
                setError(null);
                setStages(createInitialStages(FACE_VERIFY_STAGE_DEFS));
              }}
            >
              <Camera size={15} /> Five Live Frames
            </button>
            <button
              type="button"
              className={`btn ${captureMode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
              style={{ fontSize: '0.82rem', padding: '0.45rem 0.85rem' }}
              onClick={() => {
                setCaptureMode('upload');
                setCapturedFrames([]);
                setError(null);
                setStages(createInitialStages(FACE_VERIFY_STAGE_DEFS));
              }}
            >
              <Upload size={15} /> Upload Video
            </button>
          </div>

          {/* Capture Inputs */}
          {currentUser && (
            <div style={{
              marginBottom: '1rem',
              padding: '0.85rem 1rem',
              borderRadius: 'var(--radius-sm)',
              backgroundColor: 'rgba(6, 182, 212, 0.1)',
              border: '1px solid rgba(6, 182, 212, 0.28)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '0.75rem',
            }}>
              <div>
                <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--cyan)', fontWeight: 700 }}>
                  Randomized Active Face Challenge
                </div>
                <div style={{ fontSize: '0.86rem', color: '#fff', fontWeight: 600, marginTop: '0.15rem' }}>
                  {challengeLoading
                    ? 'Issuing fresh challenge…'
                    : challenge?.instructions || 'Click New Challenge to fetch active instructions.'}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                style={{ padding: '0.4rem 0.65rem', fontSize: '0.76rem', flexShrink: 0 }}
                onClick={() => refreshChallenge()}
                disabled={challengeLoading || loading}
              >
                <RefreshCw size={14} /> New
              </button>
            </div>
          )}

          {captureMode === 'camera' && (
            <div>
              <LivenessCameraCapture
                capturedFrames={capturedFrames}
                setCapturedFrames={setCapturedFrames}
                currentUser={currentUser}
                challenge={challenge}
                requiredFrames={requiredFrames}
                onPositionUpdate={handlePositionUpdate}
                onCaptureStarted={() => {
                  setVerifyResult(null);
                  setError(null);
                  setStages((prev) => mergeStages(prev, {
                    active_challenge: { state: STAGE_STATES.IN_PROGRESS, message: `Capturing ${requiredFrames} frames for active challenge…` },
                  }));
                }}
              />
            </div>
          )}

          {captureMode === 'upload' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div style={{
                border: '2px dashed rgba(255,255,255,0.15)',
                borderRadius: 'var(--radius-md)',
                padding: '2rem',
                textAlign: 'center',
                cursor: 'pointer',
                backgroundColor: 'rgba(255, 255, 255, 0.02)'
              }}>
                <input
                  type="file"
                  accept="video/mp4,video/avi,video/quicktime,video/webm,video/x-matroska,.m4v"
                  onChange={handleFileChange}
                  style={{ display: 'none' }}
                  id="probe-file-input"
                />
                <label htmlFor="probe-file-input" style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.5rem' }}>
                  <Upload size={32} color="var(--primary)" />
                  <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>Click to select a liveness video</span>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Supports MP4, AVI, MOV, MKV, WebM (max 24 MiB)</span>
                </label>
              </div>

              {selectedFile && (
                <div style={{ fontSize: '0.85rem', color: 'var(--cyan)' }}>
                  Selected video: <strong>{selectedFile.name}</strong> ({(selectedFile.size / 1024).toFixed(1)} KB)
                </div>
              )}
            </div>
          )}

          <div style={{ marginTop: '1.25rem' }}>
            <button
              className="btn btn-primary"
              style={{ width: '100%', padding: '0.75rem' }}
              onClick={handleVerify}
              disabled={!currentUser || loading || !challenge?.challenge_id || (captureMode === 'camera' ? capturedFrames.length < requiredFrames : !selectedFile)}
            >
              <ScanFace size={18} />
              {loading ? 'Checking Active Challenge, Passive PAD, then Identity...' : 'Verify Face Liveness & Identity'}
            </button>
          </div>

          {error && (
            <div style={{
              marginTop: '1rem',
              padding: '0.75rem 1rem',
              borderRadius: 'var(--radius-sm)',
              backgroundColor: 'rgba(244, 63, 94, 0.15)',
              border: '1px solid rgba(244, 63, 94, 0.3)',
              color: '#fb7185',
              fontSize: '0.85rem',
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem'
            }}>
              <XCircle size={16} />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Column: Verification Stages & Result Dashboard */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <VerificationStages
            title="Face Verification Stages"
            definitions={FACE_VERIFY_STAGE_DEFS}
            stages={stages}
          />
          {verifyResult ? (
            <div className="glass-card" style={{
              borderColor: verifyResult.decision === 'ACCEPT'
                ? 'rgba(16, 185, 129, 0.5)'
                : verifyResult.decision === 'STEP_UP'
                ? 'rgba(245, 158, 11, 0.5)'
                : 'rgba(244, 63, 94, 0.5)'
            }}>
              {/* Decision Header */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                  {verifyResult.decision === 'ACCEPT' && <CheckCircle2 size={32} color="#34d399" />}
                  {verifyResult.decision === 'STEP_UP' && <AlertTriangle size={32} color="#fbbf24" />}
                  {verifyResult.decision === 'REJECT' && <XCircle size={32} color="#fb7185" />}
                  <div>
                    <h3 style={{ fontSize: '1.3rem', fontWeight: 800 }}>
                      {verifyResult.decision === 'ACCEPT' && 'Identity Verified (ACCEPT)'}
                      {verifyResult.decision === 'STEP_UP' && 'Inconclusive (STEP-UP)'}
                      {verifyResult.decision === 'REJECT' && 'Identity Rejected (REJECT)'}
                    </h3>
                    <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      {verifyResult.message}
                    </span>
                  </div>
                </div>
              </div>

              {/* Similarity Score Meter */}
              <div style={{ marginBottom: '1.25rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.25rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Cosine Similarity:</span>
                  <span style={{ fontWeight: 700, fontSize: '1.1rem', color: verifyResult.decision === 'ACCEPT' ? '#34d399' : '#fb7185' }}>
                    {verifyResult.similarity_score.toFixed(4)}
                  </span>
                </div>

                <div className="score-meter">
                  <div
                    className="score-fill"
                    style={{
                      width: `${Math.max(0, Math.min(100, (verifyResult.similarity_score + 0.2) / 1.2 * 100))}%`,
                      backgroundColor: verifyResult.decision === 'ACCEPT' ? '#10b981' : (verifyResult.decision === 'STEP_UP' ? '#f59e0b' : '#f43f5e')
                    }}
                  />
                  <div
                    className="score-threshold-marker"
                    style={{ left: `${((verifyResult.threshold + 0.2) / 1.2) * 100}%` }}
                    title={`Threshold: ${verifyResult.threshold}`}
                  />
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: 'var(--text-dim)' }}>
                  <span>0.00</span>
                  <span>Threshold: {verifyResult.threshold.toFixed(2)}</span>
                  <span>1.00</span>
                </div>
              </div>

              {/* Detailed Metrics Grid */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem', fontSize: '0.82rem', marginBottom: '1.25rem' }}>
                <div style={{ padding: '0.65rem', backgroundColor: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--text-muted)', display: 'block' }}>Face Liveness:</span>
                  <strong style={{ color: verifyResult.liveness_status === 'PASS' ? '#34d399' : '#fb7185' }}>
                    {verifyResult.liveness_status || 'NOT CONFIRMED'}
                  </strong>
                </div>
                <div style={{ padding: '0.65rem', backgroundColor: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--text-muted)', display: 'block' }}>Risk Assessment:</span>
                  <span className={`badge ${verifyResult.risk_level === 'LOW' ? 'badge-success' : (verifyResult.risk_level === 'MEDIUM' ? 'badge-warning' : 'badge-danger')}`} style={{ marginTop: '0.25rem' }}>
                    {verifyResult.risk_level} RISK
                  </span>
                </div>

                <div style={{ padding: '0.65rem', backgroundColor: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--text-muted)', display: 'block' }}>Probe Quality:</span>
                  <strong style={{ color: '#fff', fontSize: '0.95rem' }}>{(verifyResult.quality_score * 100).toFixed(1)}%</strong>
                </div>

                {verifyResult.pad_comparison && (
                  <div style={{ padding: '0.65rem', backgroundColor: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-sm)', gridColumn: 'span 2' }}>
                    <span style={{ color: 'var(--text-muted)', display: 'block', marginBottom: '0.25rem' }}>Passive PAD Comparison:</span>
                    <div style={{ fontSize: '0.76rem', color: '#cbd5e1' }}>
                      ROSE-Youtu: <strong>{verifyResult.pad_comparison.rose_youtu?.is_live ? 'LIVE' : 'SPOOF'}</strong>{' '}
                      (spoof {(verifyResult.pad_comparison.rose_youtu?.spoof_probability * 100).toFixed(1)}%) &bull;{' '}
                      MiniFASNetV2: <strong>{verifyResult.pad_comparison.minifasnet_v2?.is_live ? 'LIVE' : 'SPOOF'}</strong>{' '}
                      (live {(verifyResult.pad_comparison.minifasnet_v2?.liveness_score * 100).toFixed(1)}%)
                    </div>
                  </div>
                )}

                <div style={{ padding: '0.65rem', backgroundColor: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-sm)', gridColumn: 'span 2' }}>
                  <span style={{ color: 'var(--text-muted)', display: 'block' }}>Attempt Nonce / UUID:</span>
                  <code style={{ fontSize: '0.72rem', color: 'var(--cyan)' }}>{verifyResult.attempt_id}</code>
                </div>
              </div>

              {/* Privacy Footer */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', fontSize: '0.75rem', color: 'var(--text-dim)' }}>
                <KeyRound size={14} color="var(--primary)" />
                <span>Verified against AES-256-GCM decrypted gallery embedding</span>
              </div>
            </div>
          ) : (
            <div className="glass-card">
              <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.75rem' }}>How Face Verification Works</h3>
              <ol style={{ fontSize: '0.82rem', color: 'var(--text-muted)', paddingLeft: '1.2rem', display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                <li>Align one live face inside the circle until positioning passes.</li>
                <li>Perform the server-issued blink / head-movement challenge while capturing sequential frames.</li>
                <li>The server verifies circular position, active challenge landmarks, and dual passive PAD (ROSE-Youtu + MiniFASNetV2) before ArcFace extraction.</li>
                <li>The server securely fetches and decrypts the user's ArcFace template.</li>
                <li>The probe embedding is compared using normalized cosine similarity:
                  <div style={{ margin: '0.3rem 0', fontFamily: 'monospace', color: 'var(--cyan)' }}>
                    S = (E &middot; T) / (||E|| ||T||)
                  </div>
                </li>
                <li>If S &ge; 0.45 &rarr; <strong>ACCEPT</strong>. Impostors yield S &lt; 0.30 &rarr; <strong>REJECT</strong>.</li>
              </ol>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
