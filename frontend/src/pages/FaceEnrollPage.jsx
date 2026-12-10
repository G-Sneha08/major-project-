import React, { useCallback, useState, useEffect } from 'react';
import { ScanFace, Lock, ShieldCheck, CheckCircle2, AlertCircle, Upload, Camera, ArrowRight, LogIn, RefreshCw } from 'lucide-react';
import LivenessCameraCapture from '../components/LivenessCameraCapture';
import VerificationStages from '../components/VerificationStages';
import { apiFetch } from '../utils/api';
import {
  FACE_ENROLL_STAGE_DEFS,
  STAGE_STATES,
  createInitialStages,
  extractBackendStages,
  mergeStages,
} from '../utils/stages';

export default function FaceEnrollPage({ onEnrollSuccess, currentUser, onRequireLogin }) {
  const authenticatedUserId = currentUser?.user_id || '';
  const [captureMode, setCaptureMode] = useState('camera');
  const [capturedFrames, setCapturedFrames] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [challenge, setChallenge] = useState(null);
  const [challengeLoading, setChallengeLoading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [enrollResult, setEnrollResult] = useState(null);
  const [error, setError] = useState(null);
  const [stages, setStages] = useState(() => createInitialStages(FACE_ENROLL_STAGE_DEFS));

  const requiredFrames = challenge?.required_frames || 12;

  const refreshChallenge = useCallback(async ({ preserveStages = false } = {}) => {
    if (!currentUser) {
      setChallenge(null);
      return;
    }
    setChallengeLoading(true);
    try {
      const response = await apiFetch('/api/v1/face/challenge?purpose=enrollment', {}, currentUser);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : data?.detail?.message || 'Could not generate active challenge.');
      }
      setChallenge(data);
      setCapturedFrames([]);
      if (!preserveStages) {
        setStages(mergeStages(createInitialStages(FACE_ENROLL_STAGE_DEFS), {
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
    setEnrollResult(null);
    setError(null);
    setStages(createInitialStages(FACE_ENROLL_STAGE_DEFS));
    refreshChallenge();
  }, [authenticatedUserId, refreshChallenge]);

  const handlePositionUpdate = useCallback((pos) => {
    if (!pos) {
      setStages(createInitialStages(FACE_ENROLL_STAGE_DEFS));
      return;
    }
    setStages((prev) => {
      if (pos.stages) {
        return mergeStages(createInitialStages(FACE_ENROLL_STAGE_DEFS), pos.stages);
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
        setError('A video with at least ten decodable frames is required. Still images cannot pass active or passive liveness verification.');
        setStages(mergeStages(createInitialStages(FACE_ENROLL_STAGE_DEFS), {
          positioning: { state: STAGE_STATES.FAILED, message: 'Unsupported media type. Upload a video file.' },
          final_result: { state: STAGE_STATES.FAILED, message: 'Invalid enrollment media.' },
        }));
        e.target.value = '';
        return;
      }
      if (file.size > 24 * 1024 * 1024) {
        setSelectedFile(null);
        setError('The video exceeds the 24 MiB upload limit.');
        setStages(mergeStages(createInitialStages(FACE_ENROLL_STAGE_DEFS), {
          positioning: { state: STAGE_STATES.FAILED, message: 'Video exceeds 24 MiB limit.' },
          final_result: { state: STAGE_STATES.FAILED, message: 'Video too large.' },
        }));
        e.target.value = '';
        return;
      }
      setSelectedFile(file);
      setCapturedFrames([]);
      setError(null);
      setEnrollResult(null);
      setStages(mergeStages(createInitialStages(FACE_ENROLL_STAGE_DEFS), {
        positioning: { state: STAGE_STATES.NOT_STARTED, message: `Selected video ${file.name}; awaiting server validation.` },
      }));
    }
  };

  const handleEnroll = async () => {
    if (!currentUser) {
      setError("Please sign in before enrolling face biometrics.");
      return;
    }
    if (!challenge?.challenge_id) {
      setError("Fetch a fresh active challenge before enrolling.");
      return;
    }
    if (captureMode === 'camera' && capturedFrames.length < requiredFrames) {
      setError(`Capture all ${requiredFrames} live challenge frames before enrolling.`);
      return;
    }
    if (captureMode === 'upload' && !selectedFile) {
      setError('Select a video with at least ten decodable frames.');
      return;
    }

    setLoading(true);
    setError(null);
    setEnrollResult(null);
    setStages((prev) => mergeStages(prev, {
      positioning: captureMode === 'upload'
        ? { state: STAGE_STATES.IN_PROGRESS, message: 'Checking single face in uploaded video…' }
        : prev.positioning,
      active_challenge: { state: STAGE_STATES.IN_PROGRESS, message: 'Validating blink / head movement sequence…' },
      anti_spoofing: { state: STAGE_STATES.NOT_STARTED, message: 'Waiting for active challenge to pass.' },
      identity_matching: { state: STAGE_STATES.NOT_STARTED, message: 'Waiting for passive anti-spoofing to pass.' },
      final_result: { state: STAGE_STATES.IN_PROGRESS, message: 'Processing enrollment…' },
    }));

    try {
      let res;
      if (selectedFile && captureMode === 'upload') {
        const formData = new FormData();
        formData.append('challenge_id', challenge.challenge_id);
        formData.append('file', selectedFile);
        res = await apiFetch('/api/v1/face/enroll', {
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
        res = await apiFetch('/api/v1/face/enroll', {
          method: 'POST',
          body: formData
        }, currentUser);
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
        const message = typeof detail === 'string' ? detail : detail?.message || 'Enrollment failed.';
        const padInfo = detail?.pad_comparison
          ? ` [ROSE-Youtu: ${detail.pad_comparison.rose_youtu?.is_live ? 'LIVE' : 'SPOOF'} | MiniFASNetV2: ${detail.pad_comparison.minifasnet_v2?.is_live ? 'LIVE' : 'SPOOF'}]`
          : '';
        if (!backendStages) {
          setStages((prev) => mergeStages(prev, {
            anti_spoofing: { state: res.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message },
            identity_matching: { state: STAGE_STATES.NOT_STARTED, message: 'Blocked before identity extraction.' },
            final_result: { state: res.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message },
          }));
        }
        throw new Error(`${message}${padInfo}`);
      }

      setEnrollResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      refreshChallenge({ preserveStages: true });
    }
  };

  return (
    <div style={{ maxWidth: '1100px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      <div>
        <div className="badge badge-info" style={{ marginBottom: '0.5rem' }}>Module 1: Face Enrollment</div>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 800 }}>Biometric Face Enrollment</h2>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', maxWidth: '750px' }}>
          ROSE-Youtu liveness verification must pass before an aligned 512-dimensional ArcFace identity embedding is extracted using InsightFace (buffalo_l).
          The template is encrypted with <strong>AES-256-GCM</strong> authenticated encryption with a unique IV before database storage.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr minmax(320px, 420px)', gap: '1.75rem', alignItems: 'start' }}>
        {/* Left Column: Capture & Source */}
        <div className="glass-card">
          {/* Authenticated User Identity */}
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
                <span>Sign in to enroll your face template.</span>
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
                setStages(createInitialStages(FACE_ENROLL_STAGE_DEFS));
              }}
            >
              <Camera size={15} /> Live Webcam
            </button>
            <button
              type="button"
              className={`btn ${captureMode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
              style={{ fontSize: '0.82rem', padding: '0.45rem 0.85rem' }}
              onClick={() => {
                setCaptureMode('upload');
                setCapturedFrames([]);
                setError(null);
                setStages(createInitialStages(FACE_ENROLL_STAGE_DEFS));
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
                  setEnrollResult(null);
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
                  id="file-upload-input"
                />
                <label htmlFor="file-upload-input" style={{ cursor: 'pointer', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.5rem' }}>
                  <Upload size={32} color="var(--primary)" />
                  <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>Click to select a liveness video</span>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Supports MP4, AVI, MOV, MKV, WebM (max 24 MiB)</span>
                </label>
              </div>

              {selectedFile && (
                <div style={{ fontSize: '0.85rem', color: 'var(--cyan)' }}>
                  Selected: <strong>{selectedFile.name}</strong> ({(selectedFile.size / 1024).toFixed(1)} KB)
                </div>
              )}

            </div>
          )}

          {/* Action Button */}
          <div style={{ marginTop: '1.25rem' }}>
            <button
              className="btn btn-primary"
              style={{ width: '100%', padding: '0.75rem' }}
              onClick={handleEnroll}
              disabled={!currentUser || loading || !challenge?.challenge_id || (captureMode === 'camera' ? capturedFrames.length < requiredFrames : !selectedFile)}
            >
              <ScanFace size={18} />
              {loading ? 'Verifying active challenge & passive PAD...' : 'Verify Liveness & Enroll Face'}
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
              <AlertCircle size={16} />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Column: Verification Stages, Enrollment Status & Cryptographic Safeguards */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <VerificationStages
            title="Face Enrollment Stages"
            definitions={FACE_ENROLL_STAGE_DEFS}
            stages={stages}
          />
          {enrollResult ? (
            <div className="glass-card" style={{ borderColor: 'rgba(16, 185, 129, 0.4)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#34d399', marginBottom: '1rem' }}>
                <CheckCircle2 size={24} />
                <h3 style={{ fontSize: '1.2rem', fontWeight: 700 }}>Enrollment Succeeded</h3>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', fontSize: '0.85rem' }}>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Subject ID:</span>{' '}
                  <strong style={{ color: '#fff' }}>{enrollResult.user_id}</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>ArcFace Model:</span>{' '}
                  <span className="badge badge-info">InsightFace Buffalo_L</span>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Embedding Dimension:</span>{' '}
                  <strong>{enrollResult.embedding_dim} floats (2048 bytes)</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Quality Score:</span>{' '}
                  <strong style={{ color: '#34d399' }}>{(enrollResult.quality_score * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Liveness:</span>{' '}
                  <strong style={{ color: '#34d399' }}>{enrollResult.liveness_prediction}</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Liveness score / spoof probability:</span>{' '}
                  <strong>{(enrollResult.liveness_score * 100).toFixed(1)}% / {(enrollResult.spoof_probability * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Model / threshold:</span>{' '}
                  <strong>{enrollResult.liveness_model_key} / {(enrollResult.liveness_threshold * 100).toFixed(1)}%</strong>
                </div>
              </div>

              {/* Encryption Certificate Callout */}
              <div style={{
                marginTop: '1.25rem',
                padding: '0.85rem',
                borderRadius: 'var(--radius-sm)',
                backgroundColor: 'rgba(99, 102, 241, 0.12)',
                border: '1px solid rgba(99, 102, 241, 0.25)',
                display: 'flex',
                gap: '0.65rem'
              }}>
                <Lock size={20} color="var(--primary)" style={{ flexShrink: 0 }} />
                <div style={{ fontSize: '0.78rem', color: '#cbd5e1' }}>
                  <strong>Privacy Protected with AES-256-GCM</strong>
                  <p style={{ marginTop: '0.2rem', color: 'var(--text-muted)' }}>
                    Biometric template is encrypted with a 96-bit random nonce and 128-bit authentication tag. Raw face imagery is not permanently stored.
                  </p>
                </div>
              </div>

              <button
                className="btn btn-success"
                style={{ width: '100%', marginTop: '1.25rem' }}
                onClick={() => onEnrollSuccess(enrollResult.user_id)}
              >
                Proceed to Verification <ArrowRight size={16} />
              </button>
            </div>
          ) : (
            <div className="glass-card">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
                <ShieldCheck size={20} color="var(--cyan)" />
                <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>Biometric Privacy Specification</h3>
              </div>
              <ul style={{ fontSize: '0.82rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: '0.65rem', paddingLeft: '1.2rem' }}>
                <li><strong>ArcFace Deep Embeddings:</strong> Extracts 512-d normalized facial feature vectors.</li>
                <li><strong>Quality Gating:</strong> Rejects blurry, poorly lit or cropped face inputs before enrollment.</li>
                <li><strong>AES-256-GCM:</strong> Complies with GDPR/privacy guidelines; zero plaintext biometric exposure in MySQL.</li>
                <li><strong>One-Shot Verification:</strong> Cosine similarity matching against decrypted template on-the-fly.</li>
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
