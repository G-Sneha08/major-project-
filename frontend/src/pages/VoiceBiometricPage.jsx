import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, Lock, LogIn, Mic, MicOff, RefreshCw,
  ShieldCheck, Upload, XCircle
} from 'lucide-react';
import VerificationStages from '../components/VerificationStages';
import { apiFetch } from '../utils/api';
import {
  STAGE_STATES,
  VOICE_ENROLL_STAGE_DEFS,
  VOICE_VERIFY_STAGE_DEFS,
  createInitialStages,
  extractBackendStages,
  mergeStages,
} from '../utils/stages';

const MAX_RECORDING_SECONDS = 30;

function getErrorMessage(data, fallback) {
  if (typeof data?.detail === 'string') return data.detail;
  if (data?.detail?.message) return data.detail.message;
  return data?.message || data?.processing_message || fallback;
}

function formatDuration(seconds) {
  return `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${(seconds % 60).toString().padStart(2, '0')}`;
}

export default function VoiceBiometricPage({ mode, onEnrollSuccess, currentUser, onRequireLogin }) {
  const isEnrollment = mode === 'enrollment';
  const purpose = isEnrollment ? 'enrollment' : 'verification';
  const stageDefs = isEnrollment ? VOICE_ENROLL_STAGE_DEFS : VOICE_VERIFY_STAGE_DEFS;
  const userId = currentUser?.user_id || '';
  const [users, setUsers] = useState([]);
  const [captureMode, setCaptureMode] = useState('microphone');
  const [challengeId, setChallengeId] = useState('');
  const [challengePhrase, setChallengePhrase] = useState('');
  const [submittedPhrase, setSubmittedPhrase] = useState('');
  const [audioBlob, setAudioBlob] = useState(null);
  const [audioUrl, setAudioUrl] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [loading, setLoading] = useState(false);
  const [challengeLoading, setChallengeLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [stages, setStages] = useState(() => createInitialStages(stageDefs));

  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const recordStartRef = useRef(0);

  useEffect(() => {
    setResult(null);
    setError('');
    setStages(createInitialStages(stageDefs));
  }, [userId, purpose, stageDefs]);

  useEffect(() => {
    if (!currentUser) {
      setUsers([]);
      return undefined;
    }
    let active = true;
    apiFetch('/api/v1/users', {}, currentUser)
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(getErrorMessage(data, 'Could not load account status.'));
        if (!active) return;
        setUsers(data);
      })
      .catch((loadError) => {
        if (active) setError(loadError.message || 'Could not load account status.');
      });

    return () => {
      active = false;
    };
  }, [currentUser]);

  const refreshChallenge = useCallback(async ({ preserveStages = false } = {}) => {
    if (!currentUser) {
      setChallengeId('');
      setChallengePhrase('');
      return;
    }
    setChallengeLoading(true);
    if (!preserveStages) {
      setError('');
      setStages(createInitialStages(stageDefs));
    }
    setChallengeId('');
    setChallengePhrase('');
    try {
      const response = await apiFetch(`/api/v1/voice/challenge?purpose=${purpose}`, {}, currentUser);
      const data = await response.json();
      if (!response.ok) throw new Error(getErrorMessage(data, 'Could not generate a challenge phrase.'));
      setChallengeId(data.challenge_id);
      setChallengePhrase(data.challenge_phrase);
      if (!preserveStages) {
        setStages((prev) => mergeStages(prev, {
          challenge_capture: { state: STAGE_STATES.IN_PROGRESS, message: 'Challenge issued; record or upload the spoken phrase.' },
        }));
      }
    } catch (challengeError) {
      setError(challengeError.message || 'Could not generate a challenge phrase.');
      if (!preserveStages) {
        setStages((prev) => mergeStages(prev, {
          challenge_capture: { state: STAGE_STATES.ERROR, message: challengeError.message || 'Could not issue challenge.' },
        }));
      }
    } finally {
      setChallengeLoading(false);
    }
  }, [currentUser, purpose, stageDefs]);

  useEffect(() => {
    refreshChallenge();
  }, [refreshChallenge]);

  useEffect(() => {
    if (!audioBlob) {
      setAudioUrl('');
      return undefined;
    }
    const url = URL.createObjectURL(audioBlob);
    setAudioUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [audioBlob]);

  useEffect(() => () => {
    window.clearInterval(timerRef.current);
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.onstop = null;
      recorderRef.current.stop();
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  const stopRecording = () => {
    window.clearInterval(timerRef.current);
    timerRef.current = null;
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    setRecording(false);
  };

  const startRecording = async () => {
    setError('');
    setResult(null);
    setAudioBlob(null);
    chunksRef.current = [];
    let stream;
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
        throw new Error('Microphone recording is not supported by this browser. Upload an audio file instead.');
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const mimeTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus'];
      const mimeType = mimeTypes.find((type) => MediaRecorder.isTypeSupported?.(type));
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      recorderRef.current = recorder;
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const type = recorder.mimeType || chunksRef.current[0]?.type || 'audio/webm';
        const blob = new Blob(chunksRef.current, { type });
        if (blob.size > 0) {
          setAudioBlob(blob);
          setStages((prev) => mergeStages(createInitialStages(stageDefs), {
            challenge_capture: { state: STAGE_STATES.PASSED, message: 'Microphone recording captured; ready for server verification.' },
          }));
        } else {
          setError('The recording was empty. Check microphone access and record again.');
          setStages((prev) => mergeStages(prev, {
            challenge_capture: { state: STAGE_STATES.FAILED, message: 'Microphone recording was empty.' },
          }));
        }
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      };
      recorder.start();
      setRecording(true);
      setRecordSeconds(0);
      recordStartRef.current = Date.now();
      timerRef.current = window.setInterval(() => {
        const elapsed = Math.floor((Date.now() - recordStartRef.current) / 1000);
        setRecordSeconds(Math.min(elapsed, MAX_RECORDING_SECONDS));
        if (elapsed >= MAX_RECORDING_SECONDS) stopRecording();
      }, 1000);
    } catch (recordingError) {
      stream?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setError(recordingError.message || 'Could not start recording. Check microphone permissions.');
    }
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    setAudioBlob(null);
    setResult(null);
    setError('');
    if (file) {
      setStages(mergeStages(createInitialStages(stageDefs), {
        challenge_capture: { state: STAGE_STATES.PASSED, message: `Selected audio file ${file.name}; ready for server verification.` },
      }));
    }
  };

  const loadUsers = async () => {
    if (!currentUser) {
      setUsers([]);
      return;
    }
    const response = await apiFetch('/api/v1/users', {}, currentUser);
    const data = await response.json();
    if (!response.ok) throw new Error(getErrorMessage(data, 'Could not refresh enrollment status.'));
    setUsers(data);
  };

  const handleSubmit = async () => {
    const audio = captureMode === 'upload' ? selectedFile : audioBlob;
    if (!currentUser) {
      setError('Please sign in before continuing.');
      return;
    }
    if (!challengeId) {
      setError('Generate a fresh challenge phrase before continuing.');
      return;
    }
    if (!audio) {
      setError(captureMode === 'upload' ? 'Choose an audio file first.' : 'Record a voice sample first.');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);
    setSubmittedPhrase(challengePhrase);
    setStages(mergeStages(createInitialStages(stageDefs), {
      challenge_capture: { state: STAGE_STATES.PASSED, message: 'Challenge phrase and audio submitted.' },
      audio_quality: { state: STAGE_STATES.IN_PROGRESS, message: 'Checking audio quality…' },
      anti_spoofing: { state: STAGE_STATES.NOT_STARTED, message: 'Waiting for audio quality validation.' },
      final_result: { state: STAGE_STATES.IN_PROGRESS, message: 'Processing voice request…' },
    }));
    try {
      const formData = new FormData();
      formData.append('challenge_id', challengeId);
      formData.append('file', audio, captureMode === 'upload' ? selectedFile.name : 'voice.webm');
      const endpoint = isEnrollment ? '/api/v1/voice/enroll' : '/api/v1/voice/verify';
      const response = await apiFetch(endpoint, { method: 'POST', body: formData }, currentUser);
      const data = await response.json();
      setAudioBlob(null);
      setSelectedFile(null);

      const backendStages = extractBackendStages(data);
      if (backendStages) {
        setStages((prev) => mergeStages(prev, backendStages));
      } else if (!response.ok) {
        const msg = getErrorMessage(data, isEnrollment ? 'Voice enrollment failed.' : 'Voice verification failed.');
        setStages((prev) => mergeStages(prev, {
          anti_spoofing: { state: response.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message: msg },
          identity_matching: { state: STAGE_STATES.NOT_STARTED, message: 'Stopped before identity matching.' },
          challenge_verification: { state: STAGE_STATES.NOT_STARTED, message: 'Stopped before phrase check.' },
          final_result: { state: response.status >= 500 ? STAGE_STATES.ERROR : STAGE_STATES.FAILED, message: msg },
        }));
      }

      if (!response.ok && !data.processing_status) {
        await refreshChallenge({ preserveStages: true });
        throw new Error(getErrorMessage(data, isEnrollment ? 'Voice enrollment failed.' : 'Voice verification failed.'));
      }
      setResult(data);
      if (response.ok && isEnrollment) {
        await loadUsers();
        onEnrollSuccess?.(userId);
      } else {
        await refreshChallenge({ preserveStages: true });
      }
    } catch (submitError) {
      setError(submitError.message || 'The voice request failed.');
    } finally {
      setLoading(false);
    }
  };

  const selectedUserInfo = users.find((user) => user.user_id === userId);
  const hasAudio = captureMode === 'upload' ? Boolean(selectedFile) : Boolean(audioBlob);
  const passed = isEnrollment
    ? result?.processing_status === 'SUCCESS'
      && result?.phrase_result === 'PASS'
      && result?.voice_pad_status === 'PASS'
    : result?.is_match === true && result?.voice_pad_status === 'PASS';

  return (
    <div style={{ maxWidth: '1100px', margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      <div>
        <div className="badge badge-info" style={{ marginBottom: '0.5rem' }}>
          {isEnrollment ? 'Module 2: Voice Enrollment' : 'Module 2: Voice Verification'}
        </div>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 800 }}>
          {isEnrollment ? 'Voice Identity Enrollment' : 'Voice Identity Verification'}
        </h2>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', maxWidth: '750px' }}>
          SpeechBrain ECAPA-TDNN compares a 192-dimensional speaker embedding; Whisper checks that the
          recording speaks the fresh challenge phrase. Templates are protected with AES-256-GCM.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr minmax(320px, 420px)', gap: '1.75rem', alignItems: 'start' }}>
        <section className="glass-card">
          <div className="form-group">
            <label className="form-label" htmlFor="voice-user">Authenticated account</label>
            {currentUser ? (
              <>
                <input
                  id="voice-user"
                  type="text"
                  className="form-input"
                  value={`${userId} (${currentUser.full_name})`}
                  readOnly
                  disabled
                />
                {selectedUserInfo && (
                  <p style={{ marginTop: '0.4rem', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                    Voice status: {selectedUserInfo.is_voice_enrolled ? 'Enrolled' : 'Not enrolled'}
                  </p>
                )}
              </>
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem', padding: '0.75rem 1rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(245, 158, 11, 0.12)', border: '1px solid rgba(245, 158, 11, 0.3)', color: '#fbbf24', fontSize: '0.85rem' }}>
                <span>Sign in to request a personal voice challenge and {isEnrollment ? 'enroll' : 'verify'} your voice.</span>
                {onRequireLogin && (
                  <button type="button" className="btn btn-primary" onClick={onRequireLogin} style={{ padding: '0.35rem 0.75rem' }}>
                    <LogIn size={14} /> Sign In
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="form-group" style={{ padding: '0.9rem 1rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(99,102,241,0.12)', border: '1px solid rgba(99,102,241,0.25)' }}>
            <label className="form-label">Speak this phrase clearly</label>
            <p style={{ fontWeight: 700, margin: '0.5rem 0 0.75rem' }}>
              {challengePhrase || (challengeLoading ? 'Loading phrase…' : currentUser ? 'Challenge unavailable' : 'Sign in to generate a phrase')}
            </p>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginBottom: '0.75rem' }}>
              This {purpose} phrase expires in 60 seconds and can be used once.
            </p>
            <button type="button" className="btn btn-secondary" onClick={refreshChallenge} disabled={!currentUser || challengeLoading || loading || recording}>
              <RefreshCw size={15} /> New phrase
            </button>
          </div>

          <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1rem', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '0.75rem' }}>
            <button
              type="button"
              className={`btn ${captureMode === 'microphone' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => { stopRecording(); setCaptureMode('microphone'); setSelectedFile(null); setAudioBlob(null); }}
            >
              <Mic size={15} /> Microphone
            </button>
            <button
              type="button"
              className={`btn ${captureMode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => { stopRecording(); setCaptureMode('upload'); setAudioBlob(null); }}
            >
              <Upload size={15} /> Upload audio
            </button>
          </div>

          {captureMode === 'microphone' ? (
            <div>
              <button
                type="button"
                className={`btn ${recording ? 'btn-danger' : 'btn-secondary'}`}
                onClick={recording ? stopRecording : startRecording}
                disabled={loading || challengeLoading}
              >
                {recording ? <MicOff size={16} /> : <Mic size={16} />}
                {recording ? `Stop recording (${formatDuration(recordSeconds)} / 00:30)` : 'Start microphone recording'}
              </button>
              {recording && <p style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginTop: '0.5rem' }}>Maximum accepted duration is 30 seconds.</p>}
              {audioUrl && <audio controls src={audioUrl} style={{ display: 'block', width: '100%', marginTop: '1rem' }} />}
            </div>
          ) : (
            <div className="form-group">
              <label className="form-label" htmlFor="voice-file">Audio sample</label>
              <input id="voice-file" className="form-input" type="file" accept="audio/*,.wav,.mp3,.ogg,.flac,.webm,.m4a" onChange={handleFileChange} />
              {selectedFile && (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: '0.5rem' }}>
                  Selected: {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
                </p>
              )}
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%', marginTop: '1.25rem', padding: '0.75rem' }}
            onClick={handleSubmit}
            disabled={!currentUser || loading || challengeLoading || recording || !challengeId || !hasAudio}
          >
            <ShieldCheck size={17} />
            {loading ? 'Processing voice sample…' : isEnrollment ? 'Enroll voice' : 'Verify voice'}
          </button>

          {error && (
            <div role="alert" style={{ marginTop: '1rem', padding: '0.75rem 1rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(244,63,94,0.15)', border: '1px solid rgba(244,63,94,0.3)', color: '#fb7185', display: 'flex', gap: '0.5rem', fontSize: '0.85rem' }}>
              <AlertCircle size={16} /> <span>{error}</span>
            </div>
          )}
        </section>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <VerificationStages
            title={isEnrollment ? 'Voice Enrollment Stages' : 'Voice Verification Stages'}
            definitions={stageDefs}
            stages={stages}
          />
          <aside className="glass-card">
            {result ? (
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', color: passed ? '#34d399' : '#fb7185', marginBottom: '1rem' }}>
                {passed ? <CheckCircle2 size={24} /> : <XCircle size={24} />}
                <h3 style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                  {isEnrollment ? (passed ? 'Voice enrollment succeeded' : 'Voice enrollment failed') : (passed ? 'Voice verified' : 'Voice verification rejected')}
                </h3>
              </div>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1rem' }}>
                {result.message || result.processing_message || 'The voice request completed.'}
              </p>
              {result.processing_message && result.processing_message !== result.message && (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginBottom: '1rem' }}>
                  Processing detail: {result.processing_message}
                </p>
              )}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem', fontSize: '0.82rem' }}>
                <div><span style={{ color: 'var(--text-muted)' }}>User</span><br /><strong>{result.user_id || userId}</strong></div>
                <div><span style={{ color: 'var(--text-muted)' }}>Challenge phrase</span><br /><strong>{result.phrase_result || (result.phrase_matched ? 'PASS' : 'FAIL')}</strong></div>
                <div><span style={{ color: 'var(--text-muted)' }}>Voice anti-spoof</span><br /><strong>{result.voice_pad_status || 'NOT CONFIRMED'}</strong></div>
                {!isEnrollment && (
                  <>
                    <div><span style={{ color: 'var(--text-muted)' }}>Speaker identity</span><br /><strong>{result.speaker_identity || 'NOT_EVALUATED'}</strong></div>
                    <div><span style={{ color: 'var(--text-muted)' }}>Similarity</span><br /><strong>{typeof result.similarity_score === 'number' ? result.similarity_score.toFixed(4) : 'Not evaluated'}</strong></div>
                  </>
                )}
                {isEnrollment && <div><span style={{ color: 'var(--text-muted)' }}>Embedding</span><br /><strong>{result.embedding_dim || 192} dimensions</strong></div>}
                <div><span style={{ color: 'var(--text-muted)' }}>Processing</span><br /><strong>{result.processing_status || 'SUCCESS'}</strong></div>
              </div>
              <div style={{ marginTop: '1rem', padding: '0.75rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(255,255,255,0.03)', fontSize: '0.8rem' }}>
                <span style={{ color: 'var(--text-muted)' }}>Phrase: </span>
                {result.challenge_phrase || submittedPhrase}
                {result.transcription && <p style={{ marginTop: '0.5rem' }}><span style={{ color: 'var(--text-muted)' }}>Whisper heard: </span>{result.transcription}</p>}
              </div>
              {passed && isEnrollment && (
                <div style={{ marginTop: '1rem', display: 'flex', gap: '0.5rem', alignItems: 'center', color: '#34d399', fontSize: '0.82rem' }}>
                  <Lock size={16} /> Encrypted ECAPA-TDNN template stored.
                </div>
              )}
            </div>
          ) : (
            <div>
              <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.75rem' }}>Voice processing</h3>
              <ul style={{ fontSize: '0.82rem', color: 'var(--text-muted)', paddingLeft: '1.2rem', display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
                <li>Use a registered subject; voice status is refreshed after enrollment.</li>
                <li>Speak the current phrase during a clear recording (1–30 seconds).</li>
                <li>The server checks voice anti-spoofing, ECAPA-TDNN speaker identity, and Whisper phrase compliance.</li>
                <li>Verification only passes when voice PAD, speaker identity, and challenge phrase all pass.</li>
              </ul>
            </div>
          )}
        </aside>
        </div>
      </div>
    </div>
  );
}
