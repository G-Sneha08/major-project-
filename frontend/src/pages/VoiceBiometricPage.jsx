import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, Lock, Mic, MicOff, RefreshCw,
  ShieldCheck, Upload, XCircle
} from 'lucide-react';

const MAX_RECORDING_SECONDS = 30;

function getErrorMessage(data, fallback) {
  if (typeof data?.detail === 'string') return data.detail;
  if (data?.detail?.message) return data.detail.message;
  return data?.message || data?.processing_message || fallback;
}

function formatDuration(seconds) {
  return `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${(seconds % 60).toString().padStart(2, '0')}`;
}

export default function VoiceBiometricPage({ mode, selectedUser, onEnrollSuccess }) {
  const isEnrollment = mode === 'enrollment';
  const purpose = isEnrollment ? 'enrollment' : 'verification';
  const [userId, setUserId] = useState(selectedUser || '');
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

  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const recordStartRef = useRef(0);

  useEffect(() => {
    if (selectedUser) setUserId(selectedUser);
  }, [selectedUser]);

  useEffect(() => {
    let active = true;
    fetch('/api/v1/users')
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(getErrorMessage(data, 'Could not load registered users.'));
        if (!active) return;
        setUsers(data);
        if (!selectedUser && data.length > 0) {
          const preferred = isEnrollment
            ? data.find((user) => !user.is_voice_enrolled)
            : data.find((user) => user.is_voice_enrolled);
          setUserId((preferred || data[0]).user_id);
        }
      })
      .catch((loadError) => {
        if (active) setError(loadError.message || 'Could not load registered users.');
      });

    return () => {
      active = false;
    };
  }, [isEnrollment, selectedUser]);

  const refreshChallenge = async () => {
    setChallengeLoading(true);
    setError('');
    setChallengeId('');
    setChallengePhrase('');
    try {
      const response = await fetch(`/api/v1/voice/challenge?purpose=${purpose}`);
      const data = await response.json();
      if (!response.ok) throw new Error(getErrorMessage(data, 'Could not generate a challenge phrase.'));
      setChallengeId(data.challenge_id);
      setChallengePhrase(data.challenge_phrase);
    } catch (challengeError) {
      setError(challengeError.message || 'Could not generate a challenge phrase.');
    } finally {
      setChallengeLoading(false);
    }
  };

  useEffect(() => {
    refreshChallenge();
  }, [purpose]);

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
        if (blob.size > 0) setAudioBlob(blob);
        else setError('The recording was empty. Check microphone access and record again.');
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
    setSelectedFile(event.target.files?.[0] || null);
    setAudioBlob(null);
    setResult(null);
    setError('');
  };

  const loadUsers = async () => {
    const response = await fetch('/api/v1/users');
    const data = await response.json();
    if (!response.ok) throw new Error(getErrorMessage(data, 'Could not refresh enrollment status.'));
    setUsers(data);
  };

  const handleSubmit = async () => {
    const audio = captureMode === 'upload' ? selectedFile : audioBlob;
    if (!userId) {
      setError('Select a registered user before continuing.');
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
    try {
      const formData = new FormData();
      formData.append('user_id', userId);
      formData.append('challenge_id', challengeId);
      formData.append('file', audio, captureMode === 'upload' ? selectedFile.name : 'voice.webm');
      const endpoint = isEnrollment ? '/api/v1/voice/enroll' : '/api/v1/voice/verify';
      const response = await fetch(endpoint, { method: 'POST', body: formData });
      const data = await response.json();
      setAudioBlob(null);
      setSelectedFile(null);

      if (!response.ok && !data.processing_status) {
        throw new Error(getErrorMessage(data, isEnrollment ? 'Voice enrollment failed.' : 'Voice verification failed.'));
      }
      setResult(data);
      if (response.ok && isEnrollment) {
        await loadUsers();
        onEnrollSuccess?.(userId);
      } else {
        await refreshChallenge();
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
    ? result?.processing_status === 'SUCCESS' && result?.phrase_result === 'PASS'
    : result?.is_match === true;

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
            <label className="form-label" htmlFor="voice-user">Registered user *</label>
            <select
              id="voice-user"
              className="form-select"
              value={userId}
              onChange={(event) => { setUserId(event.target.value); setResult(null); }}
            >
              <option value="">Select a user</option>
              {users.map((user) => (
                <option key={user.user_id} value={user.user_id}>
                  {user.user_id} ({user.full_name}){user.is_voice_enrolled ? ' — voice enrolled' : ' — voice pending'}
                </option>
              ))}
            </select>
            {selectedUserInfo && (
              <p style={{ marginTop: '0.4rem', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                Voice status: {selectedUserInfo.is_voice_enrolled ? 'Enrolled' : 'Not enrolled'}
              </p>
            )}
          </div>

          <div className="form-group" style={{ padding: '0.9rem 1rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'rgba(99,102,241,0.12)', border: '1px solid rgba(99,102,241,0.25)' }}>
            <label className="form-label">Speak this phrase clearly</label>
            <p style={{ fontWeight: 700, margin: '0.5rem 0 0.75rem' }}>
              {challengePhrase || (challengeLoading ? 'Loading phrase…' : 'Challenge unavailable')}
            </p>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.78rem', marginBottom: '0.75rem' }}>
              This {purpose} phrase expires in 60 seconds and can be used once.
            </p>
            <button type="button" className="btn btn-secondary" onClick={refreshChallenge} disabled={challengeLoading || loading || recording}>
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
            disabled={loading || challengeLoading || recording || !challengeId || !userId || !hasAudio}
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
                <li>Whisper checks the phrase and ECAPA-TDNN compares the speaker embedding.</li>
                <li>Verification only passes when both speaker identity and phrase checks pass.</li>
              </ul>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
