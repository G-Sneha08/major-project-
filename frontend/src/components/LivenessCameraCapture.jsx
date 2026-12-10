import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, Camera, CheckCircle2, RefreshCw, VideoOff } from 'lucide-react';
import { apiFetch } from '../utils/api';
import { getGuideClass } from '../utils/stages';

const DEFAULT_FRAME_COUNT = 12;
const FRAME_INTERVAL_MS = 175;
const POSITION_POLL_MS = 550;

export default function LivenessCameraCapture({
  capturedFrames,
  setCapturedFrames,
  currentUser = null,
  challenge = null,
  requiredFrames = DEFAULT_FRAME_COUNT,
  onPositionUpdate,
  onCaptureStarted,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const activeCaptureRef = useRef(false);
  const checkingPositionRef = useRef(false);
  const mountedRef = useRef(true);
  const [streamActive, setStreamActive] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [captureProgress, setCaptureProgress] = useState(0);
  const [cameraError, setCameraError] = useState(null);
  const [positionStatus, setPositionStatus] = useState(null);

  const stopCamera = useCallback(() => {
    const stream = videoRef.current?.srcObject;
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
    setStreamActive(false);
  }, []);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    setPositionStatus(null);
    onPositionUpdate?.(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
      });
      if (videoRef.current && mountedRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setStreamActive(true);
      } else {
        stream.getTracks().forEach(track => track.stop());
      }
    } catch (error) {
      setCameraError('Webcam access failed or permission was denied. Allow camera access and retry.');
      setStreamActive(false);
    }
  }, [onPositionUpdate]);

  useEffect(() => {
    mountedRef.current = true;
    startCamera();
    return () => {
      mountedRef.current = false;
      activeCaptureRef.current = false;
      const stream = videoRef.current?.srcObject;
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [startCamera]);

  useEffect(() => {
    if (!streamActive || !currentUser || capturing || capturedFrames.length >= requiredFrames) {
      return undefined;
    }

    const checkPosition = async () => {
      if (checkingPositionRef.current || activeCaptureRef.current || !videoRef.current || !canvasRef.current) {
        return;
      }
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const context = canvas.getContext('2d');
      if (!context || video.videoWidth === 0 || video.videoHeight === 0) {
        return;
      }

      checkingPositionRef.current = true;
      try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const imageBase64 = canvas.toDataURL('image/jpeg', 0.80);

        const response = await apiFetch('/api/v1/face/check-position', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image_base64: imageBase64 }),
        }, currentUser);

        if (!mountedRef.current || activeCaptureRef.current) return;
        const data = await response.json();
        if (!response.ok) {
          const message = typeof data?.detail === 'string'
            ? data.detail
            : data?.detail?.message || 'Face positioning service unavailable.';
          const errorStatus = { valid: false, error: true, code: 'POSITION_CHECK_ERROR', message };
          setPositionStatus(errorStatus);
          onPositionUpdate?.(errorStatus);
          return;
        }
        setPositionStatus(data);
        onPositionUpdate?.(data);
      } catch (err) {
        if (!mountedRef.current) return;
        const errorStatus = {
          valid: false,
          error: true,
          code: 'POSITION_CHECK_ERROR',
          message: err?.message || 'Could not verify face positioning.',
        };
        setPositionStatus(errorStatus);
        onPositionUpdate?.(errorStatus);
      } finally {
        checkingPositionRef.current = false;
      }
    };

    checkPosition();
    const timer = window.setInterval(checkPosition, POSITION_POLL_MS);
    return () => window.clearInterval(timer);
  }, [streamActive, currentUser, capturing, capturedFrames.length, requiredFrames, onPositionUpdate]);

  const captureFrames = async () => {
    if (!videoRef.current || !canvasRef.current || !streamActive || capturing || !positionStatus?.valid || !challenge?.challenge_id) {
      return;
    }
    activeCaptureRef.current = true;
    setCapturing(true);
    setCaptureProgress(0);
    setCapturedFrames([]);
    setCameraError(null);
    onCaptureStarted?.();

    try {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const context = canvas.getContext('2d');
      if (!context || video.videoWidth === 0 || video.videoHeight === 0) {
        throw new Error('The webcam is not ready yet. Please try again.');
      }

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const frames = [];
      for (let index = 0; index < requiredFrames; index += 1) {
        if (!activeCaptureRef.current) return;
        if (index > 0) {
          await new Promise(resolve => window.setTimeout(resolve, FRAME_INTERVAL_MS));
        }
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        frames.push(canvas.toDataURL('image/jpeg', 0.85));
        setCaptureProgress(index + 1);
      }

      if (!activeCaptureRef.current || frames.length !== requiredFrames) return;
      setCapturedFrames(frames);
      stopCamera();
    } catch (error) {
      setCameraError(error.message || 'Could not capture webcam frames.');
    } finally {
      activeCaptureRef.current = false;
      setCapturing(false);
    }
  };

  const retake = () => {
    setCaptureProgress(0);
    setCapturedFrames([]);
    startCamera();
  };

  const guideClass = getGuideClass(positionStatus);
  const canCapture = streamActive && !capturing && Boolean(currentUser) && Boolean(positionStatus?.valid) && Boolean(challenge?.challenge_id);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', width: '100%' }}>
      <div className="camera-box">
        {capturedFrames.length >= requiredFrames ? (
          <img
            src={capturedFrames[capturedFrames.length - 1]}
            alt="Final captured liveness frame"
            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
          />
        ) : (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scaleX(-1)' }}
            />
            {streamActive && (
              <div className="camera-overlay">
                <div className={`camera-guide-oval ${guideClass}`} />
              </div>
            )}
          </>
        )}

        {cameraError && (
          <div style={{
            position: 'absolute',
            padding: '1.5rem',
            textAlign: 'center',
            backgroundColor: 'rgba(10, 15, 29, 0.9)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: '0.5rem'
          }}>
            <VideoOff size={36} color="var(--amber)" />
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>{cameraError}</p>
            {!capturedFrames.length && (
              <button type="button" className="btn btn-secondary" onClick={startCamera}>
                Retry Camera
              </button>
            )}
          </div>
        )}
      </div>

      <canvas ref={canvasRef} style={{ display: 'none' }} />

      {!cameraError && capturedFrames.length < requiredFrames && (
        <div
          role="status"
          style={{
            padding: '0.6rem 0.85rem',
            borderRadius: 'var(--radius-sm)',
            fontSize: '0.82rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            backgroundColor: positionStatus?.valid
              ? 'rgba(16, 185, 129, 0.14)'
              : positionStatus?.error || positionStatus?.code === 'NO_FACE_DETECTED' || positionStatus?.code === 'MULTIPLE_FACES_DETECTED'
              ? 'rgba(244, 63, 94, 0.14)'
              : 'rgba(245, 158, 11, 0.14)',
            border: `1px solid ${
              positionStatus?.valid
                ? 'rgba(16, 185, 129, 0.35)'
                : positionStatus?.error || positionStatus?.code === 'NO_FACE_DETECTED' || positionStatus?.code === 'MULTIPLE_FACES_DETECTED'
                ? 'rgba(244, 63, 94, 0.35)'
                : 'rgba(245, 158, 11, 0.35)'
            }`,
            color: positionStatus?.valid
              ? '#34d399'
              : positionStatus?.error || positionStatus?.code === 'NO_FACE_DETECTED' || positionStatus?.code === 'MULTIPLE_FACES_DETECTED'
              ? '#fb7185'
              : '#fbbf24',
          }}
        >
          {positionStatus?.valid ? <CheckCircle2 size={16} /> : <AlertCircle size={16} />}
          <span>
            {!currentUser
              ? 'Sign in to activate live circular positioning verification.'
              : capturing
              ? `Perform action now: ${challenge?.instructions || 'Blink and move head slightly'} (${captureProgress}/${requiredFrames})`
              : positionStatus?.message || 'Checking face position inside the circular guide…'}
          </span>
        </div>
      )}

      <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', textAlign: 'center' }}>
        Center one face inside the circle, start capture, and perform the challenge instructions during the 2-second burst.
      </p>
      <div style={{ display: 'flex', justifyContent: 'center', gap: '0.75rem' }}>
        {capturedFrames.length >= requiredFrames ? (
          <button type="button" className="btn btn-secondary" onClick={retake}>
            <RefreshCw size={16} /> Retake Frames
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            onClick={captureFrames}
            disabled={!canCapture}
          >
            <Camera size={16} /> {capturing ? `Capturing (${captureProgress}/${requiredFrames})…` : `Capture ${requiredFrames} Challenge Frames`}
          </button>
        )}
      </div>
    </div>
  );
}
