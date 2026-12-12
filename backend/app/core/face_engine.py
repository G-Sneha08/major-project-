import base64
import logging
import math
from typing import Optional, Tuple, Dict, Any, List, Sequence
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.app.common import Face

logger = logging.getLogger(__name__)

GUIDE_CENTER_X = 0.5
GUIDE_CENTER_Y = 0.5
GUIDE_RADIUS_FRACTION = 0.36  # Matches CSS circle height 72% (radius = 36% of min(w, h))
MIN_FACE_DIAMETER_RATIO = 0.30
MAX_FACE_DIAMETER_RATIO = 1.05
MIN_DET_SCORE = 0.50
MIN_FACE_QUALITY_SCORE = 0.45
MIN_CHALLENGE_FRAMES = 10


class FacePositioningError(ValueError):
    """Raised when face detection, circular positioning, or quality validation fails."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class ActiveChallengeError(ValueError):
    """Raised when a face active-liveness challenge sequence fails verification."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

class FaceEngine:
    _instance: Optional["FaceEngine"] = None
    app: Optional[FaceAnalysis] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(FaceEngine, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        logger.info("Initializing InsightFace buffalo_l ArcFace engine...")
        try:
            self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            self.app.prepare(ctx_id=-1, det_size=(320, 320))
            logger.info("InsightFace engine successfully prepared.")
        except Exception as e:
            logger.warning("Failed to initialize InsightFace engine: %s. Will retry on demand.", e)
            self.app = None

    @staticmethod
    def decode_base64_image(image_base64: str) -> np.ndarray:
        """Decode base64 string or data URL to OpenCV BGR image."""
        if "," in image_base64:
            # Strip data:image/...;base64, prefix
            image_base64 = image_base64.split(",", 1)[1]
        image_bytes = base64.b64decode(image_base64)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image from base64 string.")
        return img

    @staticmethod
    def read_image_bytes(image_bytes: bytes) -> np.ndarray:
        """Decode image bytes into OpenCV BGR format."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes.")
        return img

    @staticmethod
    def extract_frame_from_video(video_path: str, frame_fraction: float = 0.5) -> Optional[np.ndarray]:
        """Extract frame from video file (default middle frame as in baseline)."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_frame = max(0, int(total_frames * frame_fraction))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        cap.release()
        return frame if ret else None

    @staticmethod
    def compute_quality_metrics(img: np.ndarray, face_bbox: np.ndarray, det_score: float) -> float:
        """
        Estimate face quality based on detection confidence, sharpness (Laplacian variance),
        brightness uniformity and relative face resolution.
        Returns a normalized score between 0.0 and 1.0.
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness via Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(1.0, laplacian_var / 300.0)
        
        # 2. Illumination / Brightness
        mean_brightness = float(np.mean(gray))
        # Ideal range roughly 80 - 180
        if 80 <= mean_brightness <= 180:
            brightness_score = 1.0
        else:
            diff = min(abs(mean_brightness - 80), abs(mean_brightness - 180))
            brightness_score = max(0.2, 1.0 - (diff / 80.0))
            
        # 3. Relative face size
        x1, y1, x2, y2 = face_bbox
        face_area = max(0, (x2 - x1) * (y2 - y1))
        total_area = h * w
        face_ratio = face_area / (total_area + 1e-6)
        size_score = min(1.0, face_ratio / 0.15)  # Ideal if face is at least 15% of frame
        
        # Weighted combination
        quality = (
            0.40 * float(det_score) +
            0.25 * sharpness_score +
            0.20 * brightness_score +
            0.15 * size_score
        )
        return float(np.clip(quality, 0.0, 1.0))

    def _detect_faces_with_landmarks(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run face detection + 5-point landmarks without invoking ArcFace embedding extraction.
        Falls back to app.get() only if a test stub omits det_model.
        """
        if self.app is None:
            self._initialize_model()
        if self.app is None:
            raise RuntimeError("InsightFace face detection model is unavailable.")

        det_model = getattr(self.app, "det_model", None)
        if det_model is not None and callable(getattr(det_model, "detect", None)):
            bboxes, kpss = det_model.detect(img, max_num=0, metric="default")
            faces: List[Dict[str, Any]] = []
            if bboxes is not None and len(bboxes) > 0:
                for idx in range(bboxes.shape[0]):
                    bbox = bboxes[idx, 0:4]
                    det_score = float(bboxes[idx, 4])
                    kps = kpss[idx] if kpss is not None else None
                    faces.append({"bbox": bbox, "det_score": det_score, "kps": kps})
            return faces

        detected = self.app.get(img)
        return [
            {
                "bbox": np.asarray(f.bbox, dtype=np.float32),
                "det_score": float(getattr(f, "det_score", 1.0)),
                "kps": getattr(f, "kps", None),
            }
            for f in detected
        ]

    @staticmethod
    def _circle_geometry(width: int, height: int) -> Tuple[float, float, float]:
        cx = width * GUIDE_CENTER_X
        cy = height * GUIDE_CENTER_Y
        radius = min(width, height) * GUIDE_RADIUS_FRACTION
        return cx, cy, radius

    def validate_face_in_guide(
        self,
        img: np.ndarray,
        *,
        enforce_circle: bool = True,
        min_quality: float = MIN_FACE_QUALITY_SCORE,
    ) -> Dict[str, Any]:
        """
        Verify exactly one face is detected, inside the circular guide (when enforced),
        properly sized, and meets minimum quality without running ArcFace identity matching.
        """
        if img is None or img.size == 0 or img.ndim < 2:
            raise FacePositioningError("INVALID_LIVENESS_INPUT", "Image frame is empty or invalid.")

        height, width = img.shape[:2]
        cx, cy, radius = self._circle_geometry(width, height)
        circle_norm = {
            "cx": GUIDE_CENTER_X,
            "cy": GUIDE_CENTER_Y,
            "rx": round(radius / max(1, width), 4),
            "ry": round(radius / max(1, height), 4),
        }

        try:
            raw_faces = self._detect_faces_with_landmarks(img)
        except Exception as exc:
            raise RuntimeError(f"Face detection unavailable: {exc}") from exc

        faces = [f for f in raw_faces if float(f.get("det_score", 0.0)) >= MIN_DET_SCORE]
        if len(faces) == 0:
            raise FacePositioningError(
                "NO_FACE_DETECTED",
                "No face detected. Position your face clearly inside the circle.",
                {"face_count": 0, "circle_norm": circle_norm},
            )
        if len(faces) > 1:
            raise FacePositioningError(
                "MULTIPLE_FACES_DETECTED",
                f"Multiple faces detected ({len(faces)}). Ensure only one person is visible.",
                {"face_count": len(faces), "circle_norm": circle_norm},
            )

        face = faces[0]
        bbox = np.asarray(face["bbox"], dtype=np.float32)
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        det_score = float(face["det_score"])
        face_w = max(0.0, x2 - x1)
        face_h = max(0.0, y2 - y1)
        face_cx = (x1 + x2) / 2.0
        face_cy = (y1 + y2) / 2.0

        bbox_norm = {
            "x1": round(max(0.0, min(1.0, x1 / max(1, width))), 4),
            "y1": round(max(0.0, min(1.0, y1 / max(1, height))), 4),
            "x2": round(max(0.0, min(1.0, x2 / max(1, width))), 4),
            "y2": round(max(0.0, min(1.0, y2 / max(1, height))), 4),
        }

        if enforce_circle:
            if (
                x1 < 2.0
                or y1 < 2.0
                or x2 > width - 2.0
                or y2 > height - 2.0
            ):
                raise FacePositioningError(
                    "FACE_PARTIALLY_OUTSIDE_GUIDE",
                    "Your face is cut off at the frame edge. Move back and center your face in the circle.",
                    {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                )

            guide_diameter = 2.0 * radius
            max_dim = max(face_w, face_h)
            if max_dim < guide_diameter * MIN_FACE_DIAMETER_RATIO:
                raise FacePositioningError(
                    "FACE_TOO_SMALL",
                    "Face is too far from the camera. Move closer so your face fills the circle.",
                    {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                )
            if max_dim > guide_diameter * MAX_FACE_DIAMETER_RATIO:
                raise FacePositioningError(
                    "FACE_TOO_LARGE",
                    "Face is too close to the camera. Move slightly back to fit inside the circle.",
                    {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                )

            center_dist = math.hypot(face_cx - cx, face_cy - cy)
            if center_dist > radius * 0.45:
                raise FacePositioningError(
                    "FACE_OUTSIDE_GUIDE",
                    "Face is off-center. Move your face into the center of the circle.",
                    {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                )

            kps = face.get("kps")
            if kps is not None:
                kps_arr = np.asarray(kps, dtype=np.float32)
                for px, py in kps_arr:
                    if math.hypot(float(px) - cx, float(py) - cy) > radius * 0.92:
                        raise FacePositioningError(
                            "FACE_PARTIALLY_OUTSIDE_GUIDE",
                            "Part of your face is outside the circle. Keep eyes, nose, and mouth inside the guide.",
                            {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                        )

            # Ensure core face box corners/edges stay reasonably within the permitted circle
            allowed_half_w = radius * 1.05
            allowed_half_h = radius * 1.15
            if (
                abs(x1 - cx) > allowed_half_w
                or abs(x2 - cx) > allowed_half_w
                or abs(y1 - cy) > allowed_half_h
                or abs(y2 - cy) > allowed_half_h
            ):
                raise FacePositioningError(
                    "FACE_PARTIALLY_OUTSIDE_GUIDE",
                    "Face extends outside the circle. Center your face inside the circular guide.",
                    {"face_count": 1, "bbox_norm": bbox_norm, "circle_norm": circle_norm},
                )

        quality_score = self.compute_quality_metrics(img, bbox, det_score)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray))
        quality_reasons = []
        if laplacian_var < 12.0:
            quality_reasons.append("image is too blurry or lacks detail")
        if mean_brightness < 30.0:
            quality_reasons.append("lighting is too dark")
        elif mean_brightness > 235.0:
            quality_reasons.append("image is overexposed")
        if quality_score < min_quality or quality_reasons:
            reason_text = ", ".join(quality_reasons) if quality_reasons else "poor lighting, blur, or small face"
            raise FacePositioningError(
                "FACE_QUALITY_TOO_LOW",
                f"Face image quality is too low ({reason_text}). Adjust lighting and hold steady.",
                {
                    "face_count": 1,
                    "quality_score": round(quality_score, 4),
                    "det_score": round(det_score, 4),
                    "bbox_norm": bbox_norm,
                    "circle_norm": circle_norm,
                },
            )

        return {
            "valid": True,
            "code": "POSITION_OK",
            "message": "Face is centered inside the circle with acceptable quality.",
            "face_count": 1,
            "quality_score": round(quality_score, 4),
            "det_score": round(det_score, 4),
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "kps": np.asarray(face["kps"], dtype=np.float32).tolist() if face.get("kps") is not None else None,
            "bbox_norm": bbox_norm,
            "circle_norm": circle_norm,
        }

    @staticmethod
    def _eye_aspect_ratio(pts: np.ndarray) -> float:
        a = float(np.linalg.norm(pts[1] - pts[5]))
        b = float(np.linalg.norm(pts[2] - pts[4]))
        c = float(np.linalg.norm(pts[0] - pts[3]))
        return float((a + b) / (2.0 * max(c, 1e-6)))

    def analyze_frame_landmarks(
        self,
        img: np.ndarray,
        detection: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Extract 3D landmarks/head pose and eye aspect ratio without invoking ArcFace recognition.
        """
        if self.app is None:
            self._initialize_model()
        if self.app is None:
            raise RuntimeError("InsightFace engine is unavailable.")

        lmk_model = getattr(self.app, "models", {}).get("landmark_3d_68")
        if lmk_model is None or not callable(getattr(lmk_model, "get", None)):
            raise RuntimeError("InsightFace 3D landmark model (landmark_3d_68) is unavailable.")

        if detection is None or detection.get("bbox") is None:
            faces = [f for f in self._detect_faces_with_landmarks(img) if float(f.get("det_score", 0.0)) >= MIN_DET_SCORE]
            if len(faces) == 0:
                raise FacePositioningError("NO_FACE_DETECTED", "No face detected during active challenge frame.")
            if len(faces) > 1:
                raise FacePositioningError("MULTIPLE_FACES_DETECTED", "Multiple faces detected during active challenge.")
            detection = faces[0]

        bbox = np.asarray(detection["bbox"], dtype=np.float32)
        raw_kps = detection.get("kps")
        kps = np.asarray(raw_kps, dtype=np.float32) if raw_kps is not None else None
        det_score = float(detection.get("det_score", 1.0))
        face_obj = Face(bbox=bbox, kps=kps, det_score=det_score)
        lmk3d = lmk_model.get(img, face_obj)
        pose = np.asarray(face_obj.get("pose", [0.0, 0.0, 0.0]), dtype=np.float32)

        right_eye = np.asarray(lmk3d[36:42, :2], dtype=np.float32)
        left_eye = np.asarray(lmk3d[42:48, :2], dtype=np.float32)
        ear_right = self._eye_aspect_ratio(right_eye)
        ear_left = self._eye_aspect_ratio(left_eye)
        mean_ear = (ear_right + ear_left) / 2.0

        # Fallback nose-to-eye asymmetry metric using 68-pt landmarks (30=nose tip, 36/45 outer eyes)
        outer_r = np.asarray(lmk3d[36, :2], dtype=np.float32)
        outer_l = np.asarray(lmk3d[45, :2], dtype=np.float32)
        nose_tip = np.asarray(lmk3d[30, :2], dtype=np.float32)
        eye_mid_x = float((outer_r[0] + outer_l[0]) / 2.0)
        iod = max(float(np.linalg.norm(outer_l - outer_r)), 1.0)
        nose_offset_norm = float((float(nose_tip[0]) - eye_mid_x) / iod)

        return {
            "bbox": [float(v) for v in bbox[:4]],
            "det_score": det_score,
            "ear": float(mean_ear),
            "ear_left": float(ear_left),
            "ear_right": float(ear_right),
            "pitch": float(pose[0]),
            "yaw": float(pose[1]),
            "roll": float(pose[2]),
            "nose_offset_norm": nose_offset_norm,
        }

    def validate_active_face_challenge(
        self,
        frames_bgr: Sequence[np.ndarray],
        required_actions: Sequence[str],
        frame_validations: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Verify temporal non-static motion and server-specified blink / head-turn / nod actions.
        Runs only detection + 3D landmarks (never ArcFace recognition).
        """
        if len(frames_bgr) < MIN_CHALLENGE_FRAMES:
            raise ActiveChallengeError(
                "CHALLENGE_INSUFFICIENT_FRAMES",
                f"At least {MIN_CHALLENGE_FRAMES} sequential frames are required for active liveness verification.",
                {"frames_received": len(frames_bgr), "required_frames": MIN_CHALLENGE_FRAMES},
            )

        # 1. Anti-static-photo / duplicate-frame pixel delta check
        small_grays = [
            cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame,
                (160, 120),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            for frame in frames_bgr
        ]
        pixel_deltas = [
            float(np.mean(np.abs(small_grays[idx] - small_grays[idx - 1])))
            for idx in range(1, len(small_grays))
        ]
        max_pixel_delta = max(pixel_deltas) if pixel_deltas else 0.0
        if max_pixel_delta < 1.0:
            raise ActiveChallengeError(
                "CHALLENGE_STATIC_FRAMES",
                "Submitted frames are static or identical. Live facial movement is required.",
                {"max_pixel_delta": round(max_pixel_delta, 4)},
            )

        validations = list(frame_validations) if frame_validations is not None else [None] * len(frames_bgr)
        analyses = [
            self.analyze_frame_landmarks(frame, det)
            for frame, det in zip(frames_bgr, validations)
        ]

        ears = [item["ear"] for item in analyses]
        yaws = [item["yaw"] for item in analyses]
        pitches = [item["pitch"] for item in analyses]
        nose_offsets = [item["nose_offset_norm"] for item in analyses]

        baseline_yaw = float(np.mean(yaws[:2]))
        baseline_pitch = float(np.mean(pitches[:2]))
        baseline_nose = float(np.mean(nose_offsets[:2]))
        open_ear_ref = float(np.percentile(ears, 85))
        min_ear = float(min(ears))
        ear_drop = open_ear_ref - min_ear
        yaw_span = float(max(yaws) - min(yaws))
        pitch_span = float(max(pitches) - min(pitches))

        if yaw_span < 2.0 and pitch_span < 2.0 and ear_drop < 0.025:
            raise ActiveChallengeError(
                "CHALLENGE_STATIC_FRAMES",
                "No natural blink or 3D head movement detected (static photo rejected).",
                {
                    "yaw_span": round(yaw_span, 2),
                    "pitch_span": round(pitch_span, 2),
                    "ear_drop": round(ear_drop, 4),
                    "max_pixel_delta": round(max_pixel_delta, 4),
                },
            )

        action_results: Dict[str, Any] = {}
        failed_reasons: List[str] = []

        for action in required_actions:
            if action == "blink":
                min_idx = int(np.argmin(ears))
                pre_open = max(ears[:min_idx + 1]) if min_idx > 0 else ears[0]
                post_open = max(ears[min_idx:]) if min_idx < len(ears) - 1 else ears[-1]
                has_recovery = (max(pre_open, post_open) - min_ear) >= 0.055 and (
                    (pre_open - min_ear) >= 0.03 or (post_open - min_ear) >= 0.03
                )
                blink_ok = (
                    open_ear_ref >= 0.18
                    and ear_drop >= 0.055
                    and (min_ear <= open_ear_ref * 0.78 or min_ear <= 0.22)
                    and has_recovery
                )
                action_results["blink"] = {
                    "passed": blink_ok,
                    "open_ear_ref": round(open_ear_ref, 4),
                    "min_ear": round(min_ear, 4),
                    "ear_drop": round(ear_drop, 4),
                }
                if not blink_ok:
                    failed_reasons.append("Eye blink was not detected cleanly")
            elif action == "turn_left":
                left_delta = float(max(yaws) - baseline_yaw)
                right_delta = float(baseline_yaw - min(yaws))
                nose_left_delta = float(max(nose_offsets) - baseline_nose)
                turn_ok = (left_delta >= 10.0 or (left_delta >= 7.5 and nose_left_delta >= 0.05)) and (
                    left_delta >= right_delta * 0.75
                )
                action_results["turn_left"] = {
                    "passed": turn_ok,
                    "left_yaw_delta": round(left_delta, 2),
                    "nose_left_delta": round(nose_left_delta, 4),
                }
                if not turn_ok:
                    failed_reasons.append(
                        "Turn head slightly right was seen instead of left"
                        if right_delta > left_delta + 4.0
                        else "Left head turn was not sufficient"
                    )
            elif action == "turn_right":
                right_delta = float(baseline_yaw - min(yaws))
                left_delta = float(max(yaws) - baseline_yaw)
                nose_right_delta = float(baseline_nose - min(nose_offsets))
                turn_ok = (right_delta >= 10.0 or (right_delta >= 7.5 and nose_right_delta >= 0.05)) and (
                    right_delta >= left_delta * 0.75
                )
                action_results["turn_right"] = {
                    "passed": turn_ok,
                    "right_yaw_delta": round(right_delta, 2),
                    "nose_right_delta": round(nose_right_delta, 4),
                }
                if not turn_ok:
                    failed_reasons.append(
                        "Turn head slightly left was seen instead of right"
                        if left_delta > right_delta + 4.0
                        else "Right head turn was not sufficient"
                    )
            elif action == "nod":
                pitch_delta = float(max(abs(p - baseline_pitch) for p in pitches))
                nod_ok = pitch_span >= 8.5 and pitch_delta >= 6.5
                action_results["nod"] = {
                    "passed": nod_ok,
                    "pitch_span": round(pitch_span, 2),
                    "pitch_delta": round(pitch_delta, 2),
                }
                if not nod_ok:
                    failed_reasons.append("Head nod movement was not sufficient")
            else:
                failed_reasons.append(f"Unsupported challenge action: {action}")

        if failed_reasons:
            raise ActiveChallengeError(
                "CHALLENGE_ACTION_FAILED",
                "Active liveness challenge failed: " + "; ".join(failed_reasons) + ".",
                {
                    "actions_verified": action_results,
                    "max_pixel_delta": round(max_pixel_delta, 4),
                    "yaw_span": round(yaw_span, 2),
                    "pitch_span": round(pitch_span, 2),
                    "ear_drop": round(ear_drop, 4),
                },
            )

        # Select the most frontal, open-eyed frame for ArcFace embedding extraction
        open_threshold = min_ear + max(0.03, ear_drop * 0.4)
        candidate_indices = [idx for idx, ear_val in enumerate(ears) if ear_val >= open_threshold] or list(range(len(analyses)))
        best_frame_idx = min(
            candidate_indices,
            key=lambda idx: abs(analyses[idx]["yaw"]) + abs(analyses[idx]["pitch"]),
        )

        return {
            "passed": True,
            "best_frame_idx": int(best_frame_idx),
            "actions_verified": action_results,
            "max_pixel_delta": round(max_pixel_delta, 4),
            "yaw_span": round(yaw_span, 2),
            "pitch_span": round(pitch_span, 2),
            "ear_drop": round(ear_drop, 4),
        }

    def extract_face_embedding(self, img: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        Detect the primary face, extract aligned ArcFace 512-d embedding, and compute quality.
        
        Returns:
            embedding (np.ndarray): 512-d normalized float32 vector
            quality_score (float): quality estimate in [0, 1]
            metadata (dict): bbox, detection confidence, landmarks
        """
        if self.app is None:
            self._initialize_model()

        faces = self.app.get(img)
        if not faces:
            raise ValueError("No face detected in the provided image.")

        # Pick the largest face (as established in MSU_AVIS_Baseline.ipynb)
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        
        emb = face.embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 1e-10:
            emb = emb / norm
        else:
            raise ValueError("Extracted embedding has near-zero magnitude.")

        quality = self.compute_quality_metrics(img, face.bbox, face.det_score)

        metadata = {
            "bbox": [float(x) for x in face.bbox],
            "det_score": float(face.det_score),
            "kps": face.kps.tolist() if hasattr(face, "kps") and face.kps is not None else [],
            "gender": int(face.gender) if hasattr(face, "gender") and face.gender is not None else None,
            "age": int(face.age) if hasattr(face, "age") and face.age is not None else None,
        }

        return emb, quality, metadata

# Global singleton helper
face_engine = FaceEngine()
