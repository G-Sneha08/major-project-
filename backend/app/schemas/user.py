from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

StageState = Literal["NOT_STARTED", "IN_PROGRESS", "PASSED", "FAILED", "ERROR"]


class StageStatus(BaseModel):
    state: StageState
    message: str


class FaceChallengeResponse(BaseModel):
    challenge_id: str
    actions: List[str]
    instructions: str
    purpose: str
    expires_in_seconds: int
    required_frames: int = 12

class UserCreate(BaseModel):
    user_id: str = Field(..., min_length=2, max_length=64, description="Unique username or subject ID")
    full_name: str = Field(..., min_length=2, max_length=128, description="User's full name")
    email: Optional[str] = Field(None, max_length=128, description="Optional email address")
    password: str = Field(..., min_length=12, max_length=128, description="Account password")

class UserResponse(BaseModel):
    id: int
    user_id: str
    full_name: str
    email: Optional[str] = None
    created_at: datetime
    is_face_enrolled: bool = False
    is_voice_enrolled: bool = False

    class Config:
        from_attributes = True

class FaceEnrollRequest(BaseModel):
    user_id: str
    image_base64: Optional[str] = None

class FaceVerifyRequest(BaseModel):
    user_id: str
    image_base64: Optional[str] = None

class EnrollmentResponse(BaseModel):
    user_id: str
    modality: str
    status: str
    message: str
    quality_score: float
    embedding_dim: int = 512
    created_at: datetime
    liveness_score: float
    spoof_probability: float
    liveness_threshold: float
    liveness_model_key: str
    liveness_prediction: str
    pad_comparison: Optional[Dict[str, Any]] = None
    active_challenge: Optional[Dict[str, Any]] = None
    stages: Optional[Dict[str, StageStatus]] = None

class VerificationResponse(BaseModel):
    attempt_id: str
    user_id: str
    modality: str
    similarity_score: float
    threshold: float
    is_match: bool
    decision: str
    risk_level: str
    quality_score: float
    message: str
    timestamp: datetime
    liveness_status: Optional[str] = None
    pad_comparison: Optional[Dict[str, Any]] = None
    active_challenge: Optional[Dict[str, Any]] = None
    stages: Optional[Dict[str, StageStatus]] = None

class AuthLogResponse(BaseModel):
    id: int
    attempt_id: str
    user_id: str
    modality: str
    similarity_score: float
    threshold: float
    decision: str
    risk_level: str
    is_match: int
    quality_score: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True

class SystemStatusResponse(BaseModel):
    status: str
    project: str
    version: str
    database: str
    face_model: str
    face_model_ready: Optional[bool] = True
    voice_model: Optional[str] = None
    whisper_model: Optional[str] = None
    voice_model_ready: Optional[bool] = False
    models_ready: bool
    face_similarity_threshold: Optional[float] = None
    voice_similarity_threshold: Optional[float] = None
    encryption: Optional[str] = None
