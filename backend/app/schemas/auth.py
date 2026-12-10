from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    user_id: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=12, max_length=128)


class CurrentUserResponse(BaseModel):
    id: int
    user_id: str
    full_name: str
    email: Optional[str] = None
    csrf_token: str
    created_at: datetime
