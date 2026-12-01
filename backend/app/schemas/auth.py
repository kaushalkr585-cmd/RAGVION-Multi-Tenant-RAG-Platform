"""Pydantic v2 Schemas for Authentication, Session Refresh, Password Reset, & Google OAuth."""

from typing import Literal, Optional
from pydantic import BaseModel, EmailStr, Field, field_validator


def _validate_strong_password(value: str) -> str:
    if len(value) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if not any(c.isalpha() for c in value) or not any(c.isdigit() for c in value):
        raise ValueError("Password must contain at least one letter and one number.")
    return value


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def check_password_strength(cls, v: str) -> str:
        return _validate_strong_password(v)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class VerifyEmailRequest(BaseModel):
    token: str = Field(..., min_length=8)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=8)
    new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_new_password_strength(cls, v: str) -> str:
        return _validate_strong_password(v)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_changed_password_strength(cls, v: str) -> str:
        return _validate_strong_password(v)


class GoogleOAuthCallbackRequest(BaseModel):
    code: str = Field(..., min_length=4)
    state: str = Field(..., min_length=8)
    redirect_uri: Optional[str] = None


class AuthenticatedUserDTO(BaseModel):
    id: str
    name: str
    email: str
    auth_provider: str
    avatar_url: Optional[str] = None
    is_verified: bool
    default_workspace_id: Optional[str] = None


class AuthTokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_seconds: int
    user: AuthenticatedUserDTO
    verification_token_preview: Optional[str] = Field(
        default=None,
        description="Exposed only in non-production environments to test verification flows without SMTP",
    )
    redirect_to: Optional[str] = Field(
        default=None,
        description="Safe destination route preserved across OAuth login/sign-up flows",
    )


class MessageResponse(BaseModel):
    status: str
    message: str
    token_preview: Optional[str] = None
