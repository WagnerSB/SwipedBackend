"""
Rotas de autenticação:
    POST /auth/signup           - cadastro
    POST /auth/signin           - login, retorna JWT
    GET  /auth/me                - dados do usuário autenticado
    PUT  /auth/me                - atualiza nome/sobrenome/email/senha
    POST /auth/forgot-password  - envia código de 6 dígitos por email
    POST /auth/reset-password   - troca a senha usando o código
"""

import re
import secrets
import time
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, EmailStr, Field, field_validator
from pymongo.errors import DuplicateKeyError

from app.auth.dependencies import get_current_user
from app.auth.email import send_password_reset_code
from app.auth.security import create_access_token, hash_password, verify_password
from app.config import settings
from app.db.connection import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SignUpIn(BaseModel):
    firstName:  str       = Field(..., min_length=1, max_length=50)
    lastName:   str       = Field(..., min_length=1, max_length=50)
    username:   str       = Field(..., min_length=3, max_length=30)
    email:      EmailStr
    password:   str       = Field(..., min_length=6, max_length=128)

    @field_validator("username")
    @classmethod
    def username_alphanumeric(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_]+$", v):
            raise ValueError("Username deve conter apenas letras, números e _")
        return v.lower()

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if not any(c.isdigit() for c in v):
            raise ValueError("Senha deve conter ao menos um número")
        return v


class SignInIn(BaseModel):
    email:    EmailStr
    password: str


class AuthOut(BaseModel):
    token:     str
    tokenType: str = "bearer"
    userId:    str
    username:  str
    firstName: str
    lastName:  str
    email:     str


class MeOut(BaseModel):
    id:        str
    firstName: str
    lastName:  str
    username:  str
    email:     str
    createdAt: int


class UpdateMeIn(BaseModel):
    firstName:   str | None = Field(None, min_length=1, max_length=50)
    lastName:    str | None = Field(None, min_length=1, max_length=50)
    email:       EmailStr | None = None
    oldPassword: str | None = None
    newPassword: str | None = Field(None, min_length=6, max_length=128)


class ForgotPasswordIn(BaseModel):
    email: EmailStr


class ForgotPasswordOut(BaseModel):
    message: str


class ResetPasswordIn(BaseModel):
    email:       EmailStr
    code:        str = Field(..., pattern=r"^\d{6}$", description="Código de 6 dígitos recebido por email")
    newPassword: str = Field(..., min_length=6, max_length=128)

    @field_validator("newPassword")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if not any(c.isdigit() for c in v):
            raise ValueError("Senha deve conter ao menos um número")
        return v


# ---------------------------------------------------------------------------
# Rotas
# ---------------------------------------------------------------------------

@router.post("/signup", response_model=AuthOut, status_code=201)
async def signup(
    body: SignUpIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Cadastra um novo usuário.
    Retorna o JWT imediatamente - o usuário já fica logado após o cadastro.
    """
    doc = {
        "firstName":  body.firstName,
        "lastName":   body.lastName,
        "username":   body.username,
        "email":      body.email.lower(),
        "password":   hash_password(body.password),
        "createdAt":  int(time.time()),
    }

    try:
        result = await db.users.insert_one(doc)
    except DuplicateKeyError as e:
        # Descobre qual campo duplicou para dar mensagem clara
        detail = "Email já cadastrado." if "email" in str(e) else "Username já em uso."
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)

    user_id = str(result.inserted_id)
    token   = create_access_token(user_id)

    return AuthOut(
        token=token,
        userId=user_id,
        username=body.username,
        firstName=body.firstName,
        lastName=body.lastName,
        email=body.email.lower(),
    )


@router.post("/signin", response_model=AuthOut)
async def signin(
    body: SignInIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Autentica o usuário com email + senha.
    Retorna o JWT para ser usado nas próximas requisições:
        Authorization: Bearer <token>
    """
    user = await db.users.find_one({"email": body.email.lower()})

    # Mensagem genérica - não revela se o email existe ou não
    invalid = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Email ou senha incorretos.",
    )

    if not user:
        raise invalid

    if not verify_password(body.password, user["password"]):
        raise invalid

    user_id = str(user["_id"])
    token   = create_access_token(user_id)

    return AuthOut(
        token=token,
        userId=user_id,
        username=user["username"],
        firstName=user["firstName"],
        lastName=user["lastName"],
        email=user["email"],
    )


@router.get("/me", response_model=MeOut)
async def me(current_user: dict = Depends(get_current_user)):
    """Retorna os dados do usuário autenticado."""
    return MeOut(
        id=current_user["id"],
        firstName=current_user["firstName"],
        lastName=current_user["lastName"],
        username=current_user["username"],
        email=current_user["email"],
        createdAt=current_user.get("createdAt", 0),
    )


@router.put("/me", response_model=MeOut)
async def update_me(
    body: UpdateMeIn,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Atualiza dados do perfil.
    Para trocar a senha, envie oldPassword + newPassword.
    """
    changes: dict = {}

    if body.firstName:
        changes["firstName"] = body.firstName
    if body.lastName:
        changes["lastName"] = body.lastName
    if body.email:
        changes["email"] = body.email.lower()

    if body.newPassword:
        if not body.oldPassword:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Informe oldPassword para trocar a senha.",
            )
        # Busca senha atual do banco (get_current_user não retorna password)
        doc = await db.users.find_one(
            {"_id": ObjectId(current_user["id"])},
            projection={"password": 1},
        )
        if not verify_password(body.oldPassword, doc["password"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Senha atual incorreta.",
            )
        changes["password"] = hash_password(body.newPassword)

    if not changes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Nenhum campo para atualizar.")

    try:
        await db.users.update_one(
            {"_id": ObjectId(current_user["id"])},
            {"$set": changes},
        )
    except DuplicateKeyError as e:
        detail = "Email já em uso." if "email" in str(e) else "Conflito de dados."
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)

    # Retorna dados atualizados
    updated = await db.users.find_one(
        {"_id": ObjectId(current_user["id"])},
        projection={"password": 0},
    )
    return MeOut(
        id=str(updated["_id"]),
        firstName=updated["firstName"],
        lastName=updated["lastName"],
        username=updated["username"],
        email=updated["email"],
        createdAt=updated.get("createdAt", 0),
    )


@router.post("/forgot-password", response_model=ForgotPasswordOut)
async def forgot_password(
    body: ForgotPasswordIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Envia um código de 6 dígitos por email pra redefinir a senha.

    Resposta é sempre a mesma mensagem genérica, exista ou não o email
    cadastrado — evita que alguém use essa rota pra descobrir quais
    emails têm conta no sistema (enumeração de usuários).
    """
    generic = ForgotPasswordOut(
        message="Se esse email estiver cadastrado, você vai receber um código de recuperação em instantes."
    )

    user = await db.users.find_one({"email": body.email.lower()})
    if not user:
        return generic

    user_id = str(user["_id"])
    code    = f"{secrets.randbelow(1_000_000):06d}"  # secrets, não random: código não pode ser previsível
    now     = datetime.now(timezone.utc)

    # invalida qualquer código anterior ainda pendente desse usuário —
    # só o último código pedido vale
    await db.password_resets.delete_many({"userId": user_id, "used": False})

    await db.password_resets.insert_one({
        "userId":    user_id,
        "codeHash":  hash_password(code),  # nunca guarda o código em texto puro
        "attempts":  0,
        "used":      False,
        "createdAt": now,
        "expiresAt": now + timedelta(minutes=settings.password_reset_expire_minutes),
    })

    try:
        await send_password_reset_code(user["email"], code)
    except Exception:
        # não expõe detalhe de infraestrutura de email (host/porta/credencial) pro cliente
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Não foi possível enviar o email agora. Tente novamente em instantes.",
        )

    return generic


@router.post("/reset-password", response_model=ForgotPasswordOut)
async def reset_password(
    body: ResetPasswordIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Troca a senha usando o código de 6 dígitos enviado por POST /auth/forgot-password."""
    invalid = HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Código inválido ou expirado.",
    )

    user = await db.users.find_one({"email": body.email.lower()})
    if not user:
        raise invalid

    user_id = str(user["_id"])
    now     = datetime.now(timezone.utc)

    reset_doc = await db.password_resets.find_one(
        {"userId": user_id, "used": False, "expiresAt": {"$gt": now}},
        sort=[("createdAt", -1)],
    )
    if not reset_doc:
        raise invalid

    if reset_doc["attempts"] >= settings.password_reset_max_attempts:
        raise invalid

    if not verify_password(body.code, reset_doc["codeHash"]):
        await db.password_resets.update_one(
            {"_id": reset_doc["_id"]},
            {"$inc": {"attempts": 1}},
        )
        raise invalid

    await db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {"password": hash_password(body.newPassword)}},
    )
    await db.password_resets.update_one(
        {"_id": reset_doc["_id"]},
        {"$set": {"used": True}},
    )

    return ForgotPasswordOut(message="Senha redefinida com sucesso. Faça login com a nova senha.")
