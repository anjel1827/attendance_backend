import base64
import csv
import io
import json
import hashlib
import re
import os
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import secrets
import sqlite3
import smtplib
import ssl
from email.message import EmailMessage
from urllib.parse import urlsplit
from typing import Literal
from threading import Lock
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field
from werkzeug.security import check_password_hash, generate_password_hash
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)
SCHOOL_TIMEZONE = ZoneInfo(os.environ.get("LIVETRACE_SCHOOL_TIMEZONE", "Africa/Cairo"))
# Existing naive timestamps were written in the deployment server's timezone.
LEGACY_TIMEZONE = ZoneInfo(os.environ.get("LIVETRACE_LEGACY_TIMEZONE", "UTC"))
DEFAULT_LESSON_GRACE_MINUTES = 10


def parse_utc(value):
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=LEGACY_TIMEZONE)
    return instant.astimezone(timezone.utc)


def utc_iso(value):
    return parse_utc(value).isoformat(timespec="microseconds") if value else None


def utc_now():
    return datetime.now(timezone.utc)


def school_now():
    return utc_now().astimezone(SCHOOL_TIMEZONE)


def school_day(value):
    return parse_utc(value).astimezone(SCHOOL_TIMEZONE).date().isoformat() if value else None


def gate_instant(day, arrival):
    if not arrival:
        return None
    # Older daily rows contain a server-local time only; newer rows contain UTC instants.
    return utc_iso(arrival if len(arrival) >= 10 and arrival[4] == "-" else f"{day}T{arrival}")


def lesson_late(opened, arrived, grace_minutes):
    return int(bool(arrived) and parse_utc(arrived) > parse_utc(opened) + timedelta(minutes=grace_minutes))

PRIMARY_ADMIN = os.environ.get("LIVETRACE_ADMIN_EMAIL", "admin").strip().lower()
if PRIMARY_ADMIN != "admin" and (len(PRIMARY_ADMIN) > 100 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", PRIMARY_ADMIN)):
    raise RuntimeError("LIVETRACE_ADMIN_EMAIL must be a valid email address.")
DATABASE = Path(os.environ.get("LIVETRACE_DB", ROOT / "live_trace.db"))
app = FastAPI(title="Live Trace")
sessions = {}
PUBLIC_ORIGIN = os.environ.get("LIVETRACE_PUBLIC_ORIGIN", "").rstrip("/")
ALLOW_INSECURE_HTTP = os.environ.get("LIVETRACE_ALLOW_INSECURE_HTTP", "") == "1"
if PUBLIC_ORIGIN:
    parsed = urlsplit(PUBLIC_ORIGIN)
    allowed_schemes = {"https", "http"} if ALLOW_INSECURE_HTTP else {"https"}
    if parsed.scheme not in allowed_schemes or not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise RuntimeError("LIVETRACE_PUBLIC_ORIGIN must be HTTPS, or HTTP with LIVETRACE_ALLOW_INSECURE_HTTP=1.")
model_lock = Lock()
pipeline = None


@contextmanager
def database():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.create_function("utc_iso", 1, utc_iso, deterministic=True)
    db.create_function("school_day", 1, school_day, deterministic=True)
    db.create_function("gate_instant", 2, gate_instant, deterministic=True)
    db.create_function("lesson_late", 3, lesson_late, deterministic=True)
    try:
        with db:
            yield db
    finally:
        db.close()


with database() as db:
    db.executescript("""
        CREATE TABLE IF NOT EXISTS accounts (
            username TEXT PRIMARY KEY, password TEXT NOT NULL, role TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS invitations (
            token_hash TEXT PRIMARY KEY, email TEXT NOT NULL,
            expires TEXT NOT NULL, used TEXT
        );
        CREATE TABLE IF NOT EXISTS password_resets (
            token_hash TEXT PRIMARY KEY,
            email TEXT NOT NULL REFERENCES accounts(username),
            expires TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS students (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, grade TEXT NOT NULL,
            guardian TEXT REFERENCES accounts(username), enrolled TEXT NOT NULL, active INTEGER DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS photos (
            id INTEGER PRIMARY KEY, student TEXT REFERENCES students(id), image BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS vectors (
            student TEXT REFERENCES students(id), data BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attendance (
            student TEXT REFERENCES students(id), day TEXT, arrival TEXT, status TEXT,
            PRIMARY KEY(student,day)
        );
        CREATE TABLE IF NOT EXISTS invite_drafts (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL,
            scope TEXT NOT NULL, email TEXT, sent_at TEXT
        );
        CREATE TABLE IF NOT EXISTS lessons (
            id INTEGER PRIMARY KEY, title TEXT NOT NULL, grade TEXT NOT NULL,
            teacher TEXT NOT NULL, opened TEXT NOT NULL, closed TEXT
        );
        CREATE UNIQUE INDEX IF NOT EXISTS one_open_lesson_per_grade
            ON lessons(grade) WHERE closed IS NULL;
        CREATE TABLE IF NOT EXISTS camera_devices (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, grade TEXT NOT NULL,
            secret_hash TEXT NOT NULL UNIQUE, last_seen TEXT, revoked INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS lesson_roster (
            lesson INTEGER REFERENCES lessons(id), student TEXT REFERENCES students(id),
            arrived TEXT, PRIMARY KEY(lesson,student)
        );
        CREATE TABLE IF NOT EXISTS device_attendance_events (
            device INTEGER NOT NULL REFERENCES camera_devices(id),
            event_id TEXT NOT NULL, lesson INTEGER NOT NULL REFERENCES lessons(id),
            student TEXT NOT NULL REFERENCES students(id), detected_at TEXT NOT NULL,
            PRIMARY KEY(device,event_id)
        );
        CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY,
            lesson_grace_minutes INTEGER NOT NULL DEFAULT 10 CHECK(lesson_grace_minutes BETWEEN 0 AND 180));
    """)
    migrations = (
        ("accounts", "subjects", "TEXT NOT NULL DEFAULT ''"),
        ("invitations", "subjects", "TEXT NOT NULL DEFAULT ''"),
        ("invite_drafts", "subjects", "TEXT NOT NULL DEFAULT ''"),
        ("lessons", "subject", "TEXT NOT NULL DEFAULT ''"),
        ("lessons", "is_demo", "INTEGER NOT NULL DEFAULT 0"),
        ("accounts", "scope", "TEXT NOT NULL DEFAULT ''"),
        ("accounts", "enabled", "INTEGER NOT NULL DEFAULT 1"),
        ("invitations", "role", "TEXT NOT NULL DEFAULT 'parent'"),
        ("invitations", "scope", "TEXT NOT NULL DEFAULT ''"),
        ("camera_devices", "synced_version", "TEXT"),
        ("camera_devices", "synced_at", "TEXT"),
        ("settings", "lesson_grace_minutes", f"INTEGER NOT NULL DEFAULT {DEFAULT_LESSON_GRACE_MINUTES} CHECK(lesson_grace_minutes BETWEEN 0 AND 180)"),
        ("lessons", "grace_minutes", f"INTEGER NOT NULL DEFAULT {DEFAULT_LESSON_GRACE_MINUTES} CHECK(grace_minutes BETWEEN 0 AND 180)"),
    )
    for table, column, definition in migrations:
        if column not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
    # Older databases contain a required cutoff column. Retain that column for
    # compatibility, but do not use it to classify attendance.
    if "cutoff" in {row["name"] for row in db.execute("PRAGMA table_info(settings)")}:
        db.execute("INSERT OR IGNORE INTO settings(id,cutoff,lesson_grace_minutes) VALUES(1,?,?)", ("", DEFAULT_LESSON_GRACE_MINUTES))
    else:
        db.execute("INSERT OR IGNORE INTO settings(id,lesson_grace_minutes) VALUES(1,?)", (DEFAULT_LESSON_GRACE_MINUTES,))
    password = os.environ.get("LIVETRACE_ADMIN_PASSWORD")
    if password:
        if len(password) < 10:
            raise RuntimeError("LIVETRACE_ADMIN_PASSWORD must contain at least 10 characters.")
        existing = db.execute("SELECT role,password FROM accounts WHERE username=?", (PRIMARY_ADMIN,)).fetchone()
        if existing and existing["role"] != "admin":
            raise RuntimeError("Configured primary admin email is already assigned to a non-admin account.")
        if existing is None:
            db.execute("INSERT INTO accounts(username,password,role) VALUES(?, ?, 'admin')",
                       (PRIMARY_ADMIN, generate_password_hash(password)))
        elif not check_password_hash(existing["password"], password):
            db.execute("UPDATE accounts SET password=?,enabled=1 WHERE username=?",
                       (generate_password_hash(password), PRIMARY_ADMIN))
        else:
            db.execute("UPDATE accounts SET enabled=1 WHERE username=?", (PRIMARY_ADMIN,))
    if not db.execute("SELECT 1 FROM accounts WHERE username=? AND role='admin' AND enabled=1", (PRIMARY_ADMIN,)).fetchone():
        raise RuntimeError("Set LIVETRACE_ADMIN_PASSWORD for the configured primary administrator.")


@app.middleware("http")
async def request_limits(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if origin and origin not in {"http://localhost:3070", "http://127.0.0.1:3070", PUBLIC_ORIGIN}:
            return Response(status_code=403)
        if int(request.headers.get("content-length", "0")) > 24 * 1024 * 1024:
            return Response(status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def account(request, admin=False):
    session = sessions.get(request.cookies.get("live_trace_session"))
    if not session or session[2] < datetime.now().timestamp():
        raise HTTPException(401, "Please sign in.")
    with database() as db:
        user = db.execute("SELECT username,role,scope FROM accounts WHERE username=? AND enabled=1",
                          (session[0],)).fetchone()
    if not user:
        raise HTTPException(401, "Please sign in.")
    if admin and user["role"] != "admin":
        raise HTTPException(403, "Administrator access required.")
    return user["username"], user["role"], user["scope"]


def change_scope(db, role, raw_scope):
    scope = raw_scope.strip()
    if role == "teacher" and not scope:
        raise HTTPException(400, "Enter the teacher's exact class or grade.")
    if role in {"student", "parent"} and not db.execute(
        "SELECT 1 FROM students WHERE id=? AND active=1 AND grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27')", (scope,)
    ).fetchone():
        raise HTTPException(400, "Select an active student.")
    return scope if role in {"teacher", "student", "parent"} else ""


def parent_target(db, student_id, email):
    student_id = change_scope(db, "parent", student_id)
    child = db.execute("SELECT id,name,grade,guardian FROM students WHERE id=?", (student_id,)).fetchone()
    if child["guardian"] and child["guardian"] != email:
        raise HTTPException(409, "This student already has a different parent account. Update the student's parent assignment first.")
    return child


def assign_parent(db, student_id, email):
    child = parent_target(db, student_id, email)
    db.execute("UPDATE students SET guardian=NULL WHERE guardian=? AND id<>?", (email, child["id"]))
    db.execute("UPDATE students SET guardian=? WHERE id=?", (email, child["id"]))
    return child["id"]


def validate_guardian_assignment(db, guardian, student_id):
    if not guardian:
        return
    if not db.execute("SELECT 1 FROM accounts WHERE username=? AND role='parent'", (guardian,)).fetchone():
        raise HTTPException(400, "Parent account not found.")
    if db.execute("SELECT 1 FROM students WHERE guardian=? AND id<>?", (guardian, student_id)).fetchone():
        raise HTTPException(409, "This parent is already linked to another student. Use Accounts to change the linked student.")


def normalize_subjects(role, raw, required=True):
    if role != "teacher":
        return ""
    parts = list(dict.fromkeys(part.strip().lower() for part in re.split(r"[,|]", raw) if part.strip()))
    if len(parts)>10 or any(len(part)>80 for part in parts):
        raise HTTPException(400,"Enter up to ten valid subject names.")
    if required and not parts:
        raise HTTPException(400,"Assign at least one subject to this teacher.")
    return "|".join(parts)


def teacher_subjects(username):
    with database() as db:
        row=db.execute("SELECT subjects FROM accounts WHERE username=? AND role='teacher' AND enabled=1",(username,)).fetchone()
    return [value for value in row["subjects"].split("|") if value] if row else []


@app.get("/api/accounts")
def accounts(request: Request):
    account(request, True)
    with database() as db:
        result = [{**dict(row), "protected": row["username"] == PRIMARY_ADMIN} for row in db.execute(
            "SELECT username,role,scope,subjects,enabled FROM accounts ORDER BY role,username"
        )]
        for user in result:
            if user["role"] == "parent":
                children = [dict(row) for row in db.execute("SELECT id,name,grade,active FROM students WHERE guardian=? ORDER BY name", (user["username"],))]
                user["linked_students"] = children
                user["scope"] = children[0]["id"] if len(children) == 1 and children[0]["active"] else ""
        return result


class AccessUpdate(BaseModel):
    enabled: bool
    role: Literal["admin","manager","teacher","student","parent"] | None = None
    subjects: str | None = Field(default=None,max_length=400)
    scope: str = Field(default="", max_length=100)


@app.patch("/api/accounts/{username}")
def update_access(username: str, data: AccessUpdate, request: Request):
    operator, _, _ = account(request, True)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        user = db.execute("SELECT role,scope,subjects,enabled FROM accounts WHERE username=?", (username,)).fetchone()
        if not user:
            raise HTTPException(404, "Account not found.")
        if username == PRIMARY_ADMIN or username == operator:
            raise HTTPException(403, "The primary administrator and your own account are protected.")
        role = data.role or user["role"]
        if role == "parent":
            if data.scope.strip():
                scope = assign_parent(db, data.scope, username)
            elif not data.enabled and role == user["role"]:
                scope = user["scope"]
            else:
                raise HTTPException(400, "Select the student this parent can access.")
        else:
            scope = change_scope(db, role, data.scope) if data.enabled or role != user["role"] else user["scope"]
            if user["role"] == "parent":
                db.execute("UPDATE students SET guardian=NULL WHERE guardian=?", (username,))
        raw_subjects = data.subjects if data.subjects is not None else user["subjects"]
        subjects = normalize_subjects(role,raw_subjects,required=data.enabled)
        db.execute("UPDATE accounts SET enabled=?,role=?,scope=?,subjects=? WHERE username=?",
                   (data.enabled,role,scope,subjects,username))
    if not data.enabled or role != user["role"] or scope != user["scope"] or subjects != user["subjects"]:
        for token, session in list(sessions.items()):
            if session[0] == username:
                sessions.pop(token, None)
    return {}


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


@app.post("/api/login")
def login(data: Login, response: Response):
    with database() as db:
        user = db.execute("SELECT * FROM accounts WHERE username=?", (data.username.strip().lower(),)).fetchone()
    if not user or not user["enabled"] or not check_password_hash(user["password"], data.password):
        raise HTTPException(401, "Wrong username or password.")
    token = secrets.token_urlsafe(32)
    sessions[token] = (user["username"], user["role"], datetime.now().timestamp() + 28800)
    response.set_cookie("live_trace_session", token, httponly=True, samesite="strict", secure=PUBLIC_ORIGIN.startswith("https://"), max_age=28800)
    return {"role": user["role"]}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    sessions.pop(request.cookies.get("live_trace_session"), None)
    response.delete_cookie("live_trace_session")
    return {}


class InvitationRequest(BaseModel):
    email: str = Field(min_length=3, max_length=100)
    role: Literal["manager", "teacher", "student", "parent"] = "parent"
    subjects: str = Field(default="",max_length=400)
    scope: str = Field(default="", max_length=100)
    delivery: Literal["email", "link"] = "email"


class Activation(Login):
    token: str = Field(min_length=32, max_length=100)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def send_email(email, subject, body):
    host = os.environ.get("LIVETRACE_SMTP_HOST")
    sender = os.environ.get("LIVETRACE_SMTP_FROM")
    username = os.environ.get("LIVETRACE_SMTP_USER")
    password = os.environ.get("LIVETRACE_SMTP_PASSWORD")
    if not all((PUBLIC_ORIGIN, host, sender, username, password)):
        raise HTTPException(503, "Set the public HTTPS URL and administrator SMTP settings first.")
    message = EmailMessage()
    message["To"] = email
    message["From"] = sender
    message["Subject"] = subject
    message.set_content(body)
    try:
        with smtplib.SMTP(host, int(os.environ.get("LIVETRACE_SMTP_PORT", "587")), timeout=12) as client:
            client.starttls(context=ssl.create_default_context())
            client.login(username, password)
            client.send_message(message)
    except (smtplib.SMTPException, OSError, ValueError):
        raise HTTPException(502, "The email provider could not send the invitation.")


def send_invitation(email, token, student_name=None):
    context = f"Parent account for {student_name}.\n" if student_name else ""
    send_email(email, "Your Live Trace invitation",
               context + f"Activate your Live Trace account: {PUBLIC_ORIGIN}/#invite={token}\n"
               "This invitation expires in 24 hours and is valid once.")


@app.post("/api/password-reset")
def request_password_reset(data: InvitationRequest):
    email = data.email.strip().lower()
    now = datetime.now(timezone.utc)
    token = secrets.token_urlsafe(32)
    digest = token_hash(token)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM accounts WHERE username=? AND enabled=1 AND role!='admin'",
                          (email,)).fetchone():
            return {}
        if db.execute("SELECT 1 FROM password_resets WHERE email=? AND expires>?",
                      (email, (now + timedelta(minutes=28)).isoformat())).fetchone():
            return {}
        db.execute("DELETE FROM password_resets WHERE email=? OR expires<=?", (email, now.isoformat()))
        db.execute("INSERT INTO password_resets VALUES(?,?,?)",
                   (digest, email, (now + timedelta(minutes=30)).isoformat()))
    try:
        send_email(email, "Reset your Live Trace password",
                   f"Choose a new password: {PUBLIC_ORIGIN}/#reset={token}\n"
                   "This one-time link expires in 30 minutes.")
    except HTTPException:
        with database() as db:
            db.execute("DELETE FROM password_resets WHERE token_hash=?", (digest,))
    return {}


@app.post("/api/password-reset/complete")
def complete_password_reset(data: Activation):
    if len(data.password) < 10:
        raise HTTPException(400, "Use at least 10 password characters.")
    email = data.username.strip().lower()
    with database() as db:
        used = db.execute("DELETE FROM password_resets WHERE token_hash=? AND email=? AND expires>?",
                          (token_hash(data.token), email, datetime.now(timezone.utc).isoformat()))
        if not used.rowcount:
            raise HTTPException(400, "Reset link invalid, expired, or already used.")
        updated = db.execute("UPDATE accounts SET password=? WHERE username=? AND enabled=1 AND role!='admin'",
                             (generate_password_hash(data.password), email))
        if not updated.rowcount:
            raise HTTPException(400, "Reset link unavailable.")
        db.execute("DELETE FROM password_resets WHERE email=?", (email,))
    for token, session in list(sessions.items()):
        if session[0] == email:
            sessions.pop(token, None)
    return {}


@app.post("/api/invitations")
def invite(data: InvitationRequest, request: Request):
    account(request, True)
    email = data.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(400, "Enter a valid email address.")
    if not PUBLIC_ORIGIN:
        raise HTTPException(503, "Configure the public URL before creating invitations.")
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM accounts WHERE username=?", (email,)).fetchone():
            raise HTTPException(409, "This email already has an account.")
        db.execute("DELETE FROM invitations WHERE email=? AND used IS NULL", (email,))
        child = parent_target(db, data.scope, email) if data.role == "parent" else None
        scope = child["id"] if child else change_scope(db, data.role, data.scope)
        if child and db.execute("""
            SELECT 1 FROM invitations WHERE role='parent' AND scope=? AND email<>?
            AND used IS NULL AND expires>? LIMIT 1
        """, (scope, email, utc_iso(utc_now()))).fetchone():
            raise HTTPException(409, "This student already has a pending parent invitation.")
        subjects=normalize_subjects(data.role,data.subjects)
        db.execute("INSERT INTO invitations(token_hash,email,expires,role,scope,subjects) VALUES(?,?,?,?,?,?)",
                   (token_hash(token),email,expires,data.role,scope,subjects))
    if data.delivery == "link":
        return {"expires":expires, "email":email, "invite_url":f"{PUBLIC_ORIGIN}/#invite={token}"}
    try:
        send_invitation(email, token, child["name"] if child else None)
    except HTTPException:
        with database() as db:
            db.execute("DELETE FROM invitations WHERE token_hash=? AND used IS NULL", (token_hash(token),))
        raise
    return {"expires":expires, "email":email}


@app.post("/api/accounts/{username}/send-sign-in")
def send_existing_sign_in(username: str, request: Request):
    account(request,True)
    with database() as db:
        user=db.execute("SELECT username FROM accounts WHERE username=? AND enabled=1",(username,)).fetchone()
    if not user or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",username) or username.endswith(".test"):
        raise HTTPException(400,"An active account with a real email is required.")
    send_email(username,"Your Live Trace sign-in link",
               f"Open Live Trace: {PUBLIC_ORIGIN}/\nSign in with your existing email and password.")
    return {"email":username}


@app.get("/api/invite-drafts")
def invitation_drafts(request: Request):
    account(request,True)
    with database() as db:
        rows=db.execute("""
            SELECT d.*, CASE WHEN a.username IS NOT NULL AND a.role=d.role AND a.scope=d.scope
                THEN 'Activated'
                WHEN d.sent_at IS NOT NULL THEN 'Sent' ELSE 'Draft' END AS status
            FROM invite_drafts d LEFT JOIN accounts a ON a.username=d.email
            ORDER BY d.role,d.name
        """).fetchall()
    return [dict(row) for row in rows]


class DraftEmail(BaseModel):
    email: str = Field(min_length=3,max_length=100)


@app.put("/api/invite-drafts/{draft_id}")
def save_invite_draft(draft_id: str, data: DraftEmail, request: Request):
    account(request,True)
    email=data.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email):
        raise HTTPException(400,"Enter a valid email address.")
    with database() as db:
        draft=db.execute("SELECT email,sent_at FROM invite_drafts WHERE id=?",(draft_id,)).fetchone()
        if not draft:
            raise HTTPException(404,"Draft not found.")
        if draft["sent_at"] and draft["email"] != email:
            raise HTTPException(409,"A sent invitation cannot be reassigned here.")
        db.execute("UPDATE invite_drafts SET email=? WHERE id=?",(email,draft_id))
    return {}


@app.post("/api/invite-drafts/{draft_id}/send")
def send_invite_draft(draft_id: str, request: Request):
    account(request,True)
    with database() as db:
        draft=db.execute("SELECT * FROM invite_drafts WHERE id=?",(draft_id,)).fetchone()
    if not draft or not draft["email"]:
        raise HTTPException(400,"Save the recipient email before sending.")
    result=invite(InvitationRequest(email=draft["email"],role=draft["role"],scope=draft["scope"],subjects=draft["subjects"]),request)
    with database() as db:
        db.execute("UPDATE invite_drafts SET sent_at=? WHERE id=? AND email=?",
                   (datetime.now().isoformat(),draft_id,draft["email"]))
    return result


class InvitationLookup(BaseModel):
    token: str = Field(min_length=32,max_length=100)


@app.post("/api/activation-info")
def activation_info(data: InvitationLookup):
    now=datetime.now(timezone.utc).isoformat()
    with database() as db:
        invitation=db.execute("""
            SELECT email,role,scope FROM invitations
            WHERE token_hash=? AND expires>? AND used IS NULL
        """,(token_hash(data.token),now)).fetchone()
        if not invitation:
            raise HTTPException(400,"Invitation invalid, expired, or already used.")
        result = {"email": invitation["email"], "role": invitation["role"]}
        if invitation["role"] == "parent":
            child = parent_target(db, invitation["scope"], invitation["email"])
            result["student_name"] = child["name"]
        return result


@app.post("/api/activate")
def activate(data: Activation):
    if len(data.password) < 10:
        raise HTTPException(400, "Use at least 10 password characters.")
    email = data.username.strip().lower()
    now = datetime.now(timezone.utc).isoformat()
    digest = token_hash(data.token)
    password = generate_password_hash(data.password)
    with database() as db:
        result = db.execute("""
            UPDATE invitations SET used=?
            WHERE token_hash=? AND email=? AND expires>? AND used IS NULL
        """, (now, digest, email, now))
        if not result.rowcount:
            raise HTTPException(400, "Invitation invalid, expired, or already used.")
        try:
            invitation = db.execute("SELECT role,scope,subjects FROM invitations WHERE token_hash=?", (digest,)).fetchone()
            scope = change_scope(db, invitation["role"], invitation["scope"])
            subjects=normalize_subjects(invitation["role"],invitation["subjects"])
            db.execute("INSERT INTO accounts(username,password,role,scope,subjects) VALUES(?,?,?,?,?)",
                       (email,password,invitation["role"],scope,subjects))
            if invitation["role"] == "parent":
                assign_parent(db, scope, email)
        except sqlite3.IntegrityError:
            raise HTTPException(409, "This email already has an account.")
    return {}


def load_model():
    global pipeline
    if pipeline is None:
        from recognition.pipeline import RecognitionPipeline

        candidate = RecognitionPipeline(models_dir=str(ROOT / "recognition/models"))
        candidate.engine.load_model()
        candidate.liveness.load_models()
        candidate._initialized = True
        pipeline = candidate
    return pipeline


def read_image(raw):
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise HTTPException(400, "Each image must be under 8 MB.")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Invalid image.")
    return frame


def process_photos(photos):
    images, vectors = [], []
    with model_lock:
        model = load_model()
        for photo in photos:
            frame = read_image(photo.file.read(8 * 1024 * 1024 + 1))
            faces = model.engine.detect_faces(frame)
            if len(faces) != 1:
                raise HTTPException(400, "Every image must contain exactly one detectable face.")
            thumbnail_ratio = min(1, 640 / max(frame.shape[:2]))
            if thumbnail_ratio < 1:
                frame = cv2.resize(frame, None, fx=thumbnail_ratio, fy=thumbnail_ratio)
            success, jpeg = cv2.imencode(".jpg", frame)
            if not success:
                raise HTTPException(400, "Image could not be saved.")
            images.append(jpeg.tobytes())
            vectors.append(model.engine.extract_embedding(faces[0]).astype("float32").tobytes())
    return images, vectors


def save_photos(db, student_id, images, vectors):
    db.executemany("INSERT INTO vectors VALUES(?,?)", [(student_id, vector) for vector in vectors])
    db.executemany("INSERT INTO photos(student,image) VALUES(?,?)", [(student_id, image) for image in images])


@app.get("/api/students/{student_id}/photos")
def list_photos(student_id: str, request: Request):
    account(request, True)
    with database() as db:
        return [row[0] for row in db.execute("SELECT id FROM photos WHERE student=? ORDER BY id", (student_id,))]


@app.get("/api/photos/{photo_id}")
def view_photo(photo_id: int, request: Request):
    account(request, True)
    with database() as db:
        photo = db.execute("SELECT image FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not photo:
        raise HTTPException(404, "Photo not found.")
    return Response(photo[0], media_type="image/jpeg", headers={"Cache-Control":"private, no-store"})


@app.post("/api/students/{student_id}/refresh-face")
def refresh_face_templates(student_id: str, request: Request):
    account(request, True)
    with database() as db:
        if not db.execute("SELECT 1 FROM students WHERE id=? AND active=1",(student_id,)).fetchone():
            raise HTTPException(404,"Active student not found.")
        photos = db.execute("SELECT id,image FROM photos WHERE student=? ORDER BY id",(student_id,)).fetchall()
        count = db.execute("SELECT count(*) FROM vectors WHERE student=?",(student_id,)).fetchone()[0]
    ids = [row["id"] for row in photos]
    if not ids or count != len(ids):
        raise HTTPException(409,"Refresh requires a saved photo for every existing template.")
    vectors = []
    with model_lock:
        model = load_model()
        for photo in photos:
            faces = model.engine.detect_faces(read_image(photo["image"]))
            if len(faces)!=1:
                raise HTTPException(422,"A saved photo could not be reprocessed. Existing templates are unchanged.")
            vectors.append(model.engine.extract_embedding(faces[0]).astype("float32").tobytes())
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        current = [row["id"] for row in db.execute(
            "SELECT id FROM photos WHERE student=? ORDER BY id",(student_id,)
        )]
        if current != ids:
            raise HTTPException(409,"Photos changed during refresh. Try again.")
        db.execute("DELETE FROM vectors WHERE student=?",(student_id,))
        db.executemany("INSERT INTO vectors VALUES(?,?)",[(student_id,vector) for vector in vectors])
    return {"count":len(vectors)}


@app.post("/api/students/{student_id}/photos")
def append_photos(student_id: str, request: Request, photos: list[UploadFile] = File()):
    account(request, True)
    if not 1 <= len(photos) <= 10:
        raise HTTPException(400, "Upload 1 to 10 images at a time.")
    images, vectors = process_photos(photos)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM students WHERE id=? AND active=1", (student_id,)).fetchone():
            raise HTTPException(404, "Active student not found.")
        existing = db.execute("SELECT count(*) FROM vectors WHERE student=?", (student_id,)).fetchone()[0]
        if existing + len(vectors) > 30:
            raise HTTPException(400, "A student can have up to 30 face templates.")
        save_photos(db, student_id, images, vectors)
    return {}


@app.post("/api/students")
def register(request: Request, id: str = Form(), name: str = Form(), grade: str = Form(""),
             guardian: str = Form(""), photos: list[UploadFile] = File(default=[])):
    account(request, True)
    id, name, guardian = id.strip(), name.strip(), guardian.strip().lower()
    if not id or not name or len(id) > 40 or len(name) > 120 or len(grade) > 40 or not 1 <= len(photos) <= 10:
        raise HTTPException(400, "Provide a name, student ID, and 1 to 10 images.")
    images, vectors = process_photos(photos)
    try:
        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            validate_guardian_assignment(db, guardian, id)
            db.execute("INSERT INTO students VALUES(?,?,?,?,?,1)", (id, name, grade, guardian or None, school_now().date().isoformat()))
            save_photos(db, id, images, vectors)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Student ID already exists.")
    return {}


class StudentUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    grade: str = Field(max_length=40)
    guardian: str = Field(max_length=100)


@app.patch("/api/students/{student_id}")
def edit_student(student_id: str, data: StudentUpdate, request: Request):
    account(request, True)
    guardian = data.guardian.strip().lower()
    if not data.name.strip():
        raise HTTPException(400, "Enter a student name.")
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        validate_guardian_assignment(db, guardian, student_id)
        if not db.execute("UPDATE students SET name=?,grade=?,guardian=? WHERE id=? AND active=1",
                          (data.name.strip(), data.grade, guardian or None, student_id)).rowcount:
            raise HTTPException(404, "Student not found.")
    return {}


@app.delete("/api/students/{student_id}")
def archive(student_id: str, request: Request):
    account(request, True)
    with database() as db:
        db.execute("UPDATE students SET active=0 WHERE id=?", (student_id,))
        db.execute("DELETE FROM vectors WHERE student=?", (student_id,))
        db.execute("DELETE FROM photos WHERE student=?", (student_id,))
    return {}


DAILY_ATTENDANCE_CTE = """
WITH ranked_lesson_arrivals AS (
    SELECT r.student,school_day(r.arrived) AS day,utc_iso(r.arrived) AS arrival,
           CASE WHEN lesson_late(l.opened,r.arrived,l.grace_minutes) THEN 'Late' ELSE 'Present' END AS status,
           row_number() OVER (PARTITION BY r.student,school_day(r.arrived)
                              ORDER BY utc_iso(r.arrived),l.id) AS position
    FROM lesson_roster r JOIN lessons l ON l.id=r.lesson
    WHERE l.is_demo=0 AND r.arrived IS NOT NULL
), lesson_arrivals AS (
    SELECT student,day,arrival,status FROM ranked_lesson_arrivals WHERE position=1
), ranked_gate_records AS (
    SELECT a.student,coalesce(school_day(gate_instant(a.day,a.arrival)),a.day) AS day,
           gate_instant(a.day,a.arrival) AS arrival,
           CASE WHEN a.status='Late' THEN CASE WHEN a.arrival IS NOT NULL THEN 'Present' END ELSE a.status END AS status,
           row_number() OVER (PARTITION BY a.student,coalesce(school_day(gate_instant(a.day,a.arrival)),a.day)
                              ORDER BY CASE WHEN a.arrival IS NOT NULL AND a.status IN ('Present','Late') THEN 0 ELSE 1 END,
                              gate_instant(a.day,a.arrival),a.day) AS position
    FROM attendance a
), gate_records AS (
    SELECT student,day,arrival,status FROM ranked_gate_records WHERE position=1
), daily_attendance AS (
    SELECT l.student,l.day,l.arrival,l.status FROM lesson_arrivals l
    UNION ALL
    SELECT a.student,a.day,a.arrival,a.status FROM gate_records a
    WHERE NOT EXISTS (
        SELECT 1 FROM lesson_arrivals l
        WHERE a.student=l.student AND a.day=l.day
    )
)
"""


@app.get("/api/dashboard")
def dashboard(request: Request, day: date | None = None):
    username, role, scope = account(request)
    current = school_now()
    day = day or current.date()
    day_text = day.isoformat()
    with database() as db:
        db.execute("BEGIN")
        policy = db.execute("SELECT lesson_grace_minutes FROM settings WHERE id=1").fetchone()
        children = [dict(row) for row in db.execute("""
            SELECT id,name,grade FROM students WHERE guardian=? AND active=1
            AND grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27') ORDER BY name
        """, (username,))] if role == "parent" else []
        students = [] if role=='teacher' else db.execute(DAILY_ATTENDANCE_CTE + """
            SELECT s.id,s.name,s.grade,s.guardian,s.active,a.arrival,a.status
            FROM students s LEFT JOIN daily_attendance a ON s.id=a.student AND a.day=?
            WHERE s.enrolled<=? AND (s.active=1 OR a.day IS NOT NULL)
              AND s.grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27')
              AND (? IN ('admin','manager') OR (?='parent' AND s.guardian=?)
                   OR (?='teacher' AND s.grade=?) OR (?='student' AND s.id=?)) ORDER BY s.name
        """, (day_text, day_text, role, role, username, role, scope, role, scope)).fetchall()
        history = [] if role=='teacher' else db.execute(DAILY_ATTENDANCE_CTE + """
            SELECT a.day,a.status,count(*) AS count FROM daily_attendance a
            JOIN students s ON s.id=a.student
            WHERE a.day BETWEEN date(?,'-29 days') AND ?
              AND s.grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27')
              AND (? IN ('admin','manager') OR (?='parent' AND s.guardian=?)
                   OR (?='teacher' AND s.grade=?) OR (?='student' AND s.id=?))
            GROUP BY a.day,a.status ORDER BY a.day
        """, (day_text, day_text, role, role, username, role, scope, role, scope)).fetchall()
        activity = [] if role=='teacher' else db.execute(DAILY_ATTENDANCE_CTE + """
            SELECT a.day,a.arrival,a.status,s.name FROM daily_attendance a
            JOIN students s ON s.id=a.student
            WHERE a.day=? 
              AND s.grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27')
              AND (? IN ('admin','manager') OR (?='parent' AND s.guardian=?)
                   OR (?='teacher' AND s.grade=?) OR (?='student' AND s.id=?))
            ORDER BY a.arrival,s.name
        """, (day_text, role, role, username, role, scope, role, scope)).fetchall()
    missing = "Absent" if day < current.date() or (day == current.date() and current.time() >= time(15)) else "Pending"
    rows = [{**dict(s), "guardian": s["guardian"] if role == "admin" else None,
             "status": s["status"] or missing} for s in students]
    return {"role": role, "username": username, "day": day_text, "today": current.date().isoformat(), "lesson_grace_minutes": policy["lesson_grace_minutes"], "school_timezone": SCHOOL_TIMEZONE.key, "linked_students": children, "rows": rows, "history": [dict(h) for h in history], "activity": [dict(entry) for entry in activity]}


class AttendancePolicy(BaseModel):
    lesson_grace_minutes: int = Field(ge=0, le=180)


@app.put("/api/settings")
def settings(data: AttendancePolicy, request: Request):
    account(request, True)
    with database() as db:
        db.execute("UPDATE settings SET lesson_grace_minutes=? WHERE id=1", (data.lesson_grace_minutes,))
    return {}


class Frame(BaseModel):
    image: str = Field(max_length=12_000_000)


@app.post("/api/check-in")
def check_in(data: Frame, request: Request):
    account(request, True)
    with database() as db:
        entries = db.execute("SELECT student,data FROM vectors JOIN students ON id=student WHERE active=1").fetchall()
    return record(match_camera_face(data, entries))


def match_camera_face(data, entries):
    try:
        raw = base64.b64decode(data.image.split(",", 1)[-1], validate=True)
    except ValueError:
        raise HTTPException(400, "Invalid image encoding.")
    frame = read_image(raw)
    if not entries:
        raise HTTPException(400, "Register a student first.")
    with model_lock:
        model = load_model()
        model.matcher.fit_arrays(
            np.stack([np.frombuffer(row["data"], dtype=np.float32) for row in entries]),
            [row["student"] for row in entries],
        )
        results = model.process_frame(frame)
    if len(results) != 1 or not results[0].match.matched or not results[0].liveness.is_live:
        raise HTTPException(422, "One live, enrolled face is required.")
    return results[0].match.name


def record(student_id, grade=None):
    current = school_now()
    with database() as db:
        student = db.execute("SELECT name FROM students WHERE id=? AND active=1 AND (? IS NULL OR grade=?)",
                             (student_id, grade, grade)).fetchone()
        if not student:
            raise HTTPException(404, "Active student not found.")
        status = "Present"
        inserted = db.execute("INSERT OR IGNORE INTO attendance VALUES(?,?,?,?)",
                              (student_id, current.date().isoformat(), utc_iso(current), status)).rowcount
    return {"message": f"{student['name']} · {status}" if inserted else f"{student['name']} already recorded today."}


@app.post("/api/manual/{student_id}")
def manual(student_id: str, request: Request):
    _, role, scope = account(request)
    if role != "admin":
        raise HTTPException(403, "Teachers record attendance inside their assigned lessons.")
    return record(student_id, grade=scope if role == "teacher" else None)


class LessonInput(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    subject: str = Field(default="", max_length=80)
    grade: str = Field(default="", max_length=40)


def lesson_visibility(role, scope, user):
    return """
        (? IN ('admin','manager') OR (?='teacher' AND l.grade=? AND instr(
             '|'||coalesce((SELECT subjects FROM accounts WHERE username=? AND enabled=1),'')||'|',
             '|'||coalesce(nullif(l.subject,''),lower(trim(l.title)))||'|'
         )>0)
         OR (?='student' AND s.id=?) OR (?='parent' AND s.guardian=?))
    """, (role, role, scope, user, role, scope, role, user)


def lesson_status(row):
    if row["arrived"]:
        return "Late" if lesson_late(row["opened"], row["arrived"], row["grace_minutes"]) else "Present"
    return "Absent" if row["closed"] else "Pending"


@app.get("/api/subject-report")
def subject_report(request: Request):
    user, role, scope = account(request)
    if role not in {"teacher", "student", "parent"}:
        return []
    timetable = permitted_timetable(request)
    assigned = teacher_subjects(user) if role == "teacher" else []
    visibility, params = lesson_visibility(role, scope, user)
    with database() as db:
        students = db.execute("""
            SELECT id,name,grade FROM students WHERE active=1 AND grade NOT IN ('DEMO - Attendance Test','DEMO-65638E27') AND
            ((?='teacher' AND grade=?) OR (?='student' AND id=?) OR (?='parent' AND guardian=?))
            ORDER BY name
        """, (role,scope,role,scope,role,user)).fetchall()
        reports = {}
        for student in students:
            subjects = {}
            for day in timetable.get(student["grade"], []):
                for entry in day:
                    title = entry.split("|")[1].strip()
                    subjects[title.lower()] = {"title":title,"present":0,"absences":[]}
            for key in assigned:
                subjects.setdefault(key.lower(), {"title":key.title(),"present":0,"absences":[]})
            reports[student["id"]] = {**dict(student), "subjects":subjects}
        rows = db.execute(f"""
            SELECT s.id,coalesce(nullif(l.subject,''),lower(trim(l.title))) AS subject,
                   l.opened,r.arrived FROM lessons l JOIN lesson_roster r ON r.lesson=l.id
            JOIN students s ON s.id=r.student
            WHERE l.is_demo=0 AND l.closed IS NOT NULL AND s.active=1 AND {visibility}
            ORDER BY utc_iso(l.opened) DESC
        """,params)
        for row in rows:
            if row["id"] not in reports:
                continue
            key = row["subject"].strip().lower()
            item = reports[row["id"]]["subjects"].setdefault(key, {
                "title":key.title(),"present":0,"absences":[]})
            if row["arrived"]:
                item["present"] += 1
            else:
                item["absences"].append(utc_iso(row["opened"]))
    return [{**r,"subjects":sorted(r["subjects"].values(),key=lambda x:x["title"])}
            for r in reports.values()]


@app.get("/api/attendance-calendar")
def attendance_calendar(request: Request, month: date):
    user,role,scope=account(request)
    first=month.replace(day=1)
    next_month=date(first.year+(first.month==12),1 if first.month==12 else first.month+1,1)
    visibility,params=lesson_visibility(role,scope,user)
    with database() as db:
        rows=db.execute(f"""
            SELECT school_day(l.opened) AS day,count(DISTINCT l.id) AS lessons,
                   count(r.arrived) AS present,
                   count(*) FILTER (WHERE lesson_late(l.opened,r.arrived,l.grace_minutes)) AS late,
                   sum(CASE WHEN r.arrived IS NULL AND l.closed IS NOT NULL THEN 1 ELSE 0 END) AS absent,
                   sum(CASE WHEN r.arrived IS NULL AND l.closed IS NULL THEN 1 ELSE 0 END) AS pending
            FROM lessons l JOIN lesson_roster r ON r.lesson=l.id JOIN students s ON s.id=r.student
            WHERE school_day(l.opened)>=? AND school_day(l.opened)<? AND l.is_demo=0 AND {visibility}
            GROUP BY school_day(l.opened) ORDER BY day
        """,(first.isoformat(),next_month.isoformat(),*params)).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/lessons")
def lessons(request: Request, day: date | None = None):
    user, role, scope = account(request)
    day = day or school_now().date()
    visibility, parameters = lesson_visibility(role, scope, user)
    with database() as db:
        rows = db.execute(f"""
            SELECT l.id,l.title,l.grade,l.teacher,l.opened,l.closed,l.grace_minutes,
                   s.id AS student,s.name,r.arrived
            FROM lessons l JOIN lesson_roster r ON r.lesson=l.id
            JOIN students s ON s.id=r.student
            WHERE l.is_demo=0 AND school_day(l.opened)=? AND {visibility}
            ORDER BY utc_iso(l.opened) DESC,l.id DESC,s.name
        """, (day.isoformat(), *parameters)).fetchall()
    grouped = {}
    for row in rows:
        item = grouped.setdefault(row["id"], {
            "id":row["id"], "title":row["title"], "grade":row["grade"],
            "opened":utc_iso(row["opened"]), "closed":utc_iso(row["closed"]), "grace_minutes":row["grace_minutes"],
            "editable":role=="admin" or (role=="teacher" and row["teacher"]==user),
            "students":[]
        })
        status = lesson_status(row)
        item["students"].append({"id":row["student"],"name":row["name"],"arrived":utc_iso(row["arrived"]),"status":status})
    return {"role":role,"scope":scope if role=="teacher" else "", "subjects":teacher_subjects(user) if role=="teacher" else [], "lessons":list(grouped.values())}


@app.post("/api/lessons")
def open_lesson(data: LessonInput, request: Request):
    user, role, scope = account(request)
    if role not in {"admin","teacher"}:
        raise HTTPException(403, "Lesson management access required.")
    grade = scope if role=="teacher" else data.grade.strip()
    subject = (data.subject or data.title).strip().lower()
    if role=="teacher" and subject not in teacher_subjects(user):
        raise HTTPException(403,"This subject is outside your assignment.")
    if not grade or not data.title.strip():
        raise HTTPException(400, "Enter a lesson title and grade.")
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        students = db.execute("SELECT id FROM students WHERE grade=? AND active=1", (grade,)).fetchall()
        if not students:
            raise HTTPException(400, "There are no active students in this grade.")
        if db.execute("SELECT 1 FROM lessons WHERE grade=? AND closed IS NULL",(grade,)).fetchone():
            raise HTTPException(409, "Close the current lesson for this grade first.")
        grace = db.execute("SELECT lesson_grace_minutes FROM settings WHERE id=1").fetchone()[0]
        lesson_id = db.execute("INSERT INTO lessons(title,grade,teacher,opened,subject,grace_minutes) VALUES(?,?,?,?,?,?)",
                               (data.title.strip(),grade,user,utc_iso(utc_now()),subject,grace)).lastrowid
        db.executemany("INSERT INTO lesson_roster(lesson,student) VALUES(?,?)",
                       [(lesson_id,row["id"]) for row in students])
    return {"id":lesson_id}


@app.get("/api/lesson-totals")
def lesson_totals(request: Request):
    user, role, scope = account(request)
    visibility, parameters = lesson_visibility(role,scope,user)
    with database() as db:
        rows=db.execute(f"""
            SELECT s.id,s.name,s.grade,count(*) AS lessons,
                   sum(CASE WHEN r.arrived IS NOT NULL THEN 1 ELSE 0 END) AS present,
                   count(*) FILTER (WHERE lesson_late(l.opened,r.arrived,l.grace_minutes)) AS late
            FROM lesson_roster r JOIN lessons l ON l.id=r.lesson JOIN students s ON s.id=r.student
            WHERE l.closed IS NOT NULL AND l.is_demo=0 AND {visibility}
            GROUP BY s.id,s.name,s.grade ORDER BY s.name
        """,parameters).fetchall()
    return [{**dict(row), "absent":row["lessons"]-row["present"]} for row in rows]


def editable_lesson(db, lesson_id, request):
    user, role, scope = account(request)
    lesson = db.execute("SELECT * FROM lessons WHERE id=? AND is_demo=0",(lesson_id,)).fetchone()
    if not lesson or not (role=="admin" or (role=="teacher" and lesson["teacher"]==user and lesson["grade"]==scope and (lesson["subject"] or lesson["title"].strip().lower()) in teacher_subjects(user))):
        raise HTTPException(404, "Lesson not found.")
    if lesson["closed"]:
        raise HTTPException(409, "This lesson is closed.")
    return lesson


@app.post("/api/lessons/{lesson_id}/close")
def close_lesson(lesson_id: int, request: Request):
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        editable_lesson(db,lesson_id,request)
        db.execute("UPDATE lessons SET closed=? WHERE id=?", (utc_iso(utc_now()),lesson_id))
    return {}


def mark_lesson_arrival(db, lesson_id, student_id, detected_at=None):
    row = db.execute("""
        SELECT s.name,r.arrived,l.opened,l.grace_minutes FROM lesson_roster r JOIN students s ON s.id=r.student
        JOIN lessons l ON l.id=r.lesson
        WHERE r.lesson=? AND r.student=?
    """, (lesson_id,student_id)).fetchone()
    if not row:
        raise HTTPException(404, "Student is not on this lesson roster.")
    when = utc_iso(detected_at or utc_now())
    if row["arrived"] and (detected_at is None or parse_utc(row["arrived"]) <= parse_utc(when)):
        return {"message":f"{row['name']} was already marked present."}
    db.execute("UPDATE lesson_roster SET arrived=? WHERE lesson=? AND student=?",
               (when,lesson_id,student_id))
    status = "Late" if lesson_late(row["opened"], when, row["grace_minutes"]) else "Present"
    return {"message":f"{row['name']} marked {status.lower()}.", "status":status}


@app.post("/api/lessons/{lesson_id}/students/{student_id}")
def lesson_check_in(lesson_id: int, student_id: str, request: Request):
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        editable_lesson(db,lesson_id,request)
        return mark_lesson_arrival(db,lesson_id,student_id)


@app.delete("/api/lessons/{lesson_id}/students/{student_id}")
def clear_lesson_arrival(lesson_id: int, student_id: str, request: Request):
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        editable_lesson(db, lesson_id, request)
        if not db.execute("UPDATE lesson_roster SET arrived=NULL WHERE lesson=? AND student=?",
                          (lesson_id,student_id)).rowcount:
            raise HTTPException(404,"Student is not on this lesson roster.")
    return {}


@app.get("/api/lessons/{lesson_id}/export")
def export_lesson(lesson_id: int, request: Request):
    from openpyxl import Workbook

    user, role, scope = account(request)
    if role not in {"admin","manager","teacher"}:
        raise HTTPException(403,"Report access required.")
    visibility, params = lesson_visibility(role, scope, user)
    with database() as db:
        rows = db.execute(f"""
            SELECT l.title,l.grade,l.opened,l.closed,l.grace_minutes,s.id,s.name,r.arrived
            FROM lessons l JOIN lesson_roster r ON r.lesson=l.id
            JOIN students s ON s.id=r.student
            WHERE l.is_demo=0 AND l.id=? AND {visibility}
            ORDER BY s.name
        """,(lesson_id,*params)).fetchall()
    if not rows:
        raise HTTPException(404,"Lesson not found.")
    book = Workbook()
    sheet = book.active
    sheet.title = "Class attendance"
    sheet.append(["Lesson","Class","Opened","Closed","Student ID","Student","Arrival","Status","Record type"])
    for row in rows:
        status = lesson_status(row)
        sheet.append([row["title"],row["grade"],utc_iso(row["opened"]),utc_iso(row["closed"]),row["id"],row["name"],utc_iso(row["arrived"]),status,"Live"])
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value,str):
                cell.data_type = "s"
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    output = io.BytesIO()
    book.save(output)
    return Response(output.getvalue(),media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition":f"attachment; filename=lesson-{lesson_id}.xlsx"})


@app.post("/api/lessons/{lesson_id}/camera")
def lesson_camera(lesson_id: int, data: Frame, request: Request):
    with database() as db:
        editable_lesson(db,lesson_id,request)
        entries = db.execute("""
            SELECT v.student,v.data FROM vectors v
            JOIN students s ON s.id=v.student
            JOIN lesson_roster r ON r.student=v.student
            WHERE r.lesson=? AND s.active=1
        """,(lesson_id,)).fetchall()
    student_id = match_camera_face(data,entries)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        editable_lesson(db,lesson_id,request)
        return mark_lesson_arrival(db,lesson_id,student_id)


class CameraDevice(BaseModel):
    name: str = Field(min_length=1,max_length=80)
    grade: str = Field(min_length=1,max_length=40)


@app.get("/api/camera-devices")
def list_devices(request: Request):
    account(request, True)
    with database() as db:
        db.execute("BEGIN")
        devices = [dict(row) for row in db.execute(
            "SELECT id,name,grade,last_seen,synced_version,synced_at FROM camera_devices WHERE revoked=0 ORDER BY id"
        )]
        versions = {}
        for device in devices:
            device["last_seen"] = utc_iso(device["last_seen"])
            device["synced_at"] = utc_iso(device["synced_at"])
            grade = device["grade"]
            if grade not in versions:
                versions[grade] = embedding_snapshot(db, grade)["version"]
            device["sync_status"] = (
                "not_synced" if device["synced_version"] is None else
                "synced" if device["synced_version"] == versions[grade] else "pending"
            )
        return devices


@app.post("/api/camera-devices")
def create_device(data: CameraDevice, request: Request):
    account(request, True)
    name, grade = data.name.strip(), data.grade.strip()
    if not name or not grade:
        raise HTTPException(400,"Enter a device name and exact class.")
    secret = secrets.token_urlsafe(32)
    with database() as db:
        if not db.execute("SELECT 1 FROM students WHERE grade=? AND active=1",(grade,)).fetchone():
            raise HTTPException(400,"The class must have active students.")
        db.execute("INSERT INTO camera_devices(name,grade,secret_hash) VALUES(?,?,?)",
                   (name,grade,token_hash(secret)))
    return {"token":secret}


@app.delete("/api/camera-devices/{device_id}")
def revoke_device(device_id: int, request: Request):
    account(request, True)
    with database() as db:
        db.execute("UPDATE camera_devices SET revoked=1 WHERE id=?",(device_id,))
    return {}


def authenticate_device(request, db):
    scheme, _, token = request.headers.get("Authorization","").partition(" ")
    if scheme.lower()!="bearer" or not 32 <= len(token) <= 100:
        raise HTTPException(401,"Device authentication required.")
    device = db.execute("SELECT id,grade FROM camera_devices WHERE secret_hash=? AND revoked=0",
                        (token_hash(token),)).fetchone()
    if not device:
        raise HTTPException(401,"Device authentication required.")
    return device


EMBEDDING_MODEL = "buffalo_sc"
EMBEDDING_DIMENSIONS = 512


def embedding_snapshot(db, grade):
    rows = db.execute("""
        SELECT s.id,s.name,v.data FROM students s
        JOIN vectors v ON v.student=s.id
        WHERE s.active=1 AND s.grade=? ORDER BY s.id,v.rowid
    """, (grade,)).fetchall()
    students = {}
    for row in rows:
        vector = np.frombuffer(row["data"], dtype=np.float32)
        if vector.size != EMBEDDING_DIMENSIONS or not np.isfinite(vector).all():
            raise HTTPException(500, "Invalid stored face template.")
        student = students.setdefault(row["id"], {
            "student_id": row["id"], "name": row["name"], "embeddings": []
        })
        student["embeddings"].append(vector.tolist())
    snapshot = {"model": EMBEDDING_MODEL, "dimensions": EMBEDDING_DIMENSIONS,
                "grade": grade, "students": list(students.values())}
    version = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"version": version, **snapshot}


@app.get("/api/device/embeddings")
def device_embeddings(request: Request, version: str | None = None):
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        device = authenticate_device(request, db)
        snapshot = embedding_snapshot(db, device["grade"])
        db.execute("UPDATE camera_devices SET last_seen=? WHERE id=?",
                   (utc_iso(utc_now()), device["id"]))
    if version == snapshot["version"]:
        return {"version": version, "changed": False}
    return {"changed": True, **snapshot}


class SyncAck(BaseModel):
    version: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


@app.post("/api/device/sync/ack")
def acknowledge_device_sync(data: SyncAck, request: Request):
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        device = authenticate_device(request, db)
        if embedding_snapshot(db, device["grade"])["version"] != data.version:
            raise HTTPException(409, "Face templates changed. Synchronize again.")
        now = utc_iso(utc_now())
        db.execute("UPDATE camera_devices SET synced_version=?,synced_at=?,last_seen=? WHERE id=?",
                   (data.version, now, now, device["id"]))
    return {"version": data.version, "synced_at": now}


class DeviceAttendance(BaseModel):
    event_id: str = Field(min_length=1, max_length=100)
    lesson_id: int = Field(gt=0)
    student_id: str = Field(min_length=1, max_length=40)
    detected_at: datetime


@app.post("/api/device/attendance")
def device_attendance(data: DeviceAttendance, request: Request):
    if data.detected_at.tzinfo is None:
        raise HTTPException(422, "detected_at must include a timezone.")
    detected = parse_utc(data.detected_at)
    timestamp = utc_iso(detected)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        device = authenticate_device(request, db)
        previous = db.execute("SELECT lesson,student,detected_at FROM device_attendance_events WHERE device=? AND event_id=?",
                              (device["id"], data.event_id)).fetchone()
        if previous:
            if (previous["lesson"], previous["student"], utc_iso(previous["detected_at"])) != (data.lesson_id, data.student_id, timestamp):
                raise HTTPException(409, "Event ID already used for different attendance data.")
            return {"event_id": data.event_id, "accepted": True, "duplicate": True}
        lesson = db.execute("SELECT opened,closed FROM lessons WHERE id=? AND grade=? AND is_demo=0",
                            (data.lesson_id, device["grade"])).fetchone()
        if not lesson:
            raise HTTPException(409, "No matching lesson for this camera.")
        if detected < parse_utc(lesson["opened"]) or detected > utc_now() + timedelta(minutes=2) or (lesson["closed"] and detected > parse_utc(lesson["closed"])):
            raise HTTPException(409, "Detection time is outside the lesson.")
        student = db.execute("SELECT 1 FROM students WHERE id=? AND grade=? AND active=1",
                             (data.student_id, device["grade"])).fetchone()
        if not student:
            raise HTTPException(404, "Active student not found for this camera.")
        result = mark_lesson_arrival(db, data.lesson_id, data.student_id, timestamp)
        db.execute("INSERT INTO device_attendance_events VALUES(?,?,?,?,?)",
                   (device["id"], data.event_id, data.lesson_id, data.student_id, timestamp))
        db.execute("UPDATE camera_devices SET last_seen=? WHERE id=?",
                   (utc_iso(utc_now()), device["id"]))
    return {"event_id": data.event_id, "accepted": True, "duplicate": False, **result}


@app.get("/api/device/lesson")
def current_device_lesson(request: Request):
    with database() as db:
        device = authenticate_device(request,db)
        lesson = db.execute("SELECT id,title,opened,grace_minutes FROM lessons WHERE grade=? AND closed IS NULL AND is_demo=0",
                            (device["grade"],)).fetchone()
        db.execute("UPDATE camera_devices SET last_seen=? WHERE id=?",
                   (utc_iso(utc_now()),device["id"]))
    return {"lesson":{**dict(lesson),"opened":utc_iso(lesson["opened"])} if lesson else None}


def device_lesson(db, device, lesson_id):
    lesson = db.execute("SELECT 1 FROM lessons WHERE id=? AND grade=? AND closed IS NULL AND is_demo=0",
                        (lesson_id,device["grade"])).fetchone()
    if not lesson:
        raise HTTPException(409,"No matching open lesson for this camera.")


@app.post("/api/device/lessons/{lesson_id}/check-in")
def device_check_in(lesson_id: int, data: Frame, request: Request):
    with database() as db:
        device = authenticate_device(request,db)
        device_lesson(db,device,lesson_id)
        entries = db.execute("""
            SELECT v.student,v.data FROM vectors v
            JOIN students s ON s.id=v.student
            JOIN lesson_roster r ON r.student=v.student
            WHERE r.lesson=? AND s.active=1
        """,(lesson_id,)).fetchall()
    student_id = match_camera_face(data,entries)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        device = authenticate_device(request,db)
        device_lesson(db,device,lesson_id)
        return mark_lesson_arrival(db,lesson_id,student_id)


def permitted_timetable(request: Request):
    username, role, scope = account(request)
    with (ROOT / "g12-week13.json").open(encoding="utf-8-sig") as file:
        sections = json.load(file)
    if role == "teacher":
        subjects = set(teacher_subjects(username))
        if scope not in sections:
            return {}
        return {scope:[[line for line in day if line.split("|")[1].strip().lower() in subjects]
                       for day in sections[scope]]}
    elif role in {"parent","student"}:
        column = "guardian" if role == "parent" else "id"
        with database() as db:
            allowed = {row["grade"] for row in db.execute(
                f"SELECT grade FROM students WHERE {column}=? AND active=1",
                (username if role == "parent" else scope,)
            )}
    else:
        allowed = set(sections)
    return {grade: days for grade, days in sections.items() if grade in allowed}


@app.get("/api/timetable")
def timetable(request: Request):
    return permitted_timetable(request)


@app.get("/api/planned-lessons")
def planned_lessons(request: Request, day: date):
    index = (day - date(2026, 12, 13)).days
    if not 0 <= index < 5:
        return []
    sections = permitted_timetable(request)
    starts = ["07:45","08:25","09:05","09:45","10:45","11:25","12:05","12:45","13:40","14:20","14:55"]
    ends = ["08:25","09:05","09:45","10:25","11:25","12:05","12:45","13:25","14:20","14:55","15:30"]
    lessons = []
    for grade, days in sections.items():
        for line in days[index]:
            periods, title, teacher = line.split("|")
            slots = [int(value) for value in periods.split("-")]
            lessons.append({
                "grade":grade, "periods":periods, "title":title, "teacher":teacher,
                "start":starts[slots[0]-1], "end":ends[slots[-1]-1],
            })
    return sorted(lessons, key=lambda item: (item["start"],item["grade"]))


@app.get("/api/export")
def report(request: Request, day: date | None = None):
    _, role, _ = account(request)
    if role not in {"admin", "manager"}:
        raise HTTPException(403, "Teachers can export reports for their assigned lessons.")
    from openpyxl import Workbook

    data = dashboard(request, day)
    book = Workbook()
    sheet = book.active
    sheet.title = "Daily attendance"
    sheet.append(["Student ID", "Student", "Grade", "Arrival", "Status"])
    for row in data["rows"]:
        sheet.append([row[key] for key in ("id", "name", "grade", "arrival", "status")])
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    output = io.BytesIO()
    book.save(output)
    return Response(output.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename=attendance-{data['day']}.xlsx"})

