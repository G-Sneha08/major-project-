-- Phase 1 account authentication additive migration for SQLite.
-- Run manually after a database backup. This migration does not recreate tables.

ALTER TABLE users ADD COLUMN password_hash VARCHAR(255);

CREATE TABLE IF NOT EXISTS account_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_token_hash VARCHAR(64) NOT NULL UNIQUE,
    csrf_token_hash VARCHAR(64) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    created_at DATETIME NOT NULL,
    expires_at DATETIME NOT NULL,
    revoked_at DATETIME NULL,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE INDEX IF NOT EXISTS ix_account_sessions_user_id
    ON account_sessions(user_id);

ALTER TABLE voice_challenges ADD COLUMN user_id VARCHAR(64);

CREATE INDEX IF NOT EXISTS ix_voice_challenges_user_id
    ON voice_challenges(user_id);
