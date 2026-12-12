-- Phase 1 account authentication additive migration for MySQL.
-- Run manually after a database backup. This migration does not recreate tables.

ALTER TABLE users
    ADD COLUMN password_hash VARCHAR(255) NULL;

CREATE TABLE IF NOT EXISTS account_sessions (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    session_token_hash VARCHAR(64) NOT NULL UNIQUE,
    csrf_token_hash VARCHAR(64) NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    created_at DATETIME NOT NULL,
    expires_at DATETIME NOT NULL,
    revoked_at DATETIME NULL,
    INDEX ix_account_sessions_user_id (user_id),
    INDEX ix_account_sessions_token (session_token_hash),
    CONSTRAINT fk_account_sessions_user
        FOREIGN KEY (user_id) REFERENCES users(user_id)
);

ALTER TABLE voice_challenges
    ADD COLUMN user_id VARCHAR(64) NULL,
    ADD INDEX ix_voice_challenges_user_id (user_id),
    ADD CONSTRAINT fk_voice_challenges_user
        FOREIGN KEY (user_id) REFERENCES users(user_id);
