-- Migration 002: asset_keyframes table
-- Idempotent — safe to run multiple times.
--
-- Stores per-frame content and style embeddings for video assets.
-- Referenced by assets(id) with ON DELETE CASCADE so keyframes are
-- automatically removed when the parent asset is deleted.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS asset_keyframes (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    asset_id         UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    frame_index      INT NOT NULL,
    timestamp_sec    FLOAT NOT NULL,
    content_embedding vector(1152) NOT NULL,
    style_embedding   vector(149) NOT NULL,
    UNIQUE (asset_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_kf_asset
    ON asset_keyframes (asset_id);

-- IVFFlat index for ANN search — only created when the table has enough rows.
-- Run again after ingesting >= 1000 keyframes to enable approximate search.
DO $$
BEGIN
    IF (SELECT COUNT(*) FROM asset_keyframes) >= 1000 THEN
        IF NOT EXISTS (
            SELECT 1 FROM pg_indexes
            WHERE tablename = 'asset_keyframes'
              AND indexname = 'idx_kf_content_emb'
        ) THEN
            CREATE INDEX idx_kf_content_emb
                ON asset_keyframes USING ivfflat (content_embedding vector_cosine_ops)
                WITH (lists = 30);
        END IF;
    END IF;
END $$;
