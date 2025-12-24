-- Memory Hole Database Schema
-- Requires PostgreSQL with pgvector extension

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Chat messages table
CREATE TABLE IF NOT EXISTS chat_messages (
    id SERIAL PRIMARY KEY,
    role VARCHAR(20) NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    token_count INTEGER,
    model VARCHAR(100)
);

-- Create index for efficient chronological queries
CREATE INDEX IF NOT EXISTS idx_chat_messages_created_at ON chat_messages(created_at DESC);

-- Chat summaries table
CREATE TABLE IF NOT EXISTS chat_summaries (
    id SERIAL PRIMARY KEY,
    summary TEXT NOT NULL,
    start_message_id INTEGER NOT NULL REFERENCES chat_messages(id),
    end_message_id INTEGER NOT NULL REFERENCES chat_messages(id),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    model VARCHAR(100),
    embedding vector(768)
);

-- Create index for vector similarity search on summaries
CREATE INDEX IF NOT EXISTS idx_chat_summaries_embedding ON chat_summaries 
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- RAG documents table
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    source_type VARCHAR(50) NOT NULL,
    source_path TEXT NOT NULL,
    original_content TEXT,
    markdown_content TEXT,
    num_blocks INTEGER NOT NULL,
    num_chunks INTEGER NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS document_blocks (
    id SERIAL PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    block_id INTEGER NOT NULL,
    num_chunks INTEGER NOT NULL,
    block_text TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id SERIAL PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    block_id INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create index for vector similarity search on RAG documents
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding ON rag_chunks 
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Create index for source lookup
-- CREATE INDEX IF NOT EXISTS idx_rag_documents_source ON rag_documents(source_type, source_path);

-- Create index for updated_at
CREATE INDEX IF NOT EXISTS idx_rag_chunks_updated_at ON rag_chunks(updated_at DESC);
