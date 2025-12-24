-- Migration: Add 'paste' to source_type check constraint
-- This allows documents to be pasted directly without a filesystem location

-- Drop the old constraint
ALTER TABLE rag_documents DROP CONSTRAINT IF EXISTS rag_documents_source_type_check;

-- Add the new constraint with 'paste' included
ALTER TABLE rag_documents ADD CONSTRAINT rag_documents_source_type_check 
CHECK (source_type IN ('file', 'url', 'paste'));
