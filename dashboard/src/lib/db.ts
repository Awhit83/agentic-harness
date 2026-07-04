import Database from 'better-sqlite3';
import { join } from 'node:path';
import { env, cwd } from 'node:process';

const REPO_ROOT = env.HARNESS_REPO_ROOT || join(cwd(), '..');

const EPISODIC_PATH = process.env.HARNESS_DB_PATH ?? join(REPO_ROOT, 'data', 'harness.db');
const SEMANTIC_PATH = process.env.HARNESS_SEMANTIC_DB_PATH ?? join(REPO_ROOT, 'data', 'semantic.db');

let _episodic: Database.Database | null = null;
let _semantic: Database.Database | null = null;

function episodic(): Database.Database {
  if (!_episodic) {
    _episodic = new Database(EPISODIC_PATH, { readonly: true });
  }
  return _episodic;
}

function semantic(): Database.Database {
  if (!_semantic) {
    _semantic = new Database(SEMANTIC_PATH, { readonly: true });
  }
  return _semantic;
}

export interface SessionRow {
  id: string;
  created_at: string;
  turn_count: number;
}

export function listSessions(): SessionRow[] {
  const stmt = episodic().prepare(`
    SELECT s.id, s.created_at,
           (SELECT COUNT(*) FROM turns WHERE session_id = s.id) AS turn_count
    FROM sessions s ORDER BY s.created_at DESC
  `);
  return stmt.all() as SessionRow[];
}

export interface TurnRow {
  turn_index: number;
  role: string;
  content: string;
  created_at: string;
}

export function getTurns(sessionId: string): TurnRow[] {
  const stmt = episodic().prepare(`
    SELECT turn_index, role, content, created_at
    FROM turns WHERE session_id = ? ORDER BY turn_index ASC
  `);
  return stmt.all(sessionId) as TurnRow[];
}

export interface FactRow {
  id: number;
  text: string;
  tags: string | null;
  source_episodic_id: string | null;
  created_at: string;
}

export function listFacts(): FactRow[] {
  const stmt = semantic().prepare(`
    SELECT id, text, tags, source_episodic_id, created_at
    FROM facts ORDER BY created_at DESC
  `);
  return stmt.all() as FactRow[];
}

export interface LogRow {
  session_id: string;
  turn_index: number;
  role: string;
  content: string;
  created_at: string;
}

export function listGuardrailLogs(): LogRow[] {
  const stmt = episodic().prepare(`
    SELECT t.session_id, t.turn_index, t.role, t.content, t.created_at
    FROM turns t
    WHERE t.role = 'assistant'
      AND (t.content LIKE '%unable to complete%'
           OR t.content LIKE '%was unable%'
           OR t.content LIKE '%advise how to proceed%')
    ORDER BY t.created_at DESC
  `);
  return stmt.all() as LogRow[];
}
