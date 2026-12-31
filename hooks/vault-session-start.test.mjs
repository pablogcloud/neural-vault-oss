import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { formatContext, inferScope, resolveApiToken, resolveApiUrl } =
  require('./vault-session-start.js');

// --- inferScope -------------------------------------------------------------

test('inferScope extracts normalized basename from POSIX paths', () => {
  assert.equal(inferScope('/home/dev/projects/my-repo'), 'my-repo');
  assert.equal(inferScope('/home/dev/projects/My-Repo/'), 'my-repo');
  assert.equal(inferScope('/home/dev/projects/app_core///'), 'app_core');
});

test('inferScope extracts normalized basename from Windows paths', () => {
  assert.equal(inferScope('C:\\Users\\dev\\Projects\\my-repo\\'), 'my-repo');
  assert.equal(inferScope('D:\\work\\Sample.App\\\\'), 'sample.app');
});

test('inferScope returns null for empty or root paths', () => {
  assert.equal(inferScope(''), null);
  assert.equal(inferScope('   '), null);
  assert.equal(inferScope('/'), null);
  assert.equal(inferScope('///'), null);
  assert.equal(inferScope('C:\\'), null);
  assert.equal(inferScope('C:/'), null);
  assert.equal(inferScope(null), null);
});

test('inferScope resolves git root basename for nested cwd inside a git repo', () => {
  const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), 'nv-scope-git-'));
  try {
    const repoRoot = path.join(tmpBase, 'My-Project');
    const nestedDir = path.join(repoRoot, 'src', 'sub');
    fs.mkdirSync(path.join(repoRoot, '.git'), { recursive: true });
    fs.mkdirSync(nestedDir, { recursive: true });
    assert.equal(inferScope(nestedDir, {}), 'my-project');

    const wtRoot = path.join(tmpBase, 'Wt.Repo');
    const wtNested = path.join(wtRoot, 'packages', 'api');
    fs.mkdirSync(wtNested, { recursive: true });
    fs.writeFileSync(path.join(wtRoot, '.git'), 'gitdir: ../.git/worktrees/wt\n', 'utf8');
    assert.equal(inferScope(wtNested, {}), 'wt.repo');
  } finally {
    fs.rmSync(tmpBase, { recursive: true, force: true });
  }
});

test('inferScope resolves CLAUDE_PROJECT_DIR basename for synthetic nested cwd', () => {
  assert.equal(
    inferScope('/virtual/workspace/Sample-Repo/src/deep', {
      CLAUDE_PROJECT_DIR: '/virtual/workspace/Sample-Repo',
    }),
    'sample-repo',
  );
  assert.equal(
    inferScope('C:\\virtual\\MyApp\\src\\components', {
      CLAUDE_PROJECT_DIR: 'C:\\virtual\\MyApp\\',
    }),
    'myapp',
  );
  assert.equal(
    inferScope('/virtual/workspace/Sample-Repo-Extra/src', {
      CLAUDE_PROJECT_DIR: '/virtual/workspace/Sample-Repo',
    }),
    'src',
  );
});

// --- formatContext ----------------------------------------------------------

test('formatContext renders populated scoped_index buckets', () => {
  const out = formatContext({
    session_id: 'sess-123',
    personality: true,
    working_memory: {
      hub_nodes: [{ title: 'Architecture' }],
      recent_topics: ['sqlite', 'hooks'],
      flagged_issues: ['check timeout'],
    },
    scoped_index: {
      scope: 'my-repo',
      principles: [{ id: 'p1', title: 'Keep hooks fail-open' }],
      playbooks: [{ slug: 'deploy-check', title: 'Deploy Check' }, { slug: 'fallback-slug' }],
      gotchas: [{ id: 'g1', title: 'Windows path separators' }],
      skills: [{ id: 's1', title: 'vault-recall' }],
    },
    instruction: 'Follow vault guidance.',
  });

  assert.match(out, /# Neural Vault Context/);
  assert.match(out, /\*\*Session:\*\* sess-123/);
  assert.match(out, /## Scoped Index \(my-repo\)/);
  assert.match(out, /\*\*Principles:\*\*\n- Keep hooks fail-open/);
  assert.match(out, /\*\*Playbooks:\*\*\n- Deploy Check\n- fallback-slug/);
  assert.match(out, /\*\*Gotchas:\*\*\n- Windows path separators/);
  assert.match(out, /\*\*Skills:\*\*\n- vault-recall/);
  assert.match(out, /Follow vault guidance\./);
});

test('formatContext omits empty scoped_index buckets and hides empty section', () => {
  const partial = formatContext({
    session_id: 'sess-1',
    scoped_index: {
      scope: 'demo-app',
      principles: [],
      playbooks: [{ slug: 'fix-lock' }],
      gotchas: [],
      skills: [],
    },
  });
  assert.match(partial, /## Scoped Index \(demo-app\)/);
  assert.match(partial, /\*\*Playbooks:\*\*\n- fix-lock/);
  assert.doesNotMatch(partial, /\*\*Principles:\*\*/);
  assert.doesNotMatch(partial, /\*\*Gotchas:\*\*/);
  assert.doesNotMatch(partial, /\*\*Skills:\*\*/);

  const empty = formatContext({
    session_id: 'sess-2',
    scoped_index: {
      scope: 'demo-app',
      principles: [],
      playbooks: [],
      gotchas: [],
      skills: [],
    },
  });
  assert.doesNotMatch(empty, /## Scoped Index/);
});

test('formatContext supports legacy payloads without scoped_index', () => {
  const out = formatContext({
    session_id: 'sess-legacy',
    working_memory: { recent_topics: ['search'] },
    instruction: 'Legacy mode.',
  });
  assert.match(out, /\*\*Session:\*\* sess-legacy/);
  assert.match(out, /\*\*Recent topics:\*\* search/);
  assert.doesNotMatch(out, /## Scoped Index/);
  assert.match(out, /Legacy mode\./);
});

// --- resolveApiToken & resolveApiUrl ---------------------------------------

test('resolveApiToken honors precedence order and falls back to empty string', () => {
  assert.equal(resolveApiToken({}), '');
  assert.equal(resolveApiToken({ BRAIN_API_TOKEN: 'brain-tok' }), 'brain-tok');
  assert.equal(
    resolveApiToken({ VAULT_API_TOKEN: 'vault-tok', BRAIN_API_TOKEN: 'brain-tok' }),
    'vault-tok',
  );
  assert.equal(
    resolveApiToken({
      NEURAL_VAULT_API_TOKEN: 'nv-tok',
      VAULT_API_TOKEN: 'vault-tok',
      BRAIN_API_TOKEN: 'brain-tok',
    }),
    'nv-tok',
  );
});

test('resolveApiUrl honors precedence order and defaults to localhost:8100', () => {
  assert.equal(resolveApiUrl({}), 'http://localhost:8100');
  assert.equal(resolveApiUrl({ BRAIN_API_URL: 'http://127.0.0.1:9001' }), 'http://127.0.0.1:9001');
  assert.equal(
    resolveApiUrl({ VAULT_API_URL: 'http://127.0.0.1:9002', BRAIN_API_URL: 'http://127.0.0.1:9001' }),
    'http://127.0.0.1:9002',
  );
  assert.equal(
    resolveApiUrl({
      NEURAL_VAULT_URL: 'http://127.0.0.1:9003',
      VAULT_API_URL: 'http://127.0.0.1:9002',
      BRAIN_API_URL: 'http://127.0.0.1:9001',
    }),
    'http://127.0.0.1:9003',
  );
});

// --- safe import when HOME is unset -----------------------------------------

test('importing vault-session-start.js does not invoke main or crash without HOME', () => {
  const prevHome = process.env.HOME;
  const origFetch = global.fetch;
  let fetchCalled = false;
  global.fetch = async () => {
    fetchCalled = true;
    throw new Error('fetch should not be called on import');
  };
  try {
    delete process.env.HOME;
    const modPath = require.resolve('./vault-session-start.js');
    delete require.cache[modPath];
    const mod = require('./vault-session-start.js');
    assert.equal(typeof mod.formatContext, 'function');
    assert.equal(typeof mod.inferScope, 'function');
    assert.equal(typeof mod.resolveApiToken, 'function');
    assert.equal(typeof mod.resolveApiUrl, 'function');
    assert.equal(fetchCalled, false);
  } finally {
    global.fetch = origFetch;
    if (prevHome === undefined) delete process.env.HOME;
    else process.env.HOME = prevHome;
  }
});
