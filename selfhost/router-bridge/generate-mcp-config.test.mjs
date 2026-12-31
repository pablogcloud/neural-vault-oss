import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { CLIENTS, generateConfig, installSkills, installHooks } from './generate-mcp-config.mjs';

const THIS_SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'generate-mcp-config.mjs');
const DEMO_TOKEN = 'demo-vault-token-for-unit-test';

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

// --- generateConfig ---------------------------------------------------------

test('generateConfig supports all 6 clients with and without token', () => {
  assert.deepEqual([...CLIENTS], ['claude', 'codex', 'cursor', 'gemini', 'opencode', 't3']);
  const url = 'https://vault.example.com/mcp';

  for (const client of CLIENTS) {
    const withTok = generateConfig({ client, url, token: DEMO_TOKEN });
    assert.ok(withTok.content.includes(url));
    assert.ok(withTok.content.includes(`Bearer ${DEMO_TOKEN}`));
    assert.ok(withTok.warnings.some((w) => w.includes('token')));

    const noTok = generateConfig({ client, url: 'http://localhost:3334/' });
    assert.ok(noTok.content.includes('http://localhost:3334/'));
    assert.ok(!noTok.content.includes('Authorization'));
    assert.equal(noTok.warnings.length, 0);
  }
});

test('generateConfig rejects invalid client, URL, token, and name', () => {
  assert.throws(() => generateConfig({ client: 'unknown', url: 'http://localhost:3334/' }), /--client/);
  assert.throws(() => generateConfig({ client: 'claude', url: 'ftp://vault.example.com' }), /--url/);
  assert.throws(() => generateConfig({ client: 'claude', url: 'not-a-url' }), /--url/);
  assert.throws(() => generateConfig({ client: 'claude', url: 'http://localhost:3334/', token: 'bad token' }), /--token/);
  assert.throws(() => generateConfig({ client: 'codex', url: 'http://localhost:3334/', name: 'bad name' }), /--name/);
});

// --- installSkills ----------------------------------------------------------

test('installSkills copies only vault-* directories into targetDir', () => {
  const tmp = makeTempDir('nv-skills-');
  try {
    const repoRoot = path.join(tmp, 'repo');
    const skillsSrc = path.join(repoRoot, 'skills');
    fs.mkdirSync(path.join(skillsSrc, 'vault-recall'), { recursive: true });
    fs.writeFileSync(path.join(skillsSrc, 'vault-recall', 'SKILL.md'), '# recall\n', 'utf8');
    fs.mkdirSync(path.join(skillsSrc, 'vault-handoff', 'refs'), { recursive: true });
    fs.writeFileSync(path.join(skillsSrc, 'vault-handoff', 'SKILL.md'), '# handoff\n', 'utf8');
    fs.writeFileSync(path.join(skillsSrc, 'vault-handoff', 'refs', 'guide.md'), 'guide\n', 'utf8');
    fs.mkdirSync(path.join(skillsSrc, 'other-skill'), { recursive: true });
    fs.writeFileSync(path.join(skillsSrc, 'other-skill', 'SKILL.md'), '# skip\n', 'utf8');
    fs.mkdirSync(path.join(skillsSrc, 'vault_invalid'), { recursive: true });

    const targetDir = path.join(tmp, 'installed-skills');
    const res = installSkills(targetDir, { repoRoot });

    assert.deepEqual(res.installed, ['vault-handoff', 'vault-recall']);
    assert.equal(res.warning, undefined);
    assert.equal(
      fs.readFileSync(path.join(targetDir, 'vault-recall', 'SKILL.md'), 'utf8'),
      '# recall\n',
    );
    assert.equal(
      fs.readFileSync(path.join(targetDir, 'vault-handoff', 'refs', 'guide.md'), 'utf8'),
      'guide\n',
    );
    assert.equal(fs.existsSync(path.join(targetDir, 'other-skill')), false);
    assert.equal(fs.existsSync(path.join(targetDir, 'vault_invalid')), false);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('installSkills returns empty result with warning when skills dir is missing or empty', () => {
  const tmp = makeTempDir('nv-skills-empty-');
  try {
    const missingRepo = path.join(tmp, 'missing-repo');
    const targetDir = path.join(tmp, 'target');
    const resMissing = installSkills(targetDir, { repoRoot: missingRepo });
    assert.deepEqual(resMissing.installed, []);
    assert.ok(resMissing.warning);

    const emptyRepo = path.join(tmp, 'empty-repo');
    fs.mkdirSync(path.join(emptyRepo, 'skills', 'not-a-vault-skill'), { recursive: true });
    const resEmpty = installSkills(targetDir, { repoRoot: emptyRepo });
    assert.deepEqual(resEmpty.installed, []);
    assert.ok(resEmpty.warning);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

// --- installHooks -----------------------------------------------------------

function makeFixtureRepo(tmp) {
  const repoRoot = path.join(tmp, 'repo');
  const hooksDir = path.join(repoRoot, 'hooks');
  fs.mkdirSync(hooksDir, { recursive: true });
  fs.writeFileSync(path.join(hooksDir, 'vault-session-start.js'), '// start\n', 'utf8');
  fs.writeFileSync(path.join(hooksDir, 'vault-session-stop.js'), '// stop\n', 'utf8');
  return repoRoot;
}

test('installHooks copies hooks, merges settings safely, and is idempotent', () => {
  const tmp = makeTempDir('nv-hooks-');
  try {
    const repoRoot = makeFixtureRepo(tmp);
    const projectDir = path.join(tmp, 'project');
    const settingsPath = path.join(projectDir, '.claude', 'settings.json');
    fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
    const initial = {
      env: { CUSTOM_FLAG: '1' },
      permissions: { allow: ['Read'] },
      hooks: {
        PreToolUse: [{ hooks: [{ type: 'command', command: 'echo pre' }] }],
        SessionStart: [{ hooks: [{ type: 'command', command: 'echo existing-start' }] }],
      },
    };
    fs.writeFileSync(settingsPath, JSON.stringify(initial, null, 2), 'utf8');

    const first = installHooks(projectDir, { repoRoot });
    assert.deepEqual(first.copied, ['vault-session-start.js', 'vault-session-stop.js']);
    assert.equal(
      fs.readFileSync(path.join(projectDir, '.claude', 'hooks', 'vault-session-start.js'), 'utf8'),
      '// start\n',
    );
    assert.equal(
      fs.readFileSync(path.join(projectDir, '.claude', 'hooks', 'vault-session-stop.js'), 'utf8'),
      '// stop\n',
    );
    assert.equal(
      fs.readFileSync(path.join(projectDir, '.claude', 'hooks', 'package.json'), 'utf8'),
      '{"type": "commonjs"}\n',
    );

    const written = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
    assert.deepEqual(written.env, { CUSTOM_FLAG: '1' });
    assert.deepEqual(written.permissions, { allow: ['Read'] });
    assert.equal(written.hooks.PreToolUse.length, 1);
    assert.equal(written.hooks.SessionStart.length, 2);
    assert.equal(written.hooks.SessionEnd.length, 1);
    assert.equal(
      written.hooks.SessionStart[1].hooks[0].command,
      'node .claude/hooks/vault-session-start.js',
    );
    assert.equal(
      written.hooks.SessionEnd[0].hooks[0].command,
      'node .claude/hooks/vault-session-stop.js',
    );

    // Run again to verify idempotency.
    installHooks(projectDir, { repoRoot });
    const second = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
    assert.equal(second.hooks.SessionStart.length, 2);
    assert.equal(second.hooks.SessionEnd.length, 1);
    assert.equal(fs.readFileSync(settingsPath, 'utf8').endsWith('\n'), true);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('installHooks refuses symlinked .claude directories and target files', () => {
  const tmp = makeTempDir('nv-hooks-sym-');
  const origLstatSync = fs.lstatSync;
  try {
    const repoRoot = makeFixtureRepo(tmp);
    const projectDir = path.join(tmp, 'project');
    const outsideDir = path.join(tmp, 'outside');
    fs.mkdirSync(projectDir, { recursive: true });
    fs.mkdirSync(outsideDir, { recursive: true });

    const claudeDir = path.join(projectDir, '.claude');
    const hooksDir = path.join(claudeDir, 'hooks');
    const protectedTargets = [
      claudeDir,
      hooksDir,
      path.join(hooksDir, 'lib'),
      path.join(hooksDir, 'package.json'),
      path.join(claudeDir, 'settings.json'),
      path.join(hooksDir, 'vault-session-start.js'),
    ];

    for (const badPath of protectedTargets) {
      fs.lstatSync = (targetPath, ...rest) => {
        if (path.resolve(String(targetPath)) === path.resolve(badPath)) {
          return { isSymbolicLink: () => true };
        }
        return origLstatSync.call(fs, targetPath, ...rest);
      };
      assert.throws(
        () => installHooks(projectDir, { repoRoot }),
        /Refusing to write through symlink/,
        `expected symlink rejection for ${badPath}`,
      );
    }

    // Real directory symlink/junction check on .claude.
    fs.lstatSync = origLstatSync;
    fs.symlinkSync(outsideDir, claudeDir, process.platform === 'win32' ? 'junction' : 'dir');
    assert.throws(
      () => installHooks(projectDir, { repoRoot }),
      /Refusing to write through symlink/,
    );
  } finally {
    fs.lstatSync = origLstatSync;
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('installHooks throws on malformed settings.json without overwriting it', () => {
  const tmp = makeTempDir('nv-hooks-bad-');
  try {
    const repoRoot = makeFixtureRepo(tmp);
    const projectDir = path.join(tmp, 'project');
    const settingsPath = path.join(projectDir, '.claude', 'settings.json');
    fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
    const corrupt = '{ not valid json';
    fs.writeFileSync(settingsPath, corrupt, 'utf8');

    assert.throws(() => installHooks(projectDir, { repoRoot }), /Invalid JSON/);
    assert.equal(fs.readFileSync(settingsPath, 'utf8'), corrupt);
    assert.equal(fs.existsSync(path.join(projectDir, '.claude', 'hooks')), false);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('CLI supports --install-hooks standalone and returns exit 2 on unknown flag', () => {
  const tmp = makeTempDir('nv-cli-');
  try {
    const projectDir = path.join(tmp, 'proj');
    execFileSync(process.execPath, [THIS_SCRIPT, `--install-hooks=${projectDir}`], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const settings = JSON.parse(
      fs.readFileSync(path.join(projectDir, '.claude', 'settings.json'), 'utf8'),
    );
    assert.equal(settings.hooks.SessionStart.length, 1);
    assert.equal(settings.hooks.SessionEnd.length, 1);

    assert.throws(
      () => execFileSync(process.execPath, [THIS_SCRIPT, '--bogus-flag'], { stdio: 'pipe' }),
      (err) => err.status === 2,
    );
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
