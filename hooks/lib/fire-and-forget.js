'use strict';

/**
 * Fire-and-forget HTTP POST that CANNOT stall the calling hook.
 *
 * An unawaited fetch() with an AbortController timeout still keeps the Node
 * process alive until the request settles (up to the timeout) — so a slow or
 * dead brain API would stall every PostToolUse hook up to 3s. Instead we spawn a
 * fully detached `curl` (new process group, stdio ignored, unref'd) and return
 * synchronously. The hook process can exit immediately; curl finishes (or times
 * out) on its own with no handle tying it to the parent.
 *
 * `opts.spawn` is injectable for tests.
 *
 * @returns {boolean} true if the child was launched, false if launching threw.
 */
function fireAndForgetPost(url, payload, opts) {
  opts = opts || {};
  const spawnFn = opts.spawn || require('child_process').spawn;
  const timeoutSec = opts.timeoutSec || 3;
  try {
    const withToken = typeof opts.token === 'string' && /^[A-Za-z0-9._~-]+$/.test(opts.token);
    const child = spawnFn(
      'curl',
      [
        '-sS', '--max-time', String(timeoutSec),
        '-X', 'POST',
        ...(withToken ? ['-H', '@-'] : []),
        '-H', 'Content-Type: application/json',
        '--data-binary', JSON.stringify(payload == null ? {} : payload),
        url,
      ],
      { detached: true, windowsHide: true, stdio: withToken ? ['pipe', 'ignore', 'ignore'] : 'ignore' }
    );
    if (child && typeof child.on === 'function') child.on('error', () => {});
    if (withToken && child?.stdin) {
      child.stdin.on('error', () => {});
      child.stdin.end(`Authorization: Bearer ${opts.token}\n`);
      child.stdin.unref?.();
    }
    if (child && typeof child.unref === 'function') child.unref();
    return true;
  } catch (_e) {
    return false; // never let a spawn failure surface into the hook
  }
}

module.exports = { fireAndForgetPost };
