#!/usr/bin/env node
'use strict';

const fs = require('fs');

const { api: BRAIN_API, token: BRAIN_API_TOKEN, state: STATE_DIR } = require('./lib/vault-settings.js');
const SESSION_FILE = `${STATE_DIR}/current_session.json`;
const LOG_FILE = `${STATE_DIR}/session-stop.log`;

function log(msg) {
    try {
        fs.appendFileSync(LOG_FILE, `[${new Date().toISOString()}] ${msg}\n`);
    } catch {}
}

const LOCK_DIR = `${STATE_DIR}/.locks`;

// Guards against the observed double-fire (SessionEnd invoked twice for the
// same session_id within milliseconds). O_CREAT|O_EXCL is atomic even under
// true concurrency, so exactly one invocation wins the lock.
function acquireSessionLock(sessionId) {
    try {
        fs.mkdirSync(LOCK_DIR, { recursive: true });
        fs.closeSync(fs.openSync(`${LOCK_DIR}/${sessionId}`, 'wx'));
        return true;
    } catch (e) {
        if (e && e.code === 'EEXIST') return false;
        log(`lock error (allowing run): ${e.message}`);
        return true; // fail open — don't silently drop session-end telemetry
    }
}

function releaseSessionLock(sessionId) {
    try { fs.unlinkSync(`${LOCK_DIR}/${sessionId}`); } catch {}
}

function readStdin() {
    return new Promise((resolve) => {
        let data = '';
        if (process.stdin.isTTY) return resolve('');
        process.stdin.setEncoding('utf8');
        process.stdin.on('data', (chunk) => { data += chunk; });
        process.stdin.on('end', () => resolve(data));
        // safety: bail if stdin never closes (e.g. manual test)
        setTimeout(() => resolve(data), 200);
    });
}

const STOPWORDS = new Set([
    'the','and','for','that','this','with','have','from','your','will','can','you','are','was','were',
    'has','had','not','but','any','all','one','two','out','use','its','about','into','some','more','most',
    'only','very','still','should','would','could','also','just','like','need','want','make','made','get',
    'got','put','let','see','look','tell','say','said','okay','sure','please','thanks','help','well','etc',
    'same','other','new','old','then','than','what','when','where','how','why','here','there','they','them',
    'their','our','my','me','his','her','him','she','him','who','which','who','whose','whom','am','be','is',
    'been','being','do','does','did','done','doing','having','having','an','to','of','in','on','at','by','as',
    'so','if','or','no','yes','too','off','via','per','one','first','last','next','prev','now','soon','before',
    'after','again','back','always','never','sometimes','often','seems','seem','seemed','using','used','use',
    'true','false','null','none','yeah','nope','sure','tool','tools','call','calls','call','running','run',
    'ran','want','wants','wanted','need','needs','needed','able','want','make','making','made','take','taken',
    'taking','give','given','giving','keep','keeps','kept','keeping','find','found','finding','finds','look',
    'looks','looked','looking','says','say','said','saying','tell','tells','told','telling','ask','asks',
    'asked','asking','answer','answers','answered','answering','think','thinks','thought','thinking',
    'know','knows','knew','knowing','feel','feels','felt','feeling','seem','seems','seemed','seeming',
    'great','good','bad','nice','cool','fine','right','wrong','same','different','similar','various',
    'thing','things','stuff','way','ways','time','times','part','parts','place','places','case','cases',
    'point','points','side','sides','end','ends','start','starts','started','starting','top','bottom',
    'left','right','front','back','side','center','middle','around','near','close','far','away','here',
    'there','everywhere','anywhere','somewhere','nowhere','today','yesterday','tomorrow','now','later',
    'soon','early','late','high','low','big','small','tall','short','long','wide','narrow','deep','shallow',
    'open','closed','empty','full','clear','clean','dirty','dry','wet','hot','cold','warm','cool','light',
    'dark','heavy','soft','hard','smooth','rough','sharp','dull','straight','curved','flat','round',
    'square','large','little','huge','tiny','tons','lots','few','many','much','enough','too','plenty',
    'whole','part','half','third','quarter','really','very','quite','rather','pretty','fairly','somewhat',
    'fully','partly','mostly','mainly','generally','usually','sometimes','often','rarely','never','always',
    'every','each','both','either','neither','none','any','all','some','others','another','same','similar',
    'different','various','several','multiple','single','few','many','much','more','less','least','most',
    'okay','yeah','yep','nope','huh','oh','ah','um','uh','hmm','hello','hi','hey','bye','thanks','sorry'
]);

// Reject tokens that look like UUIDs, hex blobs, session IDs, or
// fragments of the same. The session-end payload feeds into the brain's
// active_priorities graph; UUID fragments there saturate at confidence
// ~1.0 and drown out real topics.
const UUID_LIKE_RE = /^[0-9a-f]{4,}(-[0-9a-f]+)+$/;        // 'a9af2ba6-2ce4'
const HEX_BLOB_RE = /^[0-9a-f]+$/;                         // 'efe02', 'bd0f', 'd1d4'
function looksLikeIdentifier(tok) {
    if (UUID_LIKE_RE.test(tok)) return true;
    // Any token that is exclusively hex digits is almost always a UUID
    // fragment, hash, or session-id chunk. Real English/project words are
    // never made entirely of [0-9a-f] beyond rare 3-char tokens.
    if (HEX_BLOB_RE.test(tok)) return true;
    const letters = (tok.match(/[a-z]/g) || []).length;
    const digits = (tok.match(/[0-9]/g) || []).length;
    if (digits >= 3 && digits >= letters) return true;  // 'd58ef345' style
    return false;
}

// JSON-metadata / Claude-API field names that leak via pasted tool dumps.
// These would otherwise become "active priorities" at confidence 1.0.
// SYNC: mirrored verbatim in brain/api/patterns.py as _STRUCTURAL_TOPIC_TOKENS
// (the recurring_topic degeneracy filter) — one definition, two languages.
// Update BOTH sides together.
const JSON_KEY_DENYLIST = new Set([
    'tool_use','tool_result','session_id','sessionid','assistant','user',
    'message','content','payload','type','text','blocks','block','name',
    'input','output','stdout','stderr','args','arguments','params','param',
    'response','request','result','status','code','error','message_id',
    'turn','event','events','timestamp','ts','created_at','updated_at',
    'pid','ppid','etime','cwd','env','exec','run','running','exit','exited',
    'conf','hits','rule','rules','src','dst','log','logs','desc','description',
    'apps','desktop','command','commands','title','tags','tag','meta','metadata',
    'data','field','fields','key','keys','value','values','prop','props',
    'files','file','path','paths','dir','dirs','folder','folders',
    // Filesystem-path fragments (/home/user/projects/...)
    'users','projects','home'
]);

function tokenize(text) {
    const raw = text.toLowerCase().match(/[a-z][a-z0-9_-]{2,30}/g) || [];
    return raw.filter(t =>
        !looksLikeIdentifier(t) &&
        !JSON_KEY_DENYLIST.has(t)
    );
}

function extractFromTranscript(transcriptPath) {
    const userTexts = [];
    let latestAiTitle = null;

    try {
        const content = fs.readFileSync(transcriptPath, 'utf8');
        for (const line of content.split('\n')) {
            if (!line) continue;
            let d;
            try { d = JSON.parse(line); } catch { continue; }

            if (d.type === 'ai-title' && d.aiTitle) {
                latestAiTitle = String(d.aiTitle);
            }

            if (d.type === 'last-prompt' && d.lastPrompt) {
                userTexts.push(String(d.lastPrompt));
                continue;
            }

            if (d.type === 'user' && d.message) {
                const c = d.message.content;
                if (typeof c === 'string') userTexts.push(c);
                else if (Array.isArray(c)) {
                    for (const block of c) {
                        if (block && block.type === 'text' && block.text) {
                            userTexts.push(block.text);
                        }
                    }
                }
            }
        }
    } catch (e) {
        log(`transcript read failed: ${e.message}`);
        return { topics: [], summary: null };
    }

    // Strip Claude Code system tags + tool-result noise before tokenizing
    const cleaned = userTexts.map(t => String(t)
        .replace(/<local-command-caveat>[\s\S]*?<\/local-command-caveat>/g, ' ')
        .replace(/<system-reminder>[\s\S]*?<\/system-reminder>/g, ' ')
        .replace(/<command-name>[\s\S]*?<\/command-name>/g, ' ')
        .replace(/<command-message>[\s\S]*?<\/command-message>/g, ' ')
        .replace(/<command-args>[\s\S]*?<\/command-args>/g, ' ')
        .replace(/<local-command-stdout>[\s\S]*?<\/local-command-stdout>/g, ' ')
        .replace(/<user-prompt-submit-hook>[\s\S]*?<\/user-prompt-submit-hook>/g, ' ')
    ).join(' ');

    // Frequency score with a small boost for technical-looking tokens (hyphen / underscore / digit)
    const freq = {};
    for (const tok of tokenize(cleaned)) {
        if (STOPWORDS.has(tok)) continue;
        const boost = /[-_]/.test(tok) || /\d/.test(tok) ? 1.5 : 1.0;
        freq[tok] = (freq[tok] || 0) + boost;
    }

    const sorted = Object.entries(freq)
        .filter(([_, n]) => n >= 2)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 6)
        .map(([w]) => w);

    let summary = null;
    if (latestAiTitle && latestAiTitle.length > 4) {
        summary = latestAiTitle.length > 200 ? latestAiTitle.slice(0, 197) + '...' : latestAiTitle;
    } else if (sorted.length) {
        summary = `Session covered: ${sorted.slice(0, 4).join(', ')}`;
    }

    return { topics: sorted, summary };
}

// --- PORT-1: gated failure-distillation (ReasoningBank) ---
const NEGATION_RE = /\b(no|don't|stop|wrong|actually|instead|not what|nope|undo|revert)\b/i;

function gateSignals(transcriptPath) {
    // Self-contained from the transcript: count user-turn negations and detect git commits.
    let negations = 0, commits = 0;
    try {
        const lines = require('fs').readFileSync(transcriptPath, 'utf8').split('\n');
        for (const line of lines) {
            if (!line) continue;
            let d; try { d = JSON.parse(line); } catch { continue; }
            // count negations in user text
            if (d.type === 'user' && d.message) {
                const c = d.message.content;
                const txt = typeof c === 'string' ? c : Array.isArray(c) ? c.map(b => b && b.text || '').join(' ') : '';
                if (NEGATION_RE.test(txt)) negations++;
            }
            // detect git commits in assistant tool_use (Bash) blocks
            const blocks = d.message && Array.isArray(d.message.content) ? d.message.content : [];
            for (const b of blocks) {
                if (b && b.type === 'tool_use' && b.name === 'Bash' && b.input && /git commit/.test(b.input.command || '')) commits++;
            }
        }
    } catch (e) {
        log(`transcript read failed (gate signals): ${e.message}`);
    }
    return { negations, commits };
}

async function pickChatModel() {
    // LM Studio JIT-loads whatever's requested but won't serve chat completions
    // on an embedding model (400). Ask what's actually loaded and pick the
    // first id that isn't an embedding model, instead of hardcoding one.
    try {
        const resp = await fetch('http://localhost:1234/v1/models', { signal: AbortSignal.timeout(1000) });
        if (!resp.ok) return null;
        const data = await resp.json();
        const models = Array.isArray(data?.data) ? data.data : [];
        const chat = models.find((m) => m && typeof m.id === 'string' && !/embed/i.test(m.id));
        return chat ? chat.id : null;
    } catch {
        return null;
    }
}

async function judgeSession(summary, topics) {
    // Cheap local judge via LM Studio. Fail-open => null.
    const modelId = await pickChatModel();
    if (!modelId) { log('judge skipped: no chat model loaded in LM Studio'); return null; }
    try {
        const prompt = `You are judging a coding session. Reply with STRICT JSON only, no prose: {"outcome":"success|failure|mixed","what_worked":"<one specific reusable strategy or empty>","what_failed":"<one specific avoidable mistake as a guardrail, or empty>"}. Session topics: ${(topics||[]).join(', ')}. Session summary: ${summary || 'n/a'}.`;
        const resp = await fetch('http://localhost:1234/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                model: modelId,
                messages: [{ role: 'user', content: prompt }],
                temperature: 0.2, max_tokens: 200,
            }),
            signal: AbortSignal.timeout(25000),
        });
        if (!resp.ok) { log(`judge HTTP ${resp.status}`); return null; }
        const data = await resp.json();
        const content = data?.choices?.[0]?.message?.content || '';
        const m = content.match(/\{[\s\S]*\}/);
        if (!m) return null;
        const judge = JSON.parse(m[0]);
        if (!judge.outcome) return null;
        return judge;
    } catch (e) { log(`judge failed: ${e.message}`); return null; }
}

async function distillSession(transcriptPath, topics, summary) {
    if (!transcriptPath || process.env.NEURAL_VAULT_LOCAL_JUDGE !== '1') return;
    const { shouldDistill, toMemoryItem } = await import('./lib/distill.mjs');
    const { negations, commits } = gateSignals(transcriptPath);
    if (!shouldDistill({ commits, negations })) { log(`distill gate closed (c=${commits} n=${negations})`); return; }
    const judge = await judgeSession(summary, topics);
    if (!judge) { log('no judge result; skipping distill'); return; }
    const item = toMemoryItem(judge, { topics });
    // Map to the REAL vault endpoint: POST /patterns/record (params in query, evidence in body).
    // record_lesson is just record_pattern with type='lesson_rule', so failures => lesson_rule, successes => strategy.
    const type = item.kind === 'lesson' ? 'lesson_rule' : 'strategy';
    const params = new URLSearchParams({ type, description: item.rationale, confidence: '0.5', origin: 'session-distill' });
    const evidence = [{ title: item.title, topics: (item.tags || []).join(','), summary: item.description }];
    try {
        const r = await fetch(`${BRAIN_API}/patterns/record?${params.toString()}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${BRAIN_API_TOKEN}` },
            body: JSON.stringify(evidence),
            signal: AbortSignal.timeout(10000),
        });
        log(r.ok ? `distilled ${type}: ${item.rationale.slice(0,60)}` : `distill POST HTTP ${r.status}`);
    } catch (e) { log(`distill POST failed: ${e.message}`); }
}

async function main() {
    try {
        if (!fs.existsSync(SESSION_FILE)) {
            log('no session file, skipping');
            return;
        }
        if (!BRAIN_API_TOKEN) {
            log('no BRAIN_API_TOKEN, skipping');
            return;
        }
        const { session_id } = JSON.parse(fs.readFileSync(SESSION_FILE, 'utf8'));

        if (!acquireSessionLock(session_id)) {
            log(`duplicate SessionEnd for ${session_id}, skipping`);
            return;
        }

        // Once the lock is held, release it no matter what happens below —
        // a network hiccup on the POST calls must not leave it stuck forever
        // and block a legitimate later retry for this session_id.
        try {
            await runSessionEnd(session_id);
        } finally {
            releaseSessionLock(session_id);
        }
    } catch (e) {
        log(`error: ${e.message}`);
    }
}

async function runSessionEnd(session_id) {
    const stdinRaw = await readStdin();
    let transcriptPath = null;
    try {
        const hookInput = JSON.parse(stdinRaw);
        transcriptPath = hookInput.transcript_path || hookInput.transcriptPath || null;
    } catch {}

    let topics = [];
    let summary = null;
    if (transcriptPath && fs.existsSync(transcriptPath)) {
        const extracted = extractFromTranscript(transcriptPath);
        topics = extracted.topics;
        summary = extracted.summary;
        log(`extracted from ${transcriptPath}: topics=[${topics.join(',')}], summary="${(summary || '').slice(0, 80)}"`);
    } else {
        log(`no transcript path available (got: ${transcriptPath || 'null'}), posting empty metadata`);
    }

    try {
        const resp = await fetch(`${BRAIN_API}/sessions/${session_id}/end`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${BRAIN_API_TOKEN}`,
            },
            body: JSON.stringify({ topics, summary }),
        });
        if (!resp.ok) {
            log(`POST /sessions/${session_id}/end failed: HTTP ${resp.status}`);
        } else {
            log(`closed session ${session_id} with ${topics.length} topics`);
        }
    } catch (e) {
        log(`session-end POST failed: ${e.cause?.code || e.message}`);
    }

    try { await distillSession(transcriptPath, topics, summary); }
    catch (e) { log(`distill skipped: ${e.message}`); }

    if (fs.existsSync(SESSION_FILE)) {
        try { fs.unlinkSync(SESSION_FILE); } catch (e) { log(`session file unlink failed: ${e.message}`); }
    }
}

// Only run the hook when executed directly (node vault-session-stop.js).
// When required/imported (unit tests), export the pure helpers instead so the
// tokenizer and model-pick logic can be exercised without firing session-end.
if (require.main === module) {
    main();
}

module.exports = { tokenize, looksLikeIdentifier, pickChatModel, JSON_KEY_DENYLIST };
