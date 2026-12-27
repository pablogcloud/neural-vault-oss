'use strict';

const os = require('node:os');
const path = require('node:path');

// These optional hooks are installed by the user. They do not inspect client auth files.
module.exports = {
  api: process.env.NEURAL_VAULT_URL || process.env.BRAIN_API_URL || 'http://localhost:8100',
  token: process.env.NEURAL_VAULT_API_TOKEN || process.env.VAULT_API_TOKEN || process.env.BRAIN_API_TOKEN,
  state: process.env.NEURAL_VAULT_STATE_DIR || path.join(os.homedir(), '.neural-vault', '.state'),
};
