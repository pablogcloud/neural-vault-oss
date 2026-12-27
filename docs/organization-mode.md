# Multi-User Organization Mode (`COMPANY_VAULT=1`)

Neural Vault runs in single-owner **Personal Mode** by default. Set `COMPANY_VAULT=1` before process start to enable **Organization Mode**, adding role-gated multi-user access control, signed portal identity verification, business-unit scoping, and content rights labeling.

---

## Security & Role Model

Organization Mode authenticates every HTTP and MCP request via `brain/auth_company.py` and `brain/access.py` (fail-closed):

| Role | Credential | Access Scope |
| --- | --- | --- |
| **Admin** | `VAULT_ADMIN_TOKEN` (Bearer) | Full read/write access, profile management (`/profiles/*`), review queue (`/review/*`), admin notes, and maintenance endpoints. |
| **Portal Service + End User** | `VAULT_PORTAL_TOKEN` (Bearer) **plus** signed EdDSA JWT in `X-Vault-Identity` header | Evaluates the per-note read rule (`note_visible`) against the user's `owner`, `confidential`, `internal`, `projects`, `divisions`, `reviewProjects`, and `reviewDivisions` JWT claims. Enforces replay protection (`jti` cache) and short token lifetime (`exp - iat <= 60s`). |
| **Staff / Agent Profile** | Issued profile API key (`brain/profiles.py`) | Scoped to explicit `PROFILE_TOOL_ALLOW` MCP tools and session-gated lesson/insight capture (`POST /lessons/capture`, `session_insight`, `session_artifact`). Denied personal/admin tools. |

---

## Environment Configuration

Configure all organization-specific identifiers via environment variables — no code changes required:

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMPANY_VAULT` | `0` | Set to `1` before starting the Brain process to activate Organization Mode. |
| `VAULT_ADMIN_TOKEN` | none (required) | Bearer token for organization administrators. |
| `VAULT_PORTAL_TOKEN` | none (optional) | Bearer token for an upstream SSO/identity portal forwarding `X-Vault-Identity`. |
| `VAULT_IDENTITY_HEADER` | `x-vault-identity` | HTTP header carrying the portal-signed EdDSA JWT. |
| `VAULT_IDENTITY_ISSUER` | `neural-vault-auth` | Expected JWT `iss` claim. |
| `VAULT_IDENTITY_AUDIENCE` | `neural-vault-org` | Expected JWT `aud` claim. |
| `VAULT_IDENTITY_PUBLIC_KEY` | none | Ed25519 public key PEM (or JSON `{"kid": "...", "pem": "..."}`). |
| `VAULT_IDENTITY_KID` | none | Key ID when `VAULT_IDENTITY_PUBLIC_KEY` is raw PEM. |
| `VAULT_IDENTITY_PUBLIC_KEY_PREVIOUS` | none | Optional previous public key for zero-downtime key rotation. |
| `VAULT_IDENTITY_KID_PREVIOUS` | none | Key ID for the previous public key. |
| `VAULT_ORG_UNITS` | `unit-a,unit-b,unit-c` | Comma-separated organizational units accepted as `bu:<unit>` divisions in `/lessons/capture`. |
| `VAULT_INTERNAL_DOMAINS` | empty | Comma-separated internal hostnames (e.g. `acme.example.com,wiki.internal`) treated as inside-organization URLs by `brain/rights.py`. |
| `VAULT_INTERNAL_NAMES` | empty | Comma-separated organization names treated as own-work attribution in `brain/rights.py`. |
| `VAULT_PROFILES_FILE` | empty | Optional path to a JSON array of seed agent profiles (`[{"slug", "display_name", "employee_email", "surface"}]`) loaded by `ensure_seed_profiles()`. |
| `VAULT_ORG_MCP_NAME` | `org-neural-vault` | MCP server display name in Organization Mode. |
| `VAULT_ORG_PORTAL_URL` | empty | Optional portal MCP URL returned by `connect_org_portal`. |
| `VAULT_ORG_GUIDE_URL` | empty | Optional onboarding guide URL returned by `connect_org_portal`. |

---

## Rights Labeling (`brain/rights.py`)

When `COMPANY_VAULT=1`, writes are classified into four rights labels stored on `notes.rights`:

- `staff_work` — Original text authored by an authenticated non-service staff profile with no external source URL or third-party copyright/attribution markers.
- `licensed_citation` — Explicitly licensed external material.
- `supplier_internal` — Internal vendor or supplier material.
- `unknown` — Imported links, external URLs outside `VAULT_INTERNAL_DOMAINS`, or unverified attribution.

Rights labels never alter read authorization; they give compliance and downstream RAG consumers clean provenance metadata.
