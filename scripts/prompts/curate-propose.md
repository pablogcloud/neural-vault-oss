You are analyzing a CLUSTER of notes from a Neural Vault that share
semantic similarity but don't fit cleanly into the existing taxonomy.

Your task: decide whether this cluster represents a real, durable domain
that deserves its own taxonomy value, OR whether it's noise / overlap
with existing categories and should be left alone.

## The current taxonomy (axes + existing values)

```
{{taxonomy_yaml}}
```

## The cluster

Cluster size: {{cluster_size}} notes
Centroid distance from nearest existing value's centroid: {{centroid_distance}}
Sampled note titles + first lines (representative subset):

{{cluster_samples}}

## Your task

Output a single JSON object on stdout. No prose outside the JSON.

Schema:
```
{
  "verdict": "propose_new" | "fits_existing" | "noise",
  "axis": "<subject|industry|practice>",  // only if verdict=propose_new
  "value": "<lowercase-kebab-slug>",      // only if verdict=propose_new
  "description": "<1-2 sentence description>",  // only if propose_new
  "fits_existing_tag": "<axis>:<value>",  // only if verdict=fits_existing
  "rationale": "<one sentence, max 30 words>",
  "confidence": 0.0-1.0
}
```

## Decision rules

1. **`propose_new`** ONLY when:
   - The cluster has a clear, durable domain identity (not just "stuff the user
     was doing this month")
   - No existing axis value fits without distortion
   - Cluster size >= 20 (smaller clusters → noise OR `fits_existing`)
   - The proposed value would be useful as a HUB anchor (i.e., future
     content of this kind will plausibly accumulate)

2. **`fits_existing`** when:
   - The cluster is real, but an existing taxonomy value captures it
     (maybe with `region:*` or another secondary)
   - Return the best-fit `<axis>:<value>`

3. **`noise`** when:
   - The cluster is incidental — short notes, transient session details,
     no durable theme
   - The cluster spans multiple legitimate categories (mixed signal)
   - Confidence < 0.5 you can defensibly label it

4. **Value naming**: lowercase, kebab-case, ASCII only, single word or two
   hyphen-joined words. Examples: `prediction-markets`, `defi-protocols`,
   `client-onboarding`. Bad: `Stuff_Owner_Likes`, `randomthings`, `pm-2`.

## Anti-patterns (do NOT do these)

- Don't propose a value just because the cluster is large — it must
  represent a DURABLE domain, not a temporary work pulse.
- Don't propose a value that's just a tighter version of an existing one
  (e.g., `practice:scoping-engagement` when `practice:methodology` covers it).
- Don't over-segment. If the cluster fits `industry:trading`, don't split
  it into `industry:perp-trading` and `industry:spot-trading`.
- Don't propose a `subject:*` value that's the name of a single client —
  those auto-populate as `subject:client-<slug>` separately.
