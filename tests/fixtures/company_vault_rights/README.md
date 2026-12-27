# Legacy rights fixtures

The schema and importer preserve the version before the rights column became nullable. The legacy column uses `rights TEXT NOT NULL DEFAULT 'unknown'`. The migration tests check existing data and access behavior against these files.

personal_mode_payload.json is the personal-mode search and read body the earlier server returned for the labeled note. capital_service_read.json is the GET /notes body the earlier server returned for surface "Service".
