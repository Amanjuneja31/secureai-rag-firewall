import os
for _k, _v in dict(EMBEDDING_BACKEND="hash", USE_PRESIDIO="false", DATABASE_URL="sqlite:///:memory:",
                  SEED_DEMO="true", ALLOW_UNPROTECTED_DEMO="true", ADMIN_API_KEY="test-admin-key").items():
    os.environ.setdefault(_k, _v)  # CI can override, e.g. USE_PRESIDIO=true
