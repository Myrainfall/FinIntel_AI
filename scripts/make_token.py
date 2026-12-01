"""Create a bearer token for FININTEL_AUTH=token and add its SHA-256 hash to a tokens file.

Usage: python scripts/make_token.py <user_id> [tokens_file]   (default tokens file: ./tokens.json, gitignored)
The token is printed once; only its hash is stored.
"""
import hashlib
import json
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finintel.rag.security import DEMO_USERS  # noqa: E402

user = sys.argv[1]
if user not in DEMO_USERS:
    sys.exit(f"unknown user {user}; choose from {sorted(DEMO_USERS)}")
path = Path(sys.argv[2] if len(sys.argv) > 2 else "tokens.json")
tokens = json.loads(path.read_text()) if path.exists() else {}
tok = secrets.token_urlsafe(32)
tokens[hashlib.sha256(tok.encode()).hexdigest()] = user
path.write_text(json.dumps(tokens, indent=2))
path.chmod(0o600)
print(f"token for {user} (shown once): {tok}")
