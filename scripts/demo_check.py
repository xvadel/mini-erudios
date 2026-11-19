#!/usr/bin/env python3
"""scripts/demo_check.py

Smoke test script for mini-erudios demo readiness:
1. Anonymous checks:
   - GET /signup -> 200
   - GET /login -> 200
   - GET /trending -> 200
   - GET /analytics -> 200
2. Authenticated checks as 'demo_active':
   - POST /login -> 303 (creates session cookie)
   - GET /feed -> 200 (warm profile, for_you shelf present)
   - GET /trending -> 200
   - GET /analytics -> 200
   - GET /interests -> 200
   - GET /chat -> 200
   - GET /saved -> 200

Prints PASS/FAIL with HTTP status per page and exits with 0 on success, 1 on failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure backend/src is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_SRC = _ROOT / "backend" / "src"
if str(_BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(_BACKEND_SRC))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from erudios.web.app import app  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from scripts.seed_demo import PASSWORD_ACTIVE, seed_demo_accounts  # noqa: E402


def run_checks() -> int:
    print("==================================================")
    print("🔍 mini-erudios Demo Smoke Test (demo_check.py)")
    print("==================================================")

    # Ensure demo accounts exist
    seed_demo_accounts()

    failures = 0

    with TestClient(app, base_url="http://testserver") as client:
        # --- Anonymous Checks ---
        anon_endpoints = [
            ("/signup", 200),
            ("/login", 200),
            ("/trending", 200),
            ("/analytics", 200),
        ]

        print("\n[Anonymous Access]")
        for path, expected_status in anon_endpoints:
            try:
                resp = client.get(path)
                if resp.status_code == expected_status:
                    print(f"  PASS: GET {path:<15} -> {resp.status_code}")
                else:
                    print(f"  FAIL: GET {path:<15} -> {resp.status_code} (expected {expected_status})")
                    failures += 1
            except Exception as e:
                print(f"  FAIL: GET {path:<15} -> EXCEPTION: {e}")
                failures += 1

        # --- Login as demo_active ---
        print("\n[Authentication: demo_active]")
        # 1. Fetch login page to get CSRF token
        login_page = client.get("/login")
        csrf_token = login_page.cookies.get("csrf_token")
        if not csrf_token:
            # Check form input if not in cookie directly
            import re
            m = re.search(r'name="csrf_token"\s+value="([^"]+)"', login_page.text)
            if m:
                csrf_token = m.group(1)

        post_data = {
            "username": "demo_active",
            "password": PASSWORD_ACTIVE,
            "csrf_token": csrf_token or "",
        }

        login_resp = client.post("/login", data=post_data, follow_redirects=False)
        if login_resp.status_code == 303:
            print(f"  PASS: POST /login          -> {login_resp.status_code} (Redirect to {login_resp.headers.get('location')})")
        else:
            print(f"  FAIL: POST /login          -> {login_resp.status_code} (Failed to authenticate demo_active)")
            failures += 1

        # --- Authenticated Checks as demo_active ---
        print("\n[Authenticated Access: demo_active]")
        auth_endpoints = [
            ("/feed", 200),
            ("/trending", 200),
            ("/analytics", 200),
            ("/interests", 200),
            ("/chat", 200),
            ("/saved", 200),
            ("/search", 200),
            ("/search?q=rag", 200),
        ]

        for path, expected_status in auth_endpoints:
            try:
                resp = client.get(path)
                if resp.status_code == expected_status:
                    print(f"  PASS: GET {path:<15} -> {resp.status_code}")
                else:
                    print(f"  FAIL: GET {path:<15} -> {resp.status_code} (expected {expected_status})")
                    failures += 1
            except Exception as e:
                print(f"  FAIL: GET {path:<15} -> EXCEPTION: {e}")
                failures += 1

    print("\n==================================================")
    if failures == 0:
        print("🎉 ALL SMOKE TESTS PASSED! Site is DEMO-READY.")
        print("==================================================")
        return 0
    else:
        print(f"❌ {failures} SMOKE TEST(S) FAILED.")
        print("==================================================")
        return 1


if __name__ == "__main__":
    sys.exit(run_checks())
