import io
import os
import re
from pathlib import Path
import pytest
from satquery.conversation.upload_manager import UploadManager, sanitize_filename, MAX_UPLOAD_BYTES

def test_security_hardening():
    print("Executing Security & Reliability Hardening Audit...")

    # 1. Path Traversal Defense
    malicious_names = [
        "../../etc/passwd",
        "..\\..\\Windows\\System32\\cmd.exe",
        "....//....//boot.ini",
        "/etc/shadow",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "nested/../../secret_token.json"
    ]
    for bad_name in malicious_names:
        clean = sanitize_filename(bad_name)
        assert "/" not in clean and "\\" not in clean, f"Path traversal character survived: {clean}"
        assert not clean.startswith(".."), f"Relative traversal survived: {clean}"
        assert not clean.startswith("."), f"Hidden file prefix survived: {clean}"
        print(f"[PASS] Traversal sanitized: '{bad_name}' -> '{clean}'")

    # 2. Upload Size Limit Enforcement
    upload_mgr = UploadManager()
    oversized_bytes = b"0" * (MAX_UPLOAD_BYTES + 1024)
    try:
        upload_mgr.process_file_bytes(
            file_bytes=oversized_bytes,
            filename="oversized_test.png",
            session_id="sec_test_session"
        )
        assert False, "Oversized upload should have been rejected"
    except ValueError as e:
        assert "exceeds maximum allowable size" in str(e)
        print(f"[PASS] File size limit enforced: {len(oversized_bytes)} bytes correctly rejected (> 50MB)")

    # 3. Disallowed File Extensions
    disallowed_files = ["malware.exe", "script.sh", "payload.py", "index.html", "exploit.bat", "webshell.php"]
    for bad_ext_file in disallowed_files:
        try:
            upload_mgr.process_file_bytes(
                file_bytes=b"dummy content",
                filename=bad_ext_file,
                session_id="sec_test_session"
            )
            assert False, f"Disallowed extension {bad_ext_file} should have been rejected"
        except ValueError as e:
            assert "unsupported" in str(e).lower()
            print(f"[PASS] Disallowed extension rejected: '{bad_ext_file}'")

    # 4. Cleanup of Corrupted Uploads
    corrupted_bytes = b"\x89PNG\r\n\x1a\nCORRUPTED_TRUNCATED_BYTES"
    try:
        upload_mgr.process_file_bytes(
            file_bytes=corrupted_bytes,
            filename="corrupt.png",
            session_id="sec_test_session"
        )
        assert False, "Corrupted image should have triggered validation failure"
    except ValueError as e:
        assert "Corrupted or invalid raster format" in str(e)
        # Verify no orphaned file left behind in session dir
        s_dir = upload_mgr.base_dir / "sec_test_session"
        assert not any("corrupt" in f.name for f in s_dir.glob("*"))
        print("[PASS] Corrupted file immediately unlinked and removed from filesystem")

    # 5. Repository Secret & API Key Scan
    secret_patterns = [
        (r'(?i)api[_-]?key\s*=\s*[\'"][a-zA-Z0-9_\-]{20,}[\'"]', "Generic API Key"),
        (r'sk-[a-zA-Z0-9]{32,}', "OpenAI Secret Key"),
        (r'ghp_[a-zA-Z0-9]{36}', "GitHub Personal Access Token"),
        (r'AIza[0-9A-Za-z\-_]{35}', "Google API Key"),
        (r'AKIA[0-9A-Z]{16}', "AWS Access Key ID")
    ]
    repo_root = Path(__file__).resolve().parents[1]
    code_files = list(repo_root.glob("satquery/**/*.py")) + list(repo_root.glob("scripts/**/*.py"))
    
    secrets_found = []
    for fpath in code_files:
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            for pattern, sec_type in secret_patterns:
                matches = re.findall(pattern, content)
                if matches:
                    secrets_found.append((fpath.name, sec_type, matches))

    assert len(secrets_found) == 0, f"Found hardcoded secrets in repository: {secrets_found}"
    print(f"[PASS] Secret scan audited {len(code_files)} source files: ZERO hardcoded secrets detected")

    print("\n==============================================")
    print("ALL SECURITY & HARDENING AUDITS PASSED (100%)")
    print("==============================================")

if __name__ == "__main__":
    test_security_hardening()
