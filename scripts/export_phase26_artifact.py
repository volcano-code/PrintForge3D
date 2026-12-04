"""Export the exact completed Phase 2.6 artifact in transport-sized chunks."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPOSITORY = "volcano-code/PrintForge3D"
RUN_ID = 47287096506
SOURCE_COMMIT = "68814bcfd7dd9e951da153e20bf6a43c26d983f6"
ARTIFACT_ID = 15819403188
ARTIFACT_NAME = "geometric-summary-7cf75f9c51e236a69363e1349c9afec4af9732f6"
ARCHIVE_BYTES = 1024071349
ARCHIVE_SHA256 = "9219598f6f5dc8576bd7ef15e051f59955b83983bdc19108e46e654a05d39668"
PART_BYTES = 300 * 1024**2
API_ROOT = f"https://api.github.com/repos/{REPOSITORY}"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def main():
    token = os.environ["GITHUB_TOKEN"]
    opener = urllib.request.build_opener(NoRedirect())

    def authenticated_request(path):
        return urllib.request.Request(API_ROOT + path, headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "PrintForge3D-artifact-export",
        })

    def metadata(path):
        with opener.open(authenticated_request(path), timeout=60) as response:
            return json.load(response)

    run = metadata(f"/actions/runs/{RUN_ID}")
    if (run["id"] != RUN_ID or run["head_sha"] != SOURCE_COMMIT
            or run["repository"]["full_name"] != REPOSITORY
            or run["status"] != "completed" or run["conclusion"] != "success"):
        raise ValueError("Source run does not match the fixed completed experiment")
    artifact = metadata(f"/actions/artifacts/{ARTIFACT_ID}")
    if (artifact["id"] != ARTIFACT_ID or artifact["name"] != ARTIFACT_NAME
            or artifact["size_in_bytes"] != ARCHIVE_BYTES or artifact["expired"]
            or artifact["digest"] != "sha256:" + ARCHIVE_SHA256
            or artifact["workflow_run"]["id"] != RUN_ID
            or artifact["workflow_run"]["head_sha"] != SOURCE_COMMIT
            or artifact["workflow_run"]["repository_id"] != run["repository"]["id"]):
        raise ValueError("Source artifact metadata does not match the fixed archive")
    try:
        response = opener.open(
            authenticated_request(f"/actions/artifacts/{ARTIFACT_ID}/zip"), timeout=60,
        )
    except urllib.error.HTTPError as error:
        if error.code != 302:
            raise
        location = error.headers["Location"]
        error.close()
    else:
        response.close()
        raise ValueError("Expected an explicit signed archive redirect")
    parsed = urllib.parse.urlsplit(location)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Invalid signed archive location")

    # This is a fresh request with no GitHub Authorization header or cookies.
    request = urllib.request.Request(location, headers={
        "User-Agent": "PrintForge3D-artifact-export",
    })
    archive = Path("original-geometric.zip")
    digest = hashlib.sha256()
    count = 0
    with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as stream:
        while chunk := response.read(1024**2):
            count += len(chunk)
            if count > ARCHIVE_BYTES:
                raise ValueError("Downloaded archive exceeds its fixed byte count")
            digest.update(chunk)
            stream.write(chunk)
    if count != ARCHIVE_BYTES or digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Original archive byte count or SHA-256 mismatch")

    destination = Path("parts")
    destination.mkdir(exist_ok=False)
    parts = []
    with archive.open("rb") as source:
        offset = 0
        for index in range(4):
            length = min(PART_BYTES, ARCHIVE_BYTES - offset)
            name = f"part-{index:03d}.bin"
            part_digest = hashlib.sha256()
            remaining = length
            with (destination / name).open("wb") as output:
                while remaining:
                    block = source.read(min(1024**2, remaining))
                    if not block:
                        raise ValueError("Unexpected end of original archive")
                    output.write(block)
                    part_digest.update(block)
                    remaining -= len(block)
            parts.append({"index": index, "file": name, "offset": offset,
                          "size_bytes": length, "sha256": part_digest.hexdigest()})
            offset += length
        if offset != ARCHIVE_BYTES or source.read(1):
            raise ValueError("Fixed four-part split does not cover the exact archive")
    manifest = {
        "schema_version": "printforge-artifact-split-v1",
        "source": {"repository": REPOSITORY, "workflow_run_id": RUN_ID,
                   "source_commit": SOURCE_COMMIT, "artifact_id": ARTIFACT_ID,
                   "artifact_name": ARTIFACT_NAME, "size_bytes": ARCHIVE_BYTES,
                   "sha256": ARCHIVE_SHA256},
        "split": {"part_size_bytes": PART_BYTES, "part_count": 4},
        "parts": parts,
        "export": {"workflow_run_id": os.environ["GITHUB_RUN_ID"],
                   "source_commit": os.environ["GITHUB_SHA"]},
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"original_archive_verified": True, "source": manifest["source"],
                      "parts": parts}))


if __name__ == "__main__":
    main()
