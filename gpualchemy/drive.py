"""Google Drive storage."""

import json
import os
from pathlib import Path

from .config import MAX_DRIVE_FILES, OUTPUT_EXTENSIONS


def get_drive_service():
    """Build Google Drive service using OAuth user credentials or service account fallback."""
    from googleapiclient.discovery import build

    scopes = ["https://www.googleapis.com/auth/drive"]
    oauth_json = os.environ.get("GOOGLE_OAUTH_TOKEN_JSON")

    if oauth_json:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        token_info = json.loads(oauth_json)
        creds = Credentials.from_authorized_user_info(token_info, scopes=scopes)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        if not creds.valid:
            raise RuntimeError("Google OAuth credentials are invalid or expired")
    else:
        from google.oauth2 import service_account

        sa_info = json.loads(os.environ["GOOGLE_SERVICE_ACCOUNT_JSON"])
        creds = service_account.Credentials.from_service_account_info(sa_info, scopes=scopes)

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _shared_drive_params():
    """Return Google Drive API parameters needed for My Drive and Shared Drives."""
    params = {"supportsAllDrives": True, "includeItemsFromAllDrives": True}
    drive_id = os.environ.get("DRIVE_ID")
    if drive_id:
        params.update({"corpora": "drive", "driveId": drive_id})
    return params


def list_images(service, folder_id: str, file_id: str | None = None):
    """List image files in a Drive folder, optionally selecting one file."""
    if file_id:
        # files.list cannot query by id, so fetch the file and check it is in the input folder
        meta = (
            service.files()
            .get(
                fileId=file_id,
                fields="id, name, mimeType, size, parents, trashed",
                supportsAllDrives=True,
            )
            .execute()
        )
        if (
            meta.get("trashed")
            or folder_id not in meta.get("parents", [])
            or not meta.get("mimeType", "").startswith("image/")
        ):
            return []
        return [meta]

    q = f"'{folder_id}' in parents and trashed = false and mimeType contains 'image/'"
    files = []
    page_token = None
    while True:
        params = {
            "q": q,
            "fields": "nextPageToken, files(id, name, mimeType, size)",
            "pageSize": 100,
            **_shared_drive_params(),
        }
        if page_token:
            params["pageToken"] = page_token
        results = service.files().list(**params).execute()
        files.extend(results.get("files", []))
        if len(files) > MAX_DRIVE_FILES:
            raise RuntimeError(f"input folder exceeds the {MAX_DRIVE_FILES}-file limit")
        page_token = results.get("nextPageToken")
        if not page_token:
            return files


def list_output_names(service, folder_id: str) -> set[str]:
    """Return existing output filenames so repeated runs can be skipped safely."""
    names: set[str] = set()
    page_token = None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken, files(name)",
            "pageSize": 100,
            **_shared_drive_params(),
        }
        if page_token:
            params["pageToken"] = page_token
        result = service.files().list(**params).execute()
        names.update(item["name"] for item in result.get("files", []) if item.get("name"))
        page_token = result.get("nextPageToken")
        if not page_token:
            return names


def output_name(name: str, file_id: str, target_w: int, target_h: int) -> str:
    """Build an output name that is unique per source file and target size."""
    suffix = Path(name).suffix
    if suffix.lower() in OUTPUT_EXTENSIONS:
        stem, ext = name[: -len(suffix)], suffix.lower()
    else:
        stem, ext = name, ".jpg"
    return f"{stem}_{file_id}_{target_w}x{target_h}{ext}"


def download_file(service, file_id: str, dest_path: str):
    from googleapiclient.http import MediaIoBaseDownload

    request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    with open(dest_path, "wb") as f:
        downloader = MediaIoBaseDownload(f, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()


def upload_file(service, local_path: str, folder_id: str, filename: str):
    from googleapiclient.http import MediaFileUpload

    safe_filename = filename.replace("\\", "\\\\").replace("'", "\\'")
    q = f"name = '{safe_filename}' and '{folder_id}' in parents and trashed = false"
    existing = (
        service.files()
        .list(q=q, fields="files(id)", pageSize=10, **_shared_drive_params())
        .execute()
        .get("files", [])
    )

    media = MediaFileUpload(local_path, resumable=True)
    if existing:
        service.files().update(
            fileId=existing[0]["id"],
            media_body=media,
            supportsAllDrives=True,
        ).execute()
        return existing[0]["id"]

    meta = {"name": filename, "parents": [folder_id]}
    created = (
        service.files()
        .create(body=meta, media_body=media, fields="id", supportsAllDrives=True)
        .execute()
    )
    return created["id"]
