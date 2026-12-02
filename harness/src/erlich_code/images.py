"""Making an image with an image model and saving it in the workspace."""

import base64
import binascii
import re
from dataclasses import dataclass
from time import perf_counter

import httpx

from erlich_code.openrouter import TIMEOUT_SECONDS, URL, OpenRouterError, number

IMAGE_MODEL = "google/gemini-2.5-flash-image"
IMAGE_FOLDER = "assets"
MAX_IMAGE_BYTES = 10_000_000
MAX_PROMPT_CHARS = 2000
DATA_URL = re.compile(r"data:image/[a-z+.-]+;base64,(.+)", re.DOTALL | re.IGNORECASE)
# What an image file starts with, so the extension matches the real content
SIGNATURES = [
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"GIF8", ".gif"),
]


@dataclass(frozen=True)
class Picture:
    data: bytes
    extension: str
    seconds: float
    cost: float | None
    note: str  # anything the model said besides the image


def extension_of(data):
    """The file extension for these bytes, or None if they are not an image."""
    for start, extension in SIGNATURES:
        if data.startswith(start):
            return extension
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def generate_image(api_key, model, description, transport=None):
    """Ask the image model for one picture. Raises OpenRouterError."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": description}],
        "modalities": ["image", "text"],
    }
    started = perf_counter()
    try:
        with httpx.Client(transport=transport, timeout=TIMEOUT_SECONDS) as client:
            response = client.post(
                URL, headers={"Authorization": f"Bearer {api_key}"}, json=payload
            )
    except httpx.HTTPError as error:
        raise OpenRouterError(f"Could not reach OpenRouter: {error}") from error
    seconds = perf_counter() - started

    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    if response.status_code != 200 or "error" in body:
        error = body.get("error")
        detail = error.get("message") if isinstance(error, dict) else None
        raise OpenRouterError(
            f"OpenRouter error {response.status_code}: {detail or 'no details given'}"
        )

    try:
        message = body["choices"][0]["message"]
        url = message["images"][0]["image_url"]["url"]
    except (KeyError, IndexError, TypeError):
        raise OpenRouterError(
            f"{model} sent no image. It may not make images, or it refused the request."
        ) from None
    found = DATA_URL.fullmatch(url) if isinstance(url, str) else None
    if not found:
        raise OpenRouterError("The image came back in a form this program cannot read.")
    try:
        data = base64.b64decode(found.group(1), validate=False)
    except (binascii.Error, ValueError):
        raise OpenRouterError("The image data was damaged.") from None
    extension = extension_of(data)
    if extension is None:
        raise OpenRouterError("The reply held data that is not a PNG, JPEG, GIF or WebP image.")
    if len(data) > MAX_IMAGE_BYTES:
        raise OpenRouterError("The image is too large to save.")

    usage = body.get("usage")
    cost = number(usage.get("cost"), (int, float)) if isinstance(usage, dict) else None
    content = message.get("content")
    return Picture(data, extension, seconds, cost, content.strip() if isinstance(content, str) else "")


def file_name(description):
    """A short, safe file name stem taken from the description."""
    words = re.findall(r"[a-z0-9]+", description.lower())
    return "-".join(words)[:40].strip("-") or "image"


def save_image(workspace, description, picture):
    """Save the picture under assets/ in the workspace, never replacing a file.
    Return its path relative to the workspace."""
    folder = workspace / IMAGE_FOLDER
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or folder.resolve().parent != workspace.resolve():
        raise OSError(f"{IMAGE_FOLDER} must be a normal folder inside the workspace.")
    stem = file_name(description)
    for number_ in range(1, 1000):
        name = f"{stem}{'' if number_ == 1 else f'-{number_}'}{picture.extension}"
        try:
            # "x" fails instead of replacing a file that is already there
            with open(folder / name, "xb") as file:
                file.write(picture.data)
        except FileExistsError:
            continue
        return f"{IMAGE_FOLDER}/{name}"
    raise OSError("Too many images with this name.")
