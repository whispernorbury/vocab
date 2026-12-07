"""Download verified model weights into the per-user model directory."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import Request, urlopen

# Each artifact matches the weights used in mocab.
DOWNLOADS = {
    "llama-3.2-3b": (
        "bartowski/Llama-3.2-3B-Instruct-GGUF", "main",
        "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
    ),
    "qwen3-1.7b": (
        "unsloth/Qwen3-1.7B-GGUF", "cc27747d7419139e44ba97777c2f2fd5dca92ee1",
        "ba491cf470c3cadc624e4c8d6c9a27c998809e8ba8eb938d1689ae87e024b6b7",
    ),
    "qwen3-8b": (
        "Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974",
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
    ),
}


def download_model(profile, destination, progress):
    repository, revision, expected = DOWNLOADS[profile]
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{destination.name}?download=true"
    request = Request(url, headers={"User-Agent": "vocab", "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    received = 0
    reported = 0.0
    temporary = None
    try:
        with urlopen(request, timeout=30) as response, NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False,
        ) as file:
            temporary = Path(file.name)
            length = response.headers.get("Content-Length", "")
            total = int(length) if length.isdecimal() and int(length) > 0 else None
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                now = monotonic()
                if now - reported >= 0.2:
                    progress(received, total)
                    reported = now
        if total is not None and received != total:
            raise ValueError("The download ended early. Press Enter to retry.")
        if digest.hexdigest() != expected:
            raise ValueError("Model checksum mismatch. Press Enter to retry.")
        temporary.replace(destination)
        progress(received, total)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
