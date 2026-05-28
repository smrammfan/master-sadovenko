from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.rag import build_index  # noqa: E402


async def main() -> None:
    settings = get_settings()
    await build_index(settings)
    print(f"Built RAG index at {settings.rag_index_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())

