#!/usr/bin/env python3
"""Seed built-in demo personnel (STF-101, VIP-201) into LCC SQLite if empty."""

import asyncio
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
from sqlalchemy import select

APP_ROOT = Path("/app")
if "lcc_server" not in sys.modules:
    pkg = types.ModuleType("lcc_server")
    pkg.__path__ = [str(APP_ROOT)]
    pkg.__file__ = str(APP_ROOT / "__init__.py")
    sys.modules["lcc_server"] = pkg
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

_storage_dir = Path(os.getenv("LCC_STORAGE_DIR", "/data/storage"))
for _sub in ("", "snaps", "gallery", "exports"):
    (_storage_dir / _sub).mkdir(parents=True, exist_ok=True)

from lcc_server.app.core.config import settings
from lcc_server.app.core.database import AsyncSessionLocal
from lcc_server.app.db.init_db import init_database
from lcc_server.app.models.person import Person, PersonEmbedding
from lcc_server.app.models.watchlist import Watchlist


def _norm_vec(raw):
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size != 512:
        return None
    n = float(np.linalg.norm(arr))
    if not np.isfinite(n) or n < 1e-6:
        return None
    return (arr / n).astype(np.float32)


async def seed_demo_persons() -> None:
    await init_database()
    gallery_dir = Path(os.getenv("DEMO_GALLERY_DIR", "/demo_gallery"))
    seed_file = gallery_dir / "gallery_seed.json"
    if not seed_file.is_file():
        return

    with open(seed_file, "r", encoding="utf-8") as f:
        seed_data = json.load(f)

    storage_root = Path(settings.STORAGE_DIR)
    async with AsyncSessionLocal() as session:
        existing_any = (await session.execute(select(Person.id).limit(1))).first()
        if existing_any is not None:
            return

        wl_rows = (await session.execute(select(Watchlist))).scalars().all()
        wl_map = {w.code: w.id for w in wl_rows}

        for p_cfg in seed_data.get("persons", []):
            code = p_cfg["person_code"]
            dest_dir = storage_root / "gallery" / code
            dest_dir.mkdir(parents=True, exist_ok=True)

            rel_avatar = None
            src_img = gallery_dir / p_cfg["avatar_file"]
            if src_img.is_file():
                shutil.copy2(src_img, dest_dir / "profile.jpg")
                rel_avatar = f"gallery/{code}/profile.jpg"

            person = Person(
                person_code=code,
                full_name=p_cfg["full_name"],
                department=p_cfg.get("department"),
                job_title=p_cfg.get("job_title"),
                watchlist_id=wl_map.get(p_cfg.get("watchlist_code", "STAFF")),
                avatar_path=rel_avatar,
                notes="عضو پیش‌فرض گالری (هماهنگ با ایندکس FAISS لبه)",
                is_active=True,
            )
            session.add(person)
            await session.flush()

            emb_list = p_cfg.get("embeddings") or ([p_cfg["embedding"]] if p_cfg.get("embedding") else [])
            for raw_emb in emb_list:
                nv = _norm_vec(raw_emb)
                if nv is not None:
                    session.add(
                        PersonEmbedding(
                            person_id=person.id,
                            embedding_vector=nv.tobytes(),
                            photo_path=rel_avatar,
                            quality_score=0.92,
                        )
                    )
            print(f"[lcc-seed] Seeded demo person: {code} ({p_cfg['full_name']})")

        await session.commit()


if __name__ == "__main__":
    if os.getenv("LCC_DEMO_MODE", "true").lower() in ("1", "true", "yes"):
        asyncio.run(seed_demo_persons())
