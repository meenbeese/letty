from __future__ import annotations

import pytest

from letty.config import Settings
from letty.tmdb import build_tmdb_client
from letty.tmdb_smoke import run_tmdb_smoke


@pytest.mark.live_tmdb
def test_live_tmdb_smoke_with_optional_token() -> None:
    settings = Settings()
    if build_tmdb_client(settings) is None:
        pytest.skip(
            "Set LETTY_TMDB_BEARER_TOKEN or LETTY_TMDB_API_KEY to run the live TMDB smoke test"
        )
    result = run_tmdb_smoke(settings)
    assert result.auth_mode in {"bearer", "api_key"}
    assert result.search_candidate_count >= 1
    assert result.tmdb_id > 0
    assert result.title.strip()
    assert result.detail_title.strip()
