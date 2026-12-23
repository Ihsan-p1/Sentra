"""
Unit tests for what API clients see when something fails inside the server.

An exception's text can carry file paths, hosts and credentials. It belongs in
the server log; the client gets a fixed message. Collaborators are faked, so no
database, server, or model weights are needed.
"""
import pytest
from fastapi import HTTPException

import api.routes as routes
from config.settings import settings
from pipeline.ingest import ArticleIngestor

SECRET = "postgresql://admin:hunter2@10.0.0.5:5432/Sentra1"


class FailingMemory:
    def clear_session(self, session_id):
        raise RuntimeError(SECRET)


class FailingIngestor:
    def __init__(self, error):
        self.error = error

    async def ingest_article(self, article, corpus_version=None):
        raise self.error

    async def get_corpus_versions(self, db=None):
        raise self.error


def article(media_source="antaranews"):
    return routes.ArticleRequest(title="t", content="c", media_source=media_source)


@pytest.fixture(autouse=True)
def no_ingest_key(monkeypatch):
    monkeypatch.setattr(settings, "INGEST_API_KEY", None)


@pytest.mark.asyncio
async def test_clear_chat_hides_the_error_and_logs_it(monkeypatch, capsys):
    monkeypatch.setattr(routes, "chatbot", type("C", (), {"memory": FailingMemory()})())

    with pytest.raises(HTTPException) as exc:
        await routes.clear_chat_endpoint(routes.ClearChatRequest(session_id="s"))

    assert exc.value.status_code == 500
    assert SECRET not in exc.value.detail
    assert SECRET in capsys.readouterr().out


@pytest.mark.asyncio
async def test_ingest_still_names_an_unsupported_source(monkeypatch):
    """The caller can fix this one, so the message must stay useful."""
    monkeypatch.setattr(routes, "ingestor", ArticleIngestor.__new__(ArticleIngestor))

    with pytest.raises(HTTPException) as exc:
        await routes.ingest_endpoint(article("not_an_outlet"), x_api_key=None)

    assert exc.value.status_code == 400
    assert "not_an_outlet" in exc.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError(SECRET), RuntimeError(SECRET)])
async def test_ingest_hides_any_other_error_and_logs_it(monkeypatch, capsys, error):
    """A ValueError from deeper down is a server fault, not the caller's mistake."""
    monkeypatch.setattr(routes, "ingestor", FailingIngestor(error))

    with pytest.raises(HTTPException) as exc:
        await routes.ingest_endpoint(article(), x_api_key=None)

    assert exc.value.status_code == 500
    assert SECRET not in exc.value.detail
    assert SECRET in capsys.readouterr().out


@pytest.mark.asyncio
async def test_health_hides_the_database_error_and_logs_it(monkeypatch, capsys):
    monkeypatch.setattr(routes, "chatbot", None)
    monkeypatch.setattr(routes, "ingestor", FailingIngestor(ConnectionError(SECRET)))

    result = await routes.health_check()

    assert "database_reachable" in result["degraded"]
    assert result["corpus"]["error"]
    assert SECRET not in str(result)
    assert SECRET in capsys.readouterr().out
