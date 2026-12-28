"""Vercel ASGI entrypoint for the FastAPI backend."""

from letty.main import create_app

app = create_app()
