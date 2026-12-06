"""ASGI entry point. Run with uvicorn app:app."""
from caca.api import create_app

app = create_app()
