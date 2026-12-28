"""Public recipe pages: a separate, read-only web app (chef_backend.web.main:app).

It runs from the same image as the API but as its own service, needs no secrets
and must not import the AI, MCP or authenticated parts of the backend.
"""
