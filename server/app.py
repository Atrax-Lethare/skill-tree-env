"""OpenEnv-standard entry point.

The validator expects a module at server/app.py exposing the FastAPI `app`
object and a `main()` function at module scope. We import `app` from our
real implementation in src/skill_tree_env/server.py and define `main()`
locally so the validator sees it statically.
"""
import os

from skill_tree_env.server import app

__all__ = ["app", "main"]


def main() -> None:
    """Run the FastAPI app with uvicorn. Listens on $PORT (default 7860)."""
    import uvicorn
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()