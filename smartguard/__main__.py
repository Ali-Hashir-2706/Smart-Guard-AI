"""python -m smartguard            start the server
python -m smartguard passwd USER    create a user or reset a password"""
import argparse
import getpass
import logging

from .backend import auth
from .backend.config import Settings
from .backend.db import Database


def main():
    parser = argparse.ArgumentParser(prog="smartguard")
    parser.add_argument("command", nargs="?", default="serve", choices=["serve", "passwd"])
    parser.add_argument("username", nargs="?", default="admin")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    settings = Settings()
    if args.command == "passwd":
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        auth.set_password(Database(settings.data_dir / "smartguard.db"), args.username,
                          getpass.getpass("New password: "))
        print("Password saved.")
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    from .backend.app import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
