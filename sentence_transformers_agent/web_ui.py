from pathlib import Path

from flask import Flask, render_template, jsonify, send_file, redirect, url_for, request
from werkzeug.middleware.proxy_fix import ProxyFix

from .state import AppState

BASE_DIR = Path(__file__).resolve().parent


class IngressPrefixMiddleware:
    def __init__(self, app):
        self.app = app

    def __call__(self, environ, start_response):
        ingress_path = environ.get("HTTP_X_INGRESS_PATH", "")
        if ingress_path:
            environ["SCRIPT_NAME"] = ingress_path
            path_info = environ.get("PATH_INFO", "")
            if path_info.startswith(ingress_path):
                environ["PATH_INFO"] = path_info[len(ingress_path) :] or "/"
        return self.app(environ, start_response)


def get_app(state: AppState) -> Flask:
    flask_app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_proto=1, x_host=1)
    flask_app.wsgi_app = IngressPrefixMiddleware(flask_app.wsgi_app)

    @flask_app.route("/")
    def index():
        return redirect(render_template("index.html", state=state))

    @flask_app.route("/reload")
    def reload():
        """Forces matchers to be reloaded on next use."""
        state.loader.clear_matchers()
        return redirect(url_for("index"))

    return flask_app
