import logging
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, url_for
from werkzeug.middleware.proxy_fix import ProxyFix

from .command_matcher import CommandMatchFailure, CommandMatchFailureReason
from .state import AppState
from .util import normalize_language

_LOGGER = logging.getLogger()

BASE_DIR = Path(__file__).resolve().parent


class IngressPrefixMiddleware:
    """Needed for Home Assistant ingress."""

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


def get_flask_app(state: AppState) -> Flask:
    flask_app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_proto=1, x_host=1)  # type: ignore[method-assign]
    flask_app.wsgi_app = IngressPrefixMiddleware(flask_app.wsgi_app)  # type: ignore[method-assign]

    @flask_app.route("/")
    def index() -> str:
        return render_template("index.html", state=state)

    @flask_app.route("/api/reload/<language>")
    def reload(language: str):
        """Forces matchers to be reloaded on next use."""
        state.loader.clear_matchers()
        return redirect(url_for("index"))

    @flask_app.route("/api/languages")
    def languages():
        """Returns list of available languages."""
        return jsonify(list(state.loader.lang_command_dirs.keys()))

    @flask_app.route("/api/commands/<language>")
    def commands(language: str):
        """Returns commands for a specific language."""
        matcher = state.loader.get_matcher(language)
        if not matcher:
            return jsonify([])

        disabled_set = state.disabled_commands.get(language, set())

        command_list = []
        for cmd in matcher.all_commands:
            templates = []
            if cmd.templates:
                for intent in cmd.templates.intents.values():
                    for intent_data in intent.data:
                        for sentence in intent_data.sentence_texts:
                            templates.append(sentence)

            command_list.append(
                {
                    "name": cmd.name,
                    "description": cmd.description or "",
                    "examples": cmd.examples or [],
                    "templates": templates,
                    "disabled": cmd.name in disabled_set,
                    "source_file": cmd.source_file,
                }
            )

        return jsonify(sorted(command_list, key=lambda x: x["name"]))

    @flask_app.route("/api/commands/<language>/disabled", methods=["POST"])
    def set_disabled_commands(language: str):
        """Set the disabled commands for a language."""
        data = request.get_json()
        disabled_names = data.get("disabled", [])
        state.disabled_commands[language] = set(disabled_names)
        return jsonify({"success": True})

    @flask_app.route("/api/commands/<language>/disabled")
    def get_disabled_commands(language: str):
        """Get the disabled commands for a language."""
        disabled_set = state.disabled_commands.get(language, set())
        return jsonify(list(disabled_set))

    @flask_app.route("/api/recognize/<language>", methods=["POST"])
    def recognize(language: str):
        """Recognize a command from text."""
        language = normalize_language(language)
        matcher = state.loader.get_matcher(language)
        if matcher is None:
            return jsonify({"type": "error", "error": "Language not supported"})

        text = request.get_data(as_text=True)
        command_match = matcher.match(
            text, disabled_commands=state.disabled_commands.get(language)
        )

        if isinstance(command_match, CommandMatchFailure):
            error_messages = {
                CommandMatchFailureReason.NO_COMMANDS: "No commands available",
                CommandMatchFailureReason.NO_MATCH: "No match found",
                CommandMatchFailureReason.BELOW_THRESHOLD: "Match below threshold",
                CommandMatchFailureReason.BELOW_MARGIN: "Match too close to another command",
            }
            return jsonify(
                {
                    "type": "error",
                    "error": error_messages.get(command_match.reason, "Unknown error"),
                }
            )

        return jsonify(
            {
                "type": "match",
                "match": {
                    "command": command_match.command.name,
                    "data": command_match.data,
                    "data_text": command_match.data_text,
                    "template": (
                        command_match.template_result.intent_sentence.text
                        if (
                            command_match.template_result
                            and command_match.template_result.intent_sentence
                        )
                        else None
                    ),
                    "margin": command_match.margin,
                },
            }
        )

    return flask_app
