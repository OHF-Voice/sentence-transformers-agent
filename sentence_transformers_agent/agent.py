import logging
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple

from .command_matcher import CommandMatchFailure
from .hass_api import HomeAssistant
from .state import AppState
from .util import get_environment, is_template_string, normalize_language

_LOGGER = logging.getLogger(__name__)

_ENV = get_environment()


async def async_converse(
    hass: HomeAssistant,
    text: str,
    language: str,
    state: AppState,
    satellite_id: Optional[str] = None,
) -> Tuple[bool, str]:
    language = normalize_language(language)
    matcher = state.loader.get_matcher(language)
    if matcher is None:
        return (False, "Language not supported")

    # Match command
    result = matcher.match(
        text, disabled_commands=state.disabled_commands.get(language)
    )
    if isinstance(result, CommandMatchFailure):
        return (False, "Command not recognized")

    _LOGGER.debug(
        "Matched command '%s' (%s)",
        result.command.name,
        "strict" if result.template_result else "fuzzy",
    )

    # Run checks in Home Assistant
    template_variables: Dict[str, Any] = {
        "slots": result.data or {},
        "slots_text": result.data_text or {},
    }
    if satellite_id:
        template_variables["satellite_id"] = satellite_id

    checks_passed = True
    if result.command.checks:
        check_data: Dict[str, Any] = {}
        for check in result.command.checks:
            if not check.before_intent:
                _LOGGER.debug("Skipping check '%s'", check.name)
                continue

            _LOGGER.debug("Running check '%s' in HA", check.name)
            check_result = await hass.render_template(check.check, template_variables)
            if isinstance(check_result, str):
                check_result = check_result.strip()

            if not bool(check_result):
                _LOGGER.debug("Command check '%s' failed", check.name)
                response = check.fail_response
                checks_passed = False
                break

            if isinstance(check_result, dict):
                check_data.update(check_result)

        template_variables["checks"] = check_data
        _LOGGER.debug("Check data: %s", check_data)

    if not checks_passed:
        return (False, "Checks failed")

    # NOTE: Templates here are rendered locally
    if result.command.actions:
        for action in result.command.actions:
            domain, service = action.action.split(".", maxsplit=1)
            action_data: Dict[str, Any] = {}
            action_target: Dict[str, Any] = {}

            if action.data:
                action_data = render_templates_recursive(
                    action.data, template_variables
                )

            if action.target:
                action_target = render_templates_recursive(
                    action.target.to_dict(), template_variables
                )

            _LOGGER.debug(
                "Running action: %s with target=%s, data=%s",
                action.action,
                action_target,
                action_data,
            )

            # TODO: handle responses
            await hass.trigger_service(
                domain,
                service,
                service_data=action_data,
                target=action_target,
            )

    if result.command.response:
        _LOGGER.debug("Rendering response template in HA")
        response = await hass.render_template(
            result.command.response, template_variables
        )
    else:
        # TODO: default response
        response = "Done"

    return (True, response)


def render_templates_recursive(data: Any, variables: Mapping[str, Any]) -> Any:
    # Template string handling
    if isinstance(data, str) and is_template_string(data):
        return render_template(data, variables)

    # Mapping (dict-like)
    if isinstance(data, Mapping):
        return {k: render_templates_recursive(v, variables) for k, v in data.items()}

    # Sequence (but not str/bytes)
    if isinstance(data, (list, tuple)):
        rendered = [render_templates_recursive(v, variables) for v in data]
        return rendered if isinstance(data, list) else tuple(rendered)

    return data


def render_template(
    template: str, variables: Optional[Mapping[str, Any]] = None
) -> Any:
    if variables is None:
        variables = {}

    _LOGGER.debug("Rendering template: '%s' with variables %s", template, variables)
    result = _ENV.from_string(template).render(**variables, min=min, max=max)
    if isinstance(result, str):
        result = " ".join(result.strip().split())

    return result
