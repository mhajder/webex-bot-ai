"""Optional Sentry integration for error tracking and monitoring.

This module provides optional Sentry SDK integration for the Webex AI Bot.
If sentry-sdk is not installed or SENTRY_DSN is not configured, the bot
will continue to work normally without any monitoring.
"""

import logging
import os
import warnings
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from sentry_sdk.types import DataCollectionUserOptions, Event, Hint

# Suppress Pydantic serialization warnings from LiteLLM's response models
# These occur when Sentry's LiteLLM integration tries to serialize response objects
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
    module="pydantic.main",
)

logger = logging.getLogger(__name__)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a boolean value from an environment variable string.

    Args:
        value: The string value to parse (e.g., "true", "false", "1", "0")
        default: Default value if the string is None or empty

    Returns:
        The parsed boolean value
    """
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("true", "1", "yes", "on")


# Header and query names that identify the caller, from the sentry-sdk 3.x
# migration guide's stand-in for send_default_pii=False.
_IDENTIFYING_TERMS = ["forwarded", "-ip", "remote-", "via", "-user"]


def _data_collection(send_default_pii: bool) -> "DataCollectionUserOptions":
    """Build sentry-sdk 3.x ``data_collection`` from SENTRY_SEND_DEFAULT_PII.

    sentry-sdk 3.x dropped ``send_default_pii`` and by default collects user
    identity, LLM prompts and responses, HTTP bodies and stack frame
    variables. Opting out has to be spelled out per category; opting in keeps
    the SDK defaults except for stack frame variables.
    """
    if send_default_pii:
        # The default (True) sends frame locals unfiltered, so the Webex token
        # or an LLM API key held in a local goes out as-is. Denylist mode
        # replaces locals with secret-looking names (password, token, key, ...)
        # by [Filtered], as 2.x did.
        return {"stack_frame_variables": {"mode": "denylist", "terms": []}}
    return {
        "user_info": False,
        # Outgoing request and response bodies are LLM and MCP calls carrying
        # user prompts, thread history and tool results.
        "http_bodies": [],
        "graphql": {"document": False, "variables": False},
        # LiteLLMIntegration attaches prompts and completions as gen_ai data.
        "gen_ai": {"inputs": False, "outputs": False},
        "mcp": {"inputs": False, "outputs": False},
        "database_query_data": False,
        "queues": False,
        "http_headers": {
            "request": {"mode": "denylist", "terms": _IDENTIFYING_TERMS},
        },
        # 2.x sent no cookies at all without send_default_pii; a denylist
        # would still ship every cookie whose name looks harmless.
        "cookies": {"mode": "off"},
        "url_query_params": {"mode": "denylist", "terms": _IDENTIFYING_TERMS},
        # Stack frame locals hold prompts, thread history and tool results.
        "stack_frame_variables": False,
    }


# Mirrors sentry-sdk's built-in denylist for secret-looking names
# (sentry_sdk.data_collection._SENSITIVE_DENYLIST, a private name).
_SECRET_TERMS = (
    "auth",
    "token",
    "secret",
    "password",
    "passwd",
    "pwd",
    "key",
    "jwt",
    "bearer",
    "sso",
    "saml",
    "csrf",
    "xsrf",
    "credentials",
    "session",
    "sid",
    "identity",
)


def _scrub_nested(value: Any) -> Any:
    """Replace values under secret-looking keys at any depth by [Filtered]."""
    if isinstance(value, dict):
        return {
            k: "[Filtered]"
            if isinstance(k, str) and any(t in k.lower() for t in _SECRET_TERMS)
            else _scrub_nested(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_nested(v) for v in value]
    return value


def _scrub_frame_vars(event: "Event", _hint: "Hint") -> "Event":
    """Filter secrets nested inside stack frame variables.

    The SDK's denylist only checks the local's own name, so a dict local such
    as the ``kwargs`` passed to ``litellm.completion`` still ships its
    ``api_key`` entry as-is.
    """
    containers = [
        *((event.get("exception") or {}).get("values") or []),
        *((event.get("threads") or {}).get("values") or []),
    ]
    for container in containers:
        for frame in (container.get("stacktrace") or {}).get("frames") or []:
            if "vars" in frame:
                frame["vars"] = _scrub_nested(frame["vars"])
    return event


def init_sentry() -> bool:
    """Initialize Sentry SDK if available and configured.

    Environment Variables:
        SENTRY_DSN: Required. The Sentry DSN for your project.
        SENTRY_TRACES_SAMPLE_RATE: Sample rate for tracing (0.0 to 1.0). Default: 0.1
        SENTRY_SEND_DEFAULT_PII: Whether to send PII (user emails and names,
            LLM prompts and responses, HTTP bodies, stack frame variables with
            secret-looking names filtered, INFO-level log breadcrumbs and logs
            that contain message text). Default: false
        SENTRY_ENVIRONMENT: Environment name (e.g., production, staging)
        SENTRY_RELEASE: Release/version string
        SENTRY_PROFILE_SESSION_SAMPLE_RATE: Profile session sample rate. Default: 0.1
        SENTRY_PROFILE_LIFECYCLE: Profile lifecycle mode. Default: trace
        SENTRY_ENABLE_LOGS: Send application logs to Sentry Logs. Default: true

    Returns:
        bool: True if Sentry was successfully initialized, False otherwise.

    Note:
        This function will silently return False if sentry-sdk is not installed
        or if SENTRY_DSN is not configured.
    """
    sentry_dsn = os.getenv("SENTRY_DSN")

    if not sentry_dsn:
        # Sentry is not configured - this is fine, it's optional
        return False

    try:
        import sentry_sdk
        from sentry_sdk.integrations.litellm import LiteLLMIntegration
        from sentry_sdk.integrations.logging import LoggingIntegration
    except ImportError:
        logger.warning(
            "Sentry SDK not installed but SENTRY_DSN is configured. "
            "To enable Sentry monitoring, install it with: pip install webex-bot-ai[sentry]"
        )
        return False

    try:
        # Parse configuration from environment variables
        traces_sample_rate = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.1"))
        send_default_pii = _parse_bool(
            os.getenv("SENTRY_SEND_DEFAULT_PII"), default=False
        )
        environment: str | None = os.getenv("SENTRY_ENVIRONMENT")
        release: str | None = os.getenv("SENTRY_RELEASE")
        profile_session_sample_rate = float(
            os.getenv("SENTRY_PROFILE_SESSION_SAMPLE_RATE", "0.1")
        )
        raw_lifecycle = os.getenv("SENTRY_PROFILE_LIFECYCLE", "trace")
        profile_lifecycle: Literal["manual", "trace"] = (
            "manual" if raw_lifecycle == "manual" else "trace"
        )
        enable_logs = _parse_bool(os.getenv("SENTRY_ENABLE_LOGS"), default=True)

        # Get package version for default release
        if not release:
            from importlib.metadata import PackageNotFoundError, version

            try:
                release = version("webex-bot-ai")
            except PackageNotFoundError:
                release = None

        # Build integrations list
        integrations = [
            LiteLLMIntegration(),
        ]

        # INFO logs include user prompts and synced message text, so without
        # PII only WARNING and above are recorded as breadcrumbs and Sentry
        # logs. sentry-sdk 3.x no longer enables this integration by default
        # and its event_level now defaults to off, so it is always added to
        # keep logged errors reaching Sentry as events.
        log_level = logging.INFO if send_default_pii else logging.WARNING
        integrations.append(
            LoggingIntegration(
                level=log_level if enable_logs else None,  # Sentry logs
                breadcrumb_level=log_level,
                event_level=logging.ERROR,
            )
        )

        # Initialize Sentry
        sentry_sdk.init(
            dsn=sentry_dsn,
            traces_sample_rate=traces_sample_rate,
            data_collection=_data_collection(send_default_pii),
            environment=environment,
            release=release,
            profile_session_sample_rate=profile_session_sample_rate,
            profile_lifecycle=profile_lifecycle,
            integrations=integrations,
            before_send=_scrub_frame_vars,
        )

        logger.info(
            "Sentry monitoring enabled "
            "(traces_sample_rate=%.2f, send_default_pii=%s, environment=%s, release=%s)",
            traces_sample_rate,
            send_default_pii,
            environment or "default",
            release or "unknown",
        )
        return True

    except Exception as e:
        logger.error("Failed to initialize Sentry: %s", e, exc_info=True)
        return False


def capture_exception(error: Exception) -> None:
    """Capture an exception to Sentry if available.

    Args:
        error: The exception to capture.
    """
    try:
        import sentry_sdk

        sentry_sdk.capture_exception(error)
    except ImportError:
        pass  # Sentry not installed, silently ignore


def set_user_context(
    user_id: str, email: str | None = None, username: str | None = None
) -> None:
    """Set user context for Sentry events.

    The email and display name are only attached when SENTRY_SEND_DEFAULT_PII
    is enabled (data_collection["user_info"]); otherwise only the opaque user
    ID is sent, and only on error events: with user_info off, sentry-sdk 3.x
    leaves the user ID off Sentry logs and spans as well.

    Args:
        user_id: The unique user identifier.
        email: Optional user email.
        username: Optional display name.
    """
    try:
        import sentry_sdk

        user_data = {"id": user_id}
        data_collection = sentry_sdk.get_client().options.get("data_collection")
        if data_collection and data_collection.get("user_info"):
            if email:
                user_data["email"] = email
            if username:
                user_data["username"] = username
        sentry_sdk.set_user(user_data)
    except ImportError:
        pass  # Sentry not installed, silently ignore


def set_tag(key: str, value: str) -> None:
    """Set a tag for Sentry events.

    Args:
        key: The tag key.
        value: The tag value.
    """
    try:
        import sentry_sdk

        sentry_sdk.set_tag(key, value)
    except ImportError:
        pass  # Sentry not installed, silently ignore
