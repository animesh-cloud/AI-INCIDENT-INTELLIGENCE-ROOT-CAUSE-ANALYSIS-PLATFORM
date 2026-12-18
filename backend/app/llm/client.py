"""LLM access (Gemini via the official `google-genai` SDK).

Only this module talks to the provider. It returns validated Pydantic objects
(structured output) and translates every provider failure into a small set of
application errors. The API key is never logged or included in an error message.

Retries: transient failures (503, 504, timeouts, and 429s that are positively
identified as a temporary rate limit) are retried with bounded exponential backoff
and jitter, honouring the provider's wait hint when there is one. Permanent errors,
exhausted daily/billing quotas and anything that cannot be classified are never retried.
"""

import email.utils
import logging
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import timezone
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import LLMProvider, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_jitter = random.random  # indirection so tests can control randomness


class LLMError(Exception):
    """Base class for LLM failures. Messages are safe to show to API clients.

    Optional diagnostics, filled in when a provider call failed: HTTP status, how many attempts were made,
    how long the provider asked us to wait (seconds) and the retry classification."""

    status_code: int | None = None
    attempts: int = 1
    retry_after_seconds: float | None = None
    classification: str | None = None


class LLMConfigurationError(LLMError):
    """No/invalid API key, unsupported provider, or unavailable model: fix the configuration."""


class LLMRateLimitError(LLMError):
    """Provider rate limit or quota exhausted."""


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""


class LLMProviderError(LLMError):
    """The provider failed or returned something unusable."""


class LLMClient(Protocol):
    model: str

    def generate_structured(self, system: str, prompt: str, schema: type[T]) -> T: ...


def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


# ------------------------------------------------------ retry classification
@dataclass(frozen=True)
class RetryDecision:
    retry: bool
    reason: str  # short label used in logs and tests, e.g. "transient_503", "daily_quota_exhausted"
    wait_hint: float | None = None  # seconds the provider asked us to wait, if it said


def parse_retry_after(value, now: float | None = None) -> float | None:
    """Seconds to wait from an HTTP Retry-After value: delta-seconds ("120") or an HTTP-date.

    Returns None when absent or invalid (negative, NaN, unparsable); a date in the past gives 0."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        if seconds < 0:
            return None
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = when.timestamp() - (time.time() if now is None else now)
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")  # google.rpc.RetryInfo.retryDelay, e.g. "33563s"
_BILLING_REASONS = {"BILLING_DISABLED", "ACCOUNT_STATE_INVALID", "BILLING_NOT_ACTIVE"}
# Not every 429 body that mentions "billing details" is a billing problem (all of them do), so only specific wording counts.
_BILLING_TEXT = re.compile(r"billing (is )?(not (enabled|active)|disabled)|billing account|prepayment|credits? (are|is) (depleted|exhausted)|insufficient (funds|credit)", re.I)
_DAILY_TEXT = re.compile(r"per day|daily", re.I)


def _error_items(exc) -> list[dict]:
    """The google.rpc detail objects of an SDK error (QuotaFailure, RetryInfo, ErrorInfo, ...), or []."""
    details = getattr(exc, "details", None)
    items = details.get("error", {}).get("details", []) if isinstance(details, dict) else []
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def _quota_ids(exc) -> list[str]:
    ids = []
    for item in _error_items(exc):
        for v in item.get("violations", []) if isinstance(item.get("violations"), list) else []:
            if isinstance(v, dict) and isinstance(v.get("quotaId"), str):
                ids.append(v["quotaId"])
    return ids


def provider_wait_hint(exc) -> float | None:
    """How long the provider asked us to wait: the Retry-After header if present and valid, else RetryInfo.retryDelay."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        header = headers.get("retry-after") if headers is not None else None
    except Exception:  # an unfamiliar response object: ignore the header rather than fail
        header = None
    seconds = parse_retry_after(header)
    if seconds is not None:
        return seconds
    for item in _error_items(exc):
        m = _DURATION.match(str(item.get("retryDelay", "")))
        if m:
            return float(m.group(1))
    return None


def _classify_429(exc, hint: float | None, max_delay: float) -> RetryDecision:
    """Only a 429 that is positively a temporary rate limit is retried; unknown means no retry (fail safe)."""
    message = str(getattr(exc, "message", "") or "")
    quota_ids = [q.lower() for q in _quota_ids(exc)]
    reasons = {str(i.get("reason", "")).upper() for i in _error_items(exc)}
    if any("perday" in q for q in quota_ids) or _DAILY_TEXT.search(message):
        return RetryDecision(False, "daily_quota_exhausted", hint)
    if reasons & _BILLING_REASONS or _BILLING_TEXT.search(message):
        return RetryDecision(False, "billing_quota_exhausted", hint)
    if hint is not None and hint > max_delay:
        return RetryDecision(False, "rate_limit_wait_exceeds_max_delay", hint)
    if hint is not None or any("perminute" in q or "persecond" in q for q in quota_ids):
        return RetryDecision(True, "temporary_rate_limit", hint)
    return RetryDecision(False, "quota_unclassified", hint)


def classify_failure(exc: Exception, max_delay: float) -> RetryDecision:
    """Decide whether a provider failure is worth retrying. Pure function of the exception."""
    import httpx
    from google.genai import errors

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return RetryDecision(True, "timeout")
    if not isinstance(exc, errors.APIError):
        return RetryDecision(False, "unexpected_error")
    code, hint = exc.code, provider_wait_hint(exc)
    if code in (503, 504):
        if hint is not None and hint > max_delay:
            return RetryDecision(False, "provider_wait_exceeds_max_delay", hint)
        return RetryDecision(True, f"transient_{code}", hint)
    if code == 429:
        return _classify_429(exc, hint, max_delay)
    return RetryDecision(False, f"permanent_{code}", hint)


def _human_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"about {seconds / 3600:.0f} h"
    if seconds >= 60:
        return f"about {seconds / 60:.0f} min"
    return f"about {max(1, round(seconds))} s"


class GeminiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        retry_max_delay: float | None = None,
        client=None,  # injectable for tests
    ):
        self._api_key = settings.llm_api_key if api_key is None else api_key
        self.model = model or settings.llm_model
        self.timeout_seconds = timeout_seconds or settings.llm_timeout_seconds
        self.max_retries = max(0, settings.llm_max_retries if max_retries is None else max_retries)
        self.retry_max_delay = max(0.0, settings.llm_retry_max_delay_seconds if retry_max_delay is None else retry_max_delay)
        self.retry_base_delay = min(
            max(0.0, settings.llm_retry_base_delay_seconds if retry_base_delay is None else retry_base_delay),
            self.retry_max_delay,
        )
        if not self._api_key and client is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Add it to backend/.env (see README: Gemini setup)."
            )
        self._client = client

    def _sdk(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
        return self._client

    def generate_structured(self, system: str, prompt: str, schema: type[T]) -> T:
        """Call the model and return its answer parsed into `schema`."""
        from google.genai import types

        config = dict(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
        )
        if settings.llm_thinking_level:
            config["thinking_config"] = types.ThinkingConfig(thinking_level=settings.llm_thinking_level)

        attempt = 0  # number of retries made so far
        while True:
            started = time.monotonic()
            try:
                response = self._sdk().models.generate_content(
                    model=self.model, contents=prompt, config=types.GenerateContentConfig(**config)
                )
                logger.info("LLM call ok: model=%s, %.1fs", self.model, time.monotonic() - started)
                return self._parse(response, schema)
            except LLMError:
                raise
            except Exception as exc:
                decision = classify_failure(exc, self.retry_max_delay)
                error = self._translate(exc, decision)
                error.status_code = getattr(exc, "code", None)
                error.attempts = attempt + 1
                error.retry_after_seconds = decision.wait_hint
                error.classification = decision.reason
                elapsed = time.monotonic() - started
                if decision.retry and attempt < self.max_retries:
                    delay = self.retry_delay(attempt, decision.wait_hint)
                    logger.warning(
                        "LLM call failed, retrying: model=%s, %s [%s] after %.1fs, attempt %d of %d, waiting %.1fs",
                        self.model, type(error).__name__, decision.reason, elapsed, attempt + 1, self.max_retries + 1, delay,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                logger.warning(
                    "LLM call failed, not retrying: model=%s, %s [%s] after %.1fs, attempt %d%s",
                    self.model, type(error).__name__, decision.reason, elapsed, attempt + 1,
                    " (retries exhausted)" if decision.retry else "",
                )
                if attempt:
                    error.args = (f"{error.args[0]} Gave up after {attempt + 1} attempts.",)
                raise error from None  # `from None`: the SDK exception text may echo request details

    def retry_delay(self, retry_number: int, hint: float | None = None) -> float:
        """Seconds to wait before retry number `retry_number` (0-based). Never exceeds `retry_max_delay`.

        Exponential backoff base*2^n capped at the maximum, with "equal jitter" (half fixed, half random) so many
        clients do not retry in lockstep. A provider wait hint is a minimum: the delay is at least the hint (plus a
        little jitter) and at least the backoff, still capped."""
        # The exponent is capped so absurd retry counts cannot overflow (2.0**1024 raises); the result is
        # clamped to the maximum delay anyway, so behaviour is unchanged for every realistic setting.
        capped = min(self.retry_max_delay, self.retry_base_delay * (2.0 ** min(retry_number, 1000)))
        delay = capped / 2 + _jitter() * capped / 2
        if hint is not None:
            delay = max(delay, hint + _jitter() * self.retry_base_delay * 0.25)
        return min(delay, self.retry_max_delay)

    def _parse(self, response, schema: type[T]) -> T:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        try:  # fall back to the raw text if the SDK could not parse it
            return schema.model_validate_json(response.text or "")
        except (ValidationError, ValueError) as exc:
            raise LLMProviderError("The model returned an answer that does not match the required format.") from exc

    def _translate(self, exc: Exception, decision: RetryDecision | None = None) -> LLMError:
        import httpx
        from google.genai import errors

        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return LLMTimeoutError(f"The LLM did not respond within {self.timeout_seconds:.0f}s.")
        if isinstance(exc, errors.APIError):
            code = exc.code
            message = _scrub(str(getattr(exc, "message", "") or ""), self._api_key).lower()
            if code == 504:
                return LLMTimeoutError("The LLM provider timed out (504). Try again.")
            if code == 429:
                reason, hint = (decision.reason, decision.wait_hint) if decision else ("quota_unclassified", None)
                wait = f" The provider suggests waiting {_human_duration(hint)}." if hint is not None else ""
                if reason == "daily_quota_exhausted":
                    return LLMRateLimitError("LLM daily quota exhausted (rate limit or quota exceeded); retrying will not help." + wait)
                if reason == "billing_quota_exhausted":
                    return LLMRateLimitError("LLM billing or credit quota exhausted (rate limit or quota exceeded). Check the API plan and billing." + wait)
                if reason in ("temporary_rate_limit", "rate_limit_wait_exceeds_max_delay"):
                    return LLMRateLimitError("LLM rate limit or quota exceeded (temporary rate limit)." + wait)
                return LLMRateLimitError("LLM rate limit or quota exceeded. Wait and retry, or check the API plan." + wait)
            if code in (401, 403) or (code == 400 and "api key" in message):
                return LLMConfigurationError("The LLM provider rejected the API key. Check GEMINI_API_KEY in backend/.env.")
            if code == 404:
                return LLMConfigurationError(
                    f"Model '{self.model}' is not available for this API key. Set LLM_MODEL to a supported model."
                )
            if code == 400 and "thinking" in message:
                return LLMConfigurationError("The model does not support LLM_THINKING_LEVEL; change or clear it.")
            if code == 503:
                return LLMProviderError("The LLM model is overloaded (HTTP 503). Retry shortly, or set LLM_MODEL to another model.")
            return LLMProviderError(f"The LLM provider returned an error (HTTP {code}).")
        return LLMProviderError(f"Unexpected LLM failure ({type(exc).__name__}).")


def get_llm_client() -> LLMClient:
    """Client for the configured provider (LLM_PROVIDER / LLM_MODEL)."""
    if settings.llm_provider is LLMProvider.GEMINI:
        return GeminiClient()
    raise LLMConfigurationError(
        f"LLM provider '{settings.llm_provider.value}' is not implemented yet; set LLM_PROVIDER=gemini."
    )
