"""Gemini retry handling. Fully deterministic: the SDK is a fake, sleep is recorded (never waits) and jitter is
controlled. No network, no real key, no API quota. Error payloads mirror the shape of real Gemini errors
(google.rpc QuotaFailure / RetryInfo / ErrorInfo inside `error.details`)."""

import email.utils
import logging
import time

import httpx
import pytest
from google.genai import errors

from app.api.ask import _llm_http_error
from app.core.config import Settings
from app.llm import client as llm_module
from app.llm.client import (
    GeminiClient,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    classify_failure,
    parse_retry_after,
    provider_wait_hint,
)
from tests.test_llm_client import KEY, FakeSDK, Out, api_error, ok

DAILY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
# the real 429 message always mentions "billing details": it must NOT be read as a billing problem
REAL_429_TEXT = "You exceeded your current quota, please check your plan and billing details."


def rich_error(code, message="boom", status="X", quota_ids=(), retry_delay=None, reason=None, retry_after=None):
    """An SDK error shaped like the real thing: parsed JSON body in `details`, httpx response with headers."""
    details = []
    if quota_ids:
        details.append({"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaMetric": "x/generate_content", "quotaId": q} for q in quota_ids]})
    if reason:
        details.append({"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason, "domain": "googleapis.com"})
    if retry_delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    body = {"error": {"code": code, "message": message, "status": status, "details": details}}
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, body, httpx.Response(code, headers=headers))


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Record every sleep instead of waiting; jitter defaults to 0.5 (tests override it)."""
    recorded = []
    monkeypatch.setattr(llm_module.time, "sleep", recorded.append)
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.5)
    return recorded


def make(sdk, **kw):
    kw.setdefault("max_retries", 3)
    kw.setdefault("retry_base_delay", 1.0)
    kw.setdefault("retry_max_delay", 30.0)
    return GeminiClient(api_key=KEY, model="test-model", client=sdk, **kw)


def run(sdk, **kw):
    return make(sdk, **kw).generate_structured("s", "p", Out)


# ------------------------------------------------------------------ 1-4: retryable failures
def test_successful_first_request_is_not_retried(sleeps):
    sdk = FakeSDK(ok("fine"))
    assert run(sdk).answer == "fine"
    assert len(sdk.calls) == 1 and sleeps == []


@pytest.mark.parametrize("code", [503, 504])
def test_transient_server_error_is_retried_then_succeeds(code, sleeps):
    sdk = FakeSDK(rich_error(code), ok("recovered"))
    assert run(sdk).answer == "recovered"
    assert len(sdk.calls) == 2 and len(sleeps) == 1


def test_timeout_is_retried_then_succeeds(sleeps):
    sdk = FakeSDK(httpx.ReadTimeout("slow"), ok("recovered"))
    assert run(sdk).answer == "recovered" and len(sleeps) == 1


def test_repeated_transient_failures_stop_at_the_maximum_and_report_the_last_error(sleeps):
    sdk = FakeSDK(rich_error(503, "overloaded"))
    with pytest.raises(LLMProviderError) as info:
        run(sdk, max_retries=3)
    assert len(sdk.calls) == 4 and len(sleeps) == 3  # 1 attempt + 3 retries, never more
    e = info.value
    assert "overloaded" in str(e) and "Gave up after 4 attempts" in str(e)
    assert (e.status_code, e.attempts, e.classification) == (503, 4, "transient_503")


def test_a_failure_that_recovers_late_still_succeeds_within_the_bound(sleeps):
    sdk = FakeSDK(rich_error(503), rich_error(503), rich_error(504), ok("finally"))
    assert run(sdk, max_retries=3).answer == "finally" and len(sdk.calls) == 4


def test_retries_are_bounded_even_with_a_huge_setting(sleeps):
    sdk = FakeSDK(rich_error(503))
    with pytest.raises(LLMProviderError):
        run(sdk, max_retries=7)
    assert len(sdk.calls) == 8
    sdk2 = FakeSDK(rich_error(503), ok())
    with pytest.raises(LLMProviderError):
        run(sdk2, max_retries=-5)  # negative clamps to zero retries
    assert len(sdk2.calls) == 1


def test_exhausted_timeouts_propagate_as_a_timeout_error(sleeps):
    with pytest.raises(LLMTimeoutError) as info:
        run(FakeSDK(rich_error(504, "deadline")), max_retries=2)
    assert info.value.attempts == 3 and "Gave up after 3 attempts" in str(info.value)


# ------------------------------------------------------------------ 5: temporary 429
def test_429_identified_as_per_minute_limit_is_retried(sleeps):
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, "RESOURCE_EXHAUSTED", quota_ids=[PER_MINUTE]), ok("ok"))
    assert run(sdk).answer == "ok" and len(sdk.calls) == 2 and len(sleeps) == 1


def test_429_with_a_short_retry_delay_hint_is_retried_and_the_hint_is_respected(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.0)
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, "RESOURCE_EXHAUSTED", retry_delay="12s"), ok("ok"))
    assert run(sdk).answer == "ok"
    assert sleeps == [12.0]


def test_429_without_any_details_cannot_be_classified_and_is_not_retried(sleeps):
    sdk = FakeSDK(api_error(429, "quota exceeded", "RESOURCE_EXHAUSTED"), ok())
    with pytest.raises(LLMRateLimitError) as info:
        run(sdk)
    assert len(sdk.calls) == 1 and sleeps == [] and info.value.classification == "quota_unclassified"


def test_temporary_429_is_still_bounded(sleeps):
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, "RESOURCE_EXHAUSTED", quota_ids=[PER_MINUTE]))
    with pytest.raises(LLMRateLimitError) as info:
        run(sdk, max_retries=2)
    assert len(sdk.calls) == 3 and info.value.classification == "temporary_rate_limit"
    assert "temporary rate limit" in str(info.value) and "Gave up after 3 attempts" in str(info.value)


def test_429_with_max_retries_zero_is_not_retried(sleeps):
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, quota_ids=[PER_MINUTE]), ok())
    with pytest.raises(LLMRateLimitError):
        run(sdk, max_retries=0)
    assert len(sdk.calls) == 1


# ------------------------------------------------------------------ 6-7: exhausted quotas are never retried
def test_daily_quota_exhaustion_is_never_retried(sleeps):
    """Shape captured from a real free-tier 429: QuotaFailure ...PerDay... plus RetryInfo of ~9 hours."""
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, "RESOURCE_EXHAUSTED", quota_ids=[DAILY], retry_delay="33563s"), ok())
    with pytest.raises(LLMRateLimitError) as info:
        run(sdk, max_retries=5)
    e = info.value
    assert len(sdk.calls) == 1 and sleeps == []
    assert e.classification == "daily_quota_exhausted" and e.retry_after_seconds == 33563.0
    assert "daily quota exhausted" in str(e) and "about 9 h" in str(e)


def test_daily_quota_is_not_retried_even_when_the_hint_looks_short(sleeps):
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, quota_ids=[DAILY], retry_delay="2s"), ok())
    with pytest.raises(LLMRateLimitError):
        run(sdk)
    assert len(sdk.calls) == 1


def test_daily_wording_in_the_message_alone_is_enough_to_stop_retrying(sleeps):
    with pytest.raises(LLMRateLimitError):
        run(FakeSDK(rich_error(429, "Quota exceeded: requests per day limit", retry_delay="3s"), ok()))


@pytest.mark.parametrize("kwargs", [
    {"reason": "BILLING_DISABLED"},
    {"message": "Billing is not enabled for this project."},
    {"message": "Your prepayment credits are depleted."},
])
def test_billing_quota_exhaustion_is_never_retried(kwargs, sleeps):
    message = kwargs.pop("message", "denied")
    sdk = FakeSDK(rich_error(429, message, "RESOURCE_EXHAUSTED", retry_delay="2s", **kwargs), ok())
    with pytest.raises(LLMRateLimitError) as info:
        run(sdk)
    assert len(sdk.calls) == 1 and info.value.classification == "billing_quota_exhausted"
    assert "billing" in str(info.value)


def test_the_generic_billing_details_sentence_does_not_mean_billing_exhaustion():
    decision = classify_failure(rich_error(429, REAL_429_TEXT, quota_ids=[PER_MINUTE]), 30.0)
    assert decision.retry and decision.reason == "temporary_rate_limit"


def test_a_rate_limit_wait_longer_than_the_maximum_delay_fails_fast(sleeps):
    sdk = FakeSDK(rich_error(429, REAL_429_TEXT, quota_ids=[PER_MINUTE], retry_delay="600s"), ok())
    with pytest.raises(LLMRateLimitError) as info:
        run(sdk, retry_max_delay=30)
    assert len(sdk.calls) == 1 and info.value.classification == "rate_limit_wait_exceeds_max_delay"


# ------------------------------------------------------------------ 8-9: permanent errors
@pytest.mark.parametrize("exc", [
    rich_error(401, "unauthorized", "UNAUTHENTICATED"),
    rich_error(403, "permission denied", "PERMISSION_DENIED"),
    rich_error(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT", reason="API_KEY_INVALID"),
])
def test_authentication_failures_are_never_retried(exc, sleeps):
    sdk = FakeSDK(exc, ok())
    with pytest.raises(LLMConfigurationError):
        run(sdk)
    assert len(sdk.calls) == 1 and sleeps == []


@pytest.mark.parametrize("code, error_cls", [(400, LLMProviderError), (404, LLMConfigurationError), (422, LLMProviderError), (500, LLMProviderError)])
def test_invalid_requests_and_other_permanent_errors_are_never_retried(code, error_cls, sleeps):
    sdk = FakeSDK(rich_error(code, "bad request body", "INVALID_ARGUMENT"), ok())
    with pytest.raises(error_cls):
        run(sdk)
    assert len(sdk.calls) == 1 and sleeps == []


def test_unexpected_exceptions_and_unparsable_output_are_never_retried(sleeps):
    for failure in (RuntimeError("weird"), ValueError("x")):
        sdk = FakeSDK(failure, ok())
        with pytest.raises(LLMProviderError):
            run(sdk)
        assert len(sdk.calls) == 1
    assert sleeps == []


# ------------------------------------------------------------------ 10-12: Retry-After
def test_parse_retry_after_numeric_seconds():
    assert parse_retry_after("7") == 7.0 and parse_retry_after(" 2.5 ") == 2.5 and parse_retry_after(0) == 0.0


def test_parse_retry_after_http_date():
    now = 1_700_000_000.0
    assert parse_retry_after(email.utils.formatdate(now + 90, usegmt=True), now=now) == pytest.approx(90, abs=1)
    assert parse_retry_after(email.utils.formatdate(now - 90, usegmt=True), now=now) == 0.0  # past date: no wait
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412420.0) == 60.0  # RFC 9110 example


@pytest.mark.parametrize("bad", [None, "", "   ", "soon", "-5", "nan", "inf", "-inf", "12 seconds", "Wed, 99 Foo 2015 99:99:99 GMT"])
def test_parse_retry_after_rejects_missing_or_invalid_values(bad):
    assert parse_retry_after(bad) is None


def test_numeric_retry_after_header_sets_the_wait(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.0)
    assert run(FakeSDK(rich_error(503, retry_after="7"), ok())).answer == "fine"
    assert sleeps == [7.0]


def test_http_date_retry_after_header_sets_the_wait(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.0)
    header = email.utils.formatdate(time.time() + 20, usegmt=True)
    assert run(FakeSDK(rich_error(503, retry_after=header), ok())).answer == "fine"
    assert 18 <= sleeps[0] <= 21  # whole-second resolution of HTTP dates


def test_retry_after_is_a_minimum_so_a_longer_backoff_still_applies(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    run(FakeSDK(rich_error(503, retry_after="0"), ok()), retry_base_delay=4.0)
    assert sleeps == [4.0]  # hint 0 -> normal backoff


@pytest.mark.parametrize("bad", ["garbage", "", "-3", "nan", "Wed, 99 Foo 2015 99:99:99 GMT"])
def test_missing_or_invalid_header_falls_back_to_exponential_backoff(bad, sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.0)
    sdk = FakeSDK(rich_error(503, retry_after=bad), rich_error(503, retry_after=bad), ok())
    run(sdk, retry_base_delay=2.0)
    assert sleeps == [1.0, 2.0]  # equal jitter with zero randomness: half of 2s, half of 4s


def test_header_takes_precedence_but_retry_info_is_used_when_the_header_is_unusable(monkeypatch):
    assert provider_wait_hint(rich_error(503, retry_after="9", retry_delay="40s")) == 9.0
    assert provider_wait_hint(rich_error(503, retry_after="junk", retry_delay="40s")) == 40.0
    assert provider_wait_hint(rich_error(503)) is None
    assert provider_wait_hint(api_error(503)) is None  # no response object at all
    assert provider_wait_hint(rich_error(503, retry_delay="soon")) is None


# ------------------------------------------------------------------ 13: maximum delay
def test_backoff_never_exceeds_the_configured_maximum(monkeypatch):
    c = make(FakeSDK(ok()), retry_base_delay=10.0, retry_max_delay=25.0)
    for jitter in (0.0, 0.5, 1.0):
        monkeypatch.setattr(llm_module, "_jitter", lambda j=jitter: j)
        assert all(c.retry_delay(n) <= 25.0 for n in range(0, 40))
        assert c.retry_delay(60) <= 25.0  # huge exponent: no overflow, still capped


def test_exponential_growth_up_to_the_cap(monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)  # top of the jitter range
    c = make(FakeSDK(ok()), retry_base_delay=10.0, retry_max_delay=25.0)
    assert [c.retry_delay(n) for n in range(4)] == [10.0, 20.0, 25.0, 25.0]


def test_a_hint_plus_jitter_is_still_capped_at_the_maximum(monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    c = make(FakeSDK(ok()), retry_base_delay=8.0, retry_max_delay=30.0)
    assert c.retry_delay(0, hint=29.5) == 30.0


@pytest.mark.parametrize("code, kw", [(503, {}), (504, {}), (429, {"quota_ids": [PER_MINUTE]})])
def test_a_provider_wait_beyond_the_maximum_fails_fast_instead_of_retrying_early(code, kw, sleeps):
    sdk = FakeSDK(rich_error(code, REAL_429_TEXT, retry_after="500", **kw), ok())
    with pytest.raises((LLMProviderError, LLMTimeoutError, LLMRateLimitError)) as info:
        run(sdk, retry_max_delay=30)
    assert len(sdk.calls) == 1 and sleeps == [] and info.value.retry_after_seconds == 500.0


def test_configured_base_delay_cannot_exceed_the_maximum():
    c = make(FakeSDK(ok()), retry_base_delay=100.0, retry_max_delay=5.0)
    assert c.retry_base_delay == 5.0 and c.retry_delay(3) <= 5.0


# ------------------------------------------------------------------ 14: jitter
def test_jitter_spreads_delays_between_half_and_full_backoff(monkeypatch):
    c = make(FakeSDK(ok()), retry_base_delay=4.0, retry_max_delay=60.0)
    monkeypatch.setattr(llm_module, "_jitter", lambda: 0.0)
    low = c.retry_delay(1)
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    high = c.retry_delay(1)
    assert (low, high) == (4.0, 8.0)  # backoff 8s: half fixed, half random


def test_real_randomness_produces_varied_delays_within_bounds(monkeypatch):
    monkeypatch.undo()  # use the real random.random for this test only
    c = make(FakeSDK(ok()), retry_base_delay=4.0, retry_max_delay=60.0)
    samples = {c.retry_delay(2) for _ in range(200)}
    assert len(samples) > 50 and all(8.0 <= d <= 16.0 for d in samples)


# ------------------------------------------------------------------ 15: final failure, logging, API
def test_final_failure_keeps_useful_diagnostics_and_hides_sdk_details(sleeps):
    leaky = rich_error(503, f"high demand; key {KEY}")
    with pytest.raises(LLMProviderError) as info:
        run(FakeSDK(leaky), max_retries=1)
    e = info.value
    assert KEY not in str(e) and e.__cause__ is None and e.__suppress_context__
    assert e.status_code == 503 and e.attempts == 2 and e.classification == "transient_503"


def test_retries_are_logged_with_attempt_and_delay_but_never_the_key_or_the_prompt(caplog, sleeps):
    sdk = FakeSDK(rich_error(503, f"overloaded {KEY}"), rich_error(429, REAL_429_TEXT, quota_ids=[PER_MINUTE]), ok())
    with caplog.at_level(logging.DEBUG):
        make(sdk).generate_structured("SYSTEM SECRET INSTRUCTIONS", "CONFIDENTIAL PROMPT TEXT", Out)
    log = caplog.text
    assert "retrying" in log and "attempt 1 of 4, waiting" in log and "attempt 2 of 4, waiting" in log
    assert "transient_503" in log and "temporary_rate_limit" in log
    assert KEY not in log and "CONFIDENTIAL PROMPT TEXT" not in log and "SYSTEM SECRET" not in log and REAL_429_TEXT not in log


def test_non_retried_failures_log_the_classification(caplog):
    with caplog.at_level(logging.WARNING):
        with pytest.raises(LLMRateLimitError):
            run(FakeSDK(rich_error(429, REAL_429_TEXT, quota_ids=[DAILY], retry_delay="100s")))
    assert "not retrying" in caplog.text and "daily_quota_exhausted" in caplog.text


def test_api_returns_a_clean_error_with_retry_after_for_a_daily_quota_failure():
    with pytest.raises(LLMRateLimitError) as info:
        run(FakeSDK(rich_error(429, REAL_429_TEXT, quota_ids=[DAILY], retry_delay="33563s")))
    http = _llm_http_error(info.value)
    assert http.status_code == 429 and http.headers == {"Retry-After": "33563"}
    assert "daily quota exhausted" in http.detail and "Traceback" not in http.detail and KEY not in http.detail


def test_api_error_for_exhausted_transient_failures_has_no_retry_after_unless_the_provider_gave_one():
    with pytest.raises(LLMProviderError) as info:
        run(FakeSDK(rich_error(503, "overloaded")), max_retries=1)
    http = _llm_http_error(info.value)
    assert http.status_code == 502 and http.headers is None and "Gave up after 2 attempts" in http.detail


def test_classify_failure_table():
    cases = [
        (rich_error(503), True), (rich_error(504), True), (httpx.ConnectTimeout("t"), True),
        (rich_error(429, quota_ids=[PER_MINUTE]), True), (rich_error(429, quota_ids=[DAILY]), False),
        (rich_error(429), False), (rich_error(401), False), (rich_error(400), False), (rich_error(404), False),
        (rich_error(500), False), (RuntimeError("x"), False),
    ]
    assert [classify_failure(exc, 30.0).retry for exc, _ in cases] == [expected for _, expected in cases]


def test_defaults_and_settings_wiring():
    d = Settings.model_fields
    assert d["llm_max_retries"].default == 3
    assert d["llm_retry_base_delay_seconds"].default == 1.0 and d["llm_retry_max_delay_seconds"].default == 30.0
    c = GeminiClient(api_key=KEY, client=FakeSDK(ok()))
    assert c.retry_base_delay <= c.retry_max_delay


# ------------------------------------------------------------------ hardening: exponent overflow
@pytest.mark.parametrize("n", [1023, 1024, 1025, 5000, 10**6])
def test_huge_retry_numbers_cannot_overflow_the_backoff(n, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    c = make(FakeSDK(ok()), retry_base_delay=1.0, retry_max_delay=30.0)
    assert c.retry_delay(n) == 30.0 and c.retry_delay(n, hint=30.0) == 30.0


def test_zero_base_delay_stays_zero_for_any_retry_number():
    c = make(FakeSDK(ok()), retry_base_delay=0.0, retry_max_delay=30.0)
    assert c.retry_delay(0) == 0.0 and c.retry_delay(5000) == 0.0


def test_capping_the_exponent_does_not_change_realistic_delays(monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    c = make(FakeSDK(ok()), retry_base_delay=1.0, retry_max_delay=30.0)
    assert [c.retry_delay(n) for n in range(7)] == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_an_absurd_retry_setting_runs_to_completion_through_the_real_loop(sleeps):
    """Past retry 1023 the old code raised OverflowError (a non-LLMError) from inside the except block."""
    sdk = FakeSDK(rich_error(503, "overloaded"))
    with pytest.raises(LLMProviderError) as info:
        run(sdk, max_retries=1030)
    assert len(sdk.calls) == 1031 and len(sleeps) == 1030 and info.value.attempts == 1031
    assert max(sleeps) <= 30.0


# ------------------------------------------------------------------ hardening: maximum delay end to end
MAX = 30.0


def hint_at_max(kind):
    """A provider wait of exactly the configured maximum, delivered in each supported way."""
    if kind == "header_seconds":
        return {"retry_after": "30"}
    if kind == "retry_info":
        return {"retry_delay": "30s"}
    return {"retry_after": email.utils.formatdate(time.time() + MAX, usegmt=True)}  # HTTP-date, 1 s resolution


@pytest.mark.parametrize("kind", ["header_seconds", "retry_info", "header_http_date"])
@pytest.mark.parametrize("code, extra", [(503, {}), (504, {}), (429, {"quota_ids": [PER_MINUTE]})])
def test_sleep_never_exceeds_the_maximum_when_the_hint_equals_it_and_jitter_is_maximal(kind, code, extra, sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)  # worst case: hint + 1.0 * base * 0.25 would be 32 s
    base = 8.0
    assert MAX + 1.0 * base * 0.25 > MAX  # the scenario really would overshoot without the clamp
    failure = lambda: rich_error(code, REAL_429_TEXT, **extra, **hint_at_max(kind))  # noqa: E731
    sdk = FakeSDK(failure(), failure(), failure(), ok("recovered"))
    out = make(sdk, retry_base_delay=base, retry_max_delay=MAX).generate_structured("s", "p", Out)
    assert out.answer == "recovered" and len(sleeps) == 3
    assert all(0 < s <= MAX for s in sleeps), sleeps
    if kind != "header_http_date":  # exact hint: the clamp lands precisely on the maximum
        assert sleeps == [MAX, MAX, MAX]


def test_the_clamp_holds_on_the_final_failure_path_too(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    sdk = FakeSDK(rich_error(503, retry_after="30"))
    with pytest.raises(LLMProviderError) as info:
        make(sdk, max_retries=4, retry_base_delay=8.0, retry_max_delay=MAX).generate_structured("s", "p", Out)
    assert len(sdk.calls) == 5 and sleeps == [MAX] * 4 and info.value.retry_after_seconds == 30.0


def test_a_hint_just_over_the_maximum_still_fails_fast_not_clamped(sleeps, monkeypatch):
    monkeypatch.setattr(llm_module, "_jitter", lambda: 1.0)
    sdk = FakeSDK(rich_error(503, retry_after="30.5"), ok())
    with pytest.raises(LLMProviderError):
        make(sdk, retry_base_delay=8.0, retry_max_delay=MAX).generate_structured("s", "p", Out)
    assert len(sdk.calls) == 1 and sleeps == []  # never retried early, never slept
