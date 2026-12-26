# Courier service, API v2

`POST /v2/deliveries`, with a JSON body: `{"order_id": "...", "address": "..."}`.
The answer is `{"delivery": {"id": "...", "state": "accepted"}}`.

## Headers

- `X-Signature: t=<timestamp>,v2=<signature>`. The timestamp is in whole seconds.
  The signature is the hexadecimal HMAC-SHA256, keyed with the account's secret,
  of the timestamp, a dot, and the exact bytes of the body. It replaces `X-Token`.
- `Idempotency-Key`: any unique text. Two requests with the same key create one
  delivery, so a request sent again must keep its key.

## Errors

- `503`: the service is busy. Wait for the number of seconds in `Retry-After`,
  then send the request again. Give up after three attempts in all.
- Any other error is final. Its body is `{"code": "..."}`; do not send the
  request again.
