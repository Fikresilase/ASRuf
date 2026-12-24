# ASRuf API

Draft. Written with AI assistance. Review before sharing it outside the team.

Send your key in the `X-API-Key` header. Replace `BASE` with the address you were given.
Use synthetic or approved recordings only, never real customer calls.

## 1. Send a recording

```bash
curl -X POST BASE/v1/transcriptions -H "X-API-Key: YOUR_KEY" -F "file=@call.mp3"
```

`language` is optional. Add `-F "language=am"` to set it: `am` Amharic, `ar` Arabic,
`om` Afaan Oromo, `ti` Tigrinya or `so` Somali. Without it, the language is detected.

The answer is `202` with an `id` and `"status": "Queued"`.

## 2. Get the result

Ask every few seconds until `status` is `Ready`, `Failed` or `Needs language`.

```bash
curl BASE/v1/transcriptions/ID -H "X-API-Key: YOUR_KEY"
```

A `Ready` answer contains `segments` (each with `start` in seconds, `speaker` and `text`)
and `translations`. Translations have their own `status` and can finish later.

## 3. If the status is `Needs language`

The language was not clear enough to choose. Set it and processing continues.

```bash
curl -X PUT BASE/v1/transcriptions/ID/language -H "X-API-Key: YOUR_KEY" \
  -H "Content-Type: application/json" -d '{"language": "om"}'
```

## 4. Delete a recording

```bash
curl -X DELETE BASE/v1/transcriptions/ID -H "X-API-Key: YOUR_KEY"
```

Recordings and results are also deleted automatically about 24 hours after upload.

## Limits

| Limit | Value |
|---|---|
| File size | 90 MB |
| Length | 30 minutes |
| Formats | WAV, MP3, M4A, OGG, FLAC, AAC, OPUS |
| Uploads | 5 per minute |
| Uploads at the same time | 3 |
| Recordings waiting | 5 |
| Stored per day | 5 GB |

## Errors

Errors look like `{"detail": "..."}`.

| Code | Meaning |
|---|---|
| 401 | Missing, wrong or revoked key |
| 404 | No such recording for this key |
| 413 | Empty file or larger than 90 MB |
| 415 | Unsupported format |
| 422 | Unsupported language or a missing field |
| 429 | Too many requests or recordings waiting |
| 503 | Temporarily unavailable |
