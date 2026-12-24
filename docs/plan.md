# ASRuf telecom demo

Develop on Windows. Build the static Next.js site with Bun for Cloudflare Pages. Run FastAPI, PostgreSQL, MinIO and one GPU worker on Spark with Compose. Keep the existing Gemma 4 server separate.

## Milestones

1. Validate uploads, the PostgreSQL queue, MinIO drafts and version conflicts locally.
2. Check each model on Spark with an approved recording. Measure processing time and review speaker changes, names, digits and code switching with a native speaker.
3. Test playback, timestamp navigation, editing, reloading and Word export for every language, including Arabic direction.
4. Release through the demo workflow after checking access controls, secrets and storage persistence.

## Run locally

Copy .env.example to .env and set unique database and MinIO passwords. Run `docker compose up -d --build api` for the storage and API stack. From frontend run `bun install --frozen-lockfile` and `bun run dev`. Open http://localhost:3000. The API listens on 127.0.0.1:8108. Without the worker, uploads stay queued.

Run `uv run --frozen pytest` from backend. For the integration test use a disposable Compose project without a worker. Copy test_app.py and worker.py into /app in its API container, then run `docker compose exec -e ASRUF_INTEGRATION=1 api uv run --frozen pytest`.

## Spark

Prepare ~/asruf/.env using .env.example. Compose builds one worker image. Its model-init container fetches all five ASR checkpoints and Sortformer into the persistent models volume before the GPU worker starts. The worker reads that volume offline. No host-side model service or preinstalled weights are needed. Use [NVIDIA Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) for speaker labels. GEMMA_KEY enables proofreading through the existing /v1/chat/completions endpoint. The worker retains raw text when cleanup fails. Set MINIO_IMAGE to an available ARM64 MinIO image if the default registry tag is unavailable.

The worker currently mixes channels for diarization. Check representative stereo calls before adding direct channel routing. Use speaker numbers until a reviewer assigns identities. Long turns are split at 20 seconds and may cut words. Review against the recording.

For a GPU smoke test, mount a short synthetic mono 16 kHz WAV into the worker. Run `docker compose run --rm --no-deps -v "$PWD/sample.wav:/sample.wav:ro" worker python check_models.py /sample.wav` after model-init completes. The script prints counts only. This checks runtime compatibility. Accuracy still needs a separate review in each language.

| Language | Source | Notes |
|---|---|---|
| Amharic | [SaarAI](https://huggingface.co/SaarAI/Amharic-ASR-v3) | CC BY 4.0, bundled KenLM |
| Arabic | [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | Apache 2.0 |
| Afaan Oromo | [Addis AI](https://huggingface.co/addisai/addis-scribe-oromo-streaming) | OpenMDW 1.1, NeMo |
| Tigrinya | [Ethio-ASR](https://huggingface.co/badrex/Ethio-ASR-multilingual-600M) | CC BY 4.0 |
| Somali | [Ogaal Labs](https://huggingface.co/Ogaal-Labs/Ogaal-CTC) | Apache 2.0, baseline CTC decoding |

## Delivery

Use synthetic or authorized demo calls only. Website users share one username and password and one workspace, so each can read and edit every website call. API keys each have a separate workspace. To use the site privately, forward a local port to loopback port 8108 on Spark and open it in a browser. The gateway there serves both the site and the API.

GitHub Actions checks pushes and pull requests. Manual deployment from main uses the demo environment. Configure a repository variable NEXT_PUBLIC_API_URL (HTTPS origin without trailing slash), an existing asruf Pages project and environment secrets CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, TS_CLIENT_ID, TS_CLIENT_SECRET, SPARK_TARGET, SPARK_KEY and SPARK_KNOWN_HOSTS. Restrict the CI Tailscale identity to Spark SSH. Use a dedicated deployment key. Run the workflow manually and check the worker logs and a complete call before presenting.

## Translation demo

Use [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) only for noncommercial evaluation under CC BY-NC 4.0. Obtain appropriate rights or replace the model before commercial use. The translator shares the GPU image and persistent model cache with ASR. New transcripts automatically queue Amharic and English, excluding the original language. Opening an older transcript requests missing translations. The editor saves available translations alongside the original in the versioned MinIO draft. Changes to the original preserve existing translations for manual review. The scripted example uses a fixed Amharic translation.

For private deployment without GitHub access to the Spark network, run `./deploy-spark.ps1 -RunId <successful-main-push-id>` from the matching checkout. The script downloads the GitHub Actions spark artifact and applies it through SSH. The hosted Spark workflow requires the Tailscale and SSH secrets.

## Inference memory

ASRuf uses a database advisory lock to serialize its own heavy inference children. Below 6 GiB available host memory, pending work waits. Above 12 GiB, ASR can prefetch the cached NLLB weights into reclaimable file pages. Child exit releases model allocations before API post-editing. Shared Gemma settings belong to its operator.

[fastText language identification](https://huggingface.co/facebook/fasttext-language-identification) runs on CPU and is cached alongside NLLB. For each segment, script and classifier confidence determine the NLLB source, falling back to the upload language when ambiguous. Existing drafts remain intact.

## Protected demo hostname

The gateway serves the site from ~/asruf/web and forwards /api/jobs, /api/session and /v1 to FastAPI. The optional Compose profile `tunnel` connects a Cloudflare Tunnel to `http://gateway:8080`. The tunnel shares a Docker network only with the gateway. The app's own login and API keys protect it, so Cloudflare Access must be off for API clients to connect.

The public address is https://asr-test.pages.dev. The Pages project in `cloudflare/pages` refuses plain-HTTP API calls and passes requests to the `asruf` Worker (`cloudflare/`), which has no public address and reaches the gateway through a Workers VPC service on a dedicated tunnel. CI deploys both.

1. Set the web login before the hostname is public (see Access below).
2. Set the GitHub secrets CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (Pages: Edit, Workers Scripts: Edit, Connectivity Directory: Bind).
3. On Spark, run `~/asruf/set-tunnel-token.sh` and paste the tunnel token at the hidden prompt. Never commit the token.
4. Recreate the gateway after changing its mounted configuration.

## Access

Run these on Spark in ~/asruf. The password is typed at a hidden prompt.

```bash
docker compose exec api python access.py login USERNAME
docker compose exec api python access.py key add TESTER_NAME
docker compose exec api python access.py key list
docker compose exec api python access.py key revoke TESTER_NAME
```

Setting the login signs everyone out. Only hashes are stored, so a lost key must be replaced. Limits: 5 login attempts per minute per visitor, 5 uploads per minute per key, 5 waiting recordings and 5 GB a day per key, and 30 minutes per API recording. The website allows 50 waiting recordings, 20 GB a day and 4 hours per recording. API recordings are deleted after 24 hours. Website recordings are kept. See [api.md](api.md) for testers.
