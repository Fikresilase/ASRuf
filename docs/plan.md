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

Prepare ~/asruf/.env using .env.example. Set WEB_ORIGIN to the exact Pages origin. Compose builds one worker image. Its model-init container fetches all five ASR checkpoints and Sortformer into the persistent models volume before the GPU worker starts. The worker reads that volume offline. No host-side model service or preinstalled weights are needed. Use [NVIDIA Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) for speaker labels. GEMMA_KEY enables proofreading through the existing /v1/chat/completions endpoint. The worker retains raw text when cleanup fails. Set MINIO_IMAGE to an available ARM64 MinIO image if the default registry tag is unavailable.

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

Use synthetic or authorized demo calls only. Demo login is a browser flag. Every visitor with API access can read and edit every call. Keep the service private. Protect both the Pages site and API with access controls before exposing them. Configure a private tunnel to loopback port 8108 and test browser access from the Pages origin.

GitHub Actions checks pushes and pull requests. Manual deployment from main uses the demo environment. Configure a repository variable NEXT_PUBLIC_API_URL (HTTPS origin without trailing slash), an existing asruf Pages project and environment secrets CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, TS_CLIENT_ID, TS_CLIENT_SECRET, SPARK_TARGET, SPARK_KEY and SPARK_KNOWN_HOSTS. Restrict the CI Tailscale identity to Spark SSH. Use a dedicated deployment key. Run the workflow manually and check the worker logs and a complete call before presenting.

## Translation demo

Use [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) only for noncommercial evaluation under CC BY-NC 4.0. Obtain appropriate rights or replace the model before commercial use. The translator shares the GPU image and persistent model cache with ASR. New transcripts automatically queue Amharic and English, excluding the original language. Opening an older transcript requests missing translations. The editor saves available translations alongside the original in the versioned MinIO draft. Changes to the original preserve existing translations for manual review. The scripted example uses a fixed Amharic translation.

For private deployment without GitHub access to the Spark network, run `./deploy-spark.ps1 -RunId <successful-main-push-id>` from the matching checkout. The script downloads the GitHub Actions spark artifact and applies it through SSH. The hosted Spark workflow requires the Tailscale and SSH secrets.

## Inference memory

ASRuf uses a database advisory lock to serialize its own heavy inference children. Below 6 GiB available host memory, pending work waits. Above 12 GiB, ASR can prefetch the cached NLLB weights into reclaimable file pages. Child exit releases model allocations before API post-editing. Shared Gemma settings belong to its operator.

[fastText language identification](https://huggingface.co/facebook/fasttext-language-identification) runs on CPU and is cached alongside NLLB. For each segment, script and classifier confidence determine the NLLB source, falling back to the upload language when ambiguous. Existing drafts remain intact.

## Protected demo hostname

The optional Compose profile `tunnel` connects a dedicated Cloudflare Tunnel to `http://gateway:8080`. Only the gateway joins both Docker networks. The gateway serves the Pages build from asruf.pages.dev and forwards /api/jobs requests to FastAPI. No inbound host port is added. Keep the API loopback binding for maintenance.

1. Protect the entire new hostname with a Cloudflare Access self-hosted application and an explicit email allowlist. Every approved user has access to all demo calls.
2. Configure a dedicated remotely managed tunnel. Require Access JWT verification on the tunnel route for the exact Access team and application audience before enabling it. The gateway header check alone does not verify signatures.
3. Set COMPOSE_PROFILES=tunnel and ASRUF_TUNNEL_TOKEN in Spark's private ~/asruf/.env. Never commit the token or put it in frontend variables. Deploy the matching CI release. Recreate the gateway after changing its mounted configuration.
4. Confirm anonymous requests for /api/jobs and / return an Access challenge. Then set the GitHub Actions variable NEXT_PUBLIC_APP_HOST to the hostname alone and run the Pages workflow. The Pages client redirects to the protected host, where audio and uploads use same-origin /api. Remove NEXT_PUBLIC_APP_HOST and redeploy to revert to NEXT_PUBLIC_API_URL.

