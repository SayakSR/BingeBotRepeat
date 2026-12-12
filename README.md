# Binge, Bot, Repeat: Unpacking the Ecosystem of Video Piracy on Telegram

v2

This repository accompanies the paper **Binge, Bot, Repeat: Unpacking the Ecosystem of Video Piracy on Telegram** and provides the implementation of **Anti-RIP**, along with analysis scripts and model artifacts for reproducibility.

This copy is prepared for anonymous peer review. See
[ANONYMIZATION_NOTES.md](ANONYMIZATION_NOTES.md) for the scope of the release
and the handling of network identifiers.

## Repository structure

| Directory | Contents |
| --- | --- |
| `Anti_RIP/` | Anti-RIP implementation and configuration |
| `analysis/` | Measurement and analysis artifacts |
| `models/` | Model artifacts |

## Anti-RIP

Anti-RIP discovers public Telegram channels, identifies video piracy, assigns taxonomy labels describing operational behaviors, and links posts to movie and television metadata. It generates evidence reports for review and optional submission to relevant stakeholders.

## Installation

From the root of the provided repository:

```bash
cd Anti_RIP
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The prediction stage uses PyTorch, Unsloth, Transformers, PEFT, and bitsandbytes. Use versions compatible with your GPU and CUDA environment.

### Ollama

Install Ollama from <https://ollama.com/>. Start its service and download the required models:

```bash
ollama serve
```

In a separate terminal:

```bash
ollama pull translategemma:12b
ollama pull gemma3:1b
```

### Classification model

- Base model: `unsloth/Llama-3.2-1B-Instruct`
- Adapter: `model/unsloth_telegram_labels/`
- Compilation cache: `model/unsloth_compiled_cache/`

For an adapter stored elsewhere:

```bash
python3 drivers/predict.py --adapter /path/to/adapter
```

The prediction driver configures `UNSLOTH_COMPILE_LOCATION` for the included compilation cache. Observe the applicable model licenses.

## Configuration

All paths below are relative to `Anti_RIP/`.

### TMDB reference database

Build the local movie and television reference database using your own TMDB API key:

```bash
export TMDB_API_KEY="YOUR_TMDB_API_KEY"
python3 common/content_reference_list/build_tmdb_from_api.py
```

Expected output: `common/content_reference_list/tmdb.sqlite`.

The TMDB catalogue is not distributed with the framework. An offline alternative is `common/content_reference_list/build_tmdb.py`, which merges locally supplied `movies.db` and `tv_shows.db`. See `common/content_reference_list/README.md` for further options, including `--max-movie-pages`, `--max-tv-pages`, and `--sleep`.

This product uses the TMDB API but is not endorsed or certified by TMDB.

### Telegram API

```bash
cp drivers/config.example.json drivers/config.json
```

Populate `drivers/config.json` with your own API credentials obtained through <https://my.telegram.org/>. Example configuration (placeholder values only):

```json
{
  "api_id": 0,
  "api_hash": "YOUR_API_HASH",
  "phone": "YOUR_PHONE_NUMBER",
  "session_name": "antirip",
  "password": null
}
```

Replace `0` with your numeric API ID. If two-factor authentication is enabled, configure the password locally. Telethon may request a login code during the initial hydration run. Do not distribute credentials or the resulting `.session` file.

### Optional email reporting

Email delivery is disabled unless explicitly requested. To configure Mailgun, copy the example configuration:

```bash
cp common/mail_config.example.json common/mail_config.json
```

Set the Mailgun domain, API key, and sender address locally. Report destinations are configured through `common/report_contacts.json`. Review evidence and recipients before enabling transmission.

## Running Anti-RIP

To execute a single cycle without sending email:

```bash
python3 pipeline_driver.py --max-cycles 1
```

Continuous execution:

```bash
python3 pipeline_driver.py
```

Adjust the discovery budget and delay between cycles:

```bash
python3 pipeline_driver.py --max-probes 200 --sleep 60
```

For authorized reporting, after verifying the configuration and evidence:

```bash
python3 pipeline_driver.py --max-cycles 1 --send-report
```

## Pipeline stages

| Driver | Function or output |
| --- | --- |
| `pipeline_driver.py` | Pipeline orchestration |
| `drivers/discover_channels.py` | `common/discovered_channels.sqlite` |
| `drivers/hydrate_channels.py` | `common/hydrated_channels.sqlite` and `common/channel_jsons/` |
| `drivers/translation_layer.py` | `translated_en` |
| `drivers/predict.py` | `predicted_json` |
| `drivers/extraction.py` | `tmdb_extractions_json` |
| `drivers/create_report.py` | Company-grouped databases in `common/reports/` |
| `drivers/send_reports.py` | Optional email delivery |

Pipeline logs are stored in `common/logs/pipeline_<timestamp>.log`.

### Executing individual stages

```bash
python3 drivers/discover_channels.py --max-probes 500 --threads 4
python3 drivers/hydrate_channels.py --limit 20 --max-depth 2
python3 drivers/translation_layer.py
python3 drivers/predict.py --resume
python3 drivers/extraction.py --resume
python3 drivers/create_report.py
python3 drivers/send_reports.py --dry-run
```

Use `--help` with each driver to inspect its configuration options. The optional migration utility `drivers/migrate_drop_screenshot_path.py` supports older database schemas.
