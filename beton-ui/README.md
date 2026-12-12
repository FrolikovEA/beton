# Beton UI

Own interface to the Strata engine: start and unload the model, system monitoring, log and chat.

## Launch

Double-click `start-ui.bat` — http://127.0.0.1:8770/ will open.

- **Start model** — starts `strata/terminal/serve/server.py` with the selected profile (`strata*.json`).
- **Unload** — unloads the engine and stops the server; VRAM and RAM are freed.
  If the server was started elsewhere (for example `run-iq2_xs.bat`), only the model is unloaded:
  the server itself keeps running and will load it again on the next request.
- Closing the console window stops the model started from the interface.

## Monitoring

The "System" panel above the chat: generation speed and request queue, GPU load, temperature and power,
VRAM, CPU, RAM (including how much the model itself takes) and disk.
The charts show the last two minutes; hover to see values from the past. Works even without
a running model. A collapsed panel measures nothing.

## Settings

| Variable | Meaning |
|---|---|
| `STRATA_DIR` | `terminal` folder of the Strata project (default `../terminal` or `../strata/terminal`) |
| `STRATA_UI_MOCK=1` | adds a profile with a test engine without GPU |

The interface port is changed with the `--port` option.

## Structure

- `beton_ui.py` — local server on the standard library: profiles, model process, chat proxy.
- `sysmon.py` — system readings (GPU sensors are taken from Strata's `serve/telemetry.py`).
- `static/` — a page without a build step and without dependencies.

Strata code is not changed, so updating Strata does not overwrite the interface.
