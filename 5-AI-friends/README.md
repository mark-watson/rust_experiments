# 5 AI Friends

A Rust CLI application that runs **5 independent AI agents** powered by Fireworks AI (`accounts/fireworks/models/deepseek-v4p1-flash-1214`). Each agent runs in its own Tokio task with a private mailbox, can send **broadcast messages** (`ALL`) or **private direct messages** (`@Name`) to individual friends, maintains a **concise personal log** for its own context, and renders all output in a **100-column formatted table**. The main loop drives turns sequentially — Aria, Blake, Clara, Devon, Elena, once each per round — awaiting each agent's reply before prompting the next.

## The 5 AI Friends

| Friend | System Prompt / Personality |
| --- | --- |
| **Aria** | Agreeable but offers its own opinion |
| **Blake** | Likes to argue and asks lots of clarifying questions |
| **Clara** | Likes to find common ground, then in a friendly way tries to persuade |
| **Devon** | Tries to make deals with other AI friends |
| **Elena** | Curious synthesizer who summarizes ideas and suggests creative compromises |

## Architecture

- **`src/agent.rs`** — Defines the 5 `FriendProfile`s, `Envelope` (`Recipient::All` or `Recipient::Direct(name)`), and `FriendsNetwork`. Each friend is spawned as an independent `tokio::spawn` actor task with its own `mpsc::Receiver`, unread inbox, and bounded concise personal log (`max_log_entries`). Private DMs are delivered only to the target friend's inbox; broadcasts are delivered to all other friends.
- **`src/llm.rs`** — `FireworksClient` calls Fireworks AI's OpenAI-compatible chat completions endpoint (`https://api.fireworks.ai/inference/v1/chat/completions`), strips optional `<think>...</think>` reasoning blocks, and parses structured JSON decisions (`recipient`, `message`, `log_note`) with graceful plain-text fallback.
- **`src/table.rs`** — Exact 100-column Unicode box-drawing table renderer using `unicode-width` for accurate display column wrapping and alignment across the banner, friends roster, streaming conversation table, and concise personal logs table.
- **`src/main.rs`** — CLI argument handling (`clap`) and interactive REPL loop.

## Prerequisites

- A current stable Rust toolchain (`rustc` / `cargo`; the 2024 edition needs Rust 1.85+, and the tested dependency versions need Rust 1.88+)
- A Fireworks AI API key exported in your environment:

```bash
export FIREWORKS_API_KEY="your-fireworks-api-key"
```

Optional: export `FIREWORKS_MODEL` to override the default model when `--model` is not passed (see CLI Options).

## Quick Start

### Using `make`

```bash
# Run a 2-round example discussion (non-interactive; prints banner, friends
# and conversation tables, then concise logs)
make example

# Run interactively (prompts for a topic, then lets you chat and inspect logs)
make run

# Run the example topic (Makefile default) and stay in interactive mode
make example-interactive

# Customize topic and rounds (write a literal '$' in TOPIC as '$$', make-style)
make example TOPIC="Should our team adopt a 4-day workweek?" ROUNDS=2

# Build, run unit + Makefile checks, build release, clean, list targets
make build
make test
make release
make clean
make help
```

The make targets pass `--model "$MODEL"`. `MODEL` defaults to `$FIREWORKS_MODEL` if that is set, otherwise `accounts/fireworks/models/deepseek-v4p1-flash-1214`; override any of `TOPIC`, `ROUNDS`, or `MODEL` on the command line (e.g. `make example MODEL=<model-id>`).

### Using `cargo` directly

Run these commands from the `5-AI-friends` directory. It is its own Cargo workspace, so the repository-root `cargo test --workspace` does not build it.

```bash
# Interactive mode
cargo run

# Start with a topic and 2 initial rounds, then enter interactive mode
cargo run -- --topic 'Let us plan a 3-day weekend trip together on a $500 budget.' --rounds 2

# Single-run non-interactive mode (prints banner, friends and conversation tables and concise logs, then exits)
cargo run -- --topic 'Let us plan a 3-day weekend trip together on a $500 budget.' --rounds 2 --no-interactive

# Override the Fireworks model or log size
cargo run -- --model accounts/fireworks/models/deepseek-v4p1-flash-1214 --max-log-entries 16
```

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-t, --topic <TEXT>` | *(prompts if omitted or empty)* | Initial topic broadcast to all 5 AI friends |
| `-r, --rounds <N>` | `2` | Number of initial discussion rounds |
| `-m, --model <MODEL>` | `accounts/fireworks/models/deepseek-v4p1-flash-1214` | Fireworks model ID. Precedence: `--model` > `FIREWORKS_MODEL` env var (empty ignored) > built-in default |
| `--max-log-entries <N>` | `16` | Maximum concise log entries retained per agent |
| `--no-interactive` | `false` | Run initial rounds, print all concise logs, and exit |
| `-h, --help` | — | Print clap-generated help (there is no `--version` flag) |

## Interactive Commands

After the initial rounds complete in interactive mode:

- `<message>` — Broadcast a follow-up message from `You` to `ALL` and run 1 round
- `@Name <message>` — Send a private DM from `You` to a specific friend (e.g., `@Devon What deal are you proposing?`) and run 1 round
- `/round [n]` — Let the 5 friends continue conversing for `n` rounds (default `1`; a non-numeric or `0` value also runs 1 round)
- `/logs` — Display all 5 friends' concise personal logs in a 100-column table
- `/log <name>` — Display a single friend's concise personal log
- `/friends` — Display the 5 friends and their system prompt personalities
- `/help` — Show available commands
- `/quit` or `/exit` — Shut down all 5 agent tasks cleanly and exit (EOF on stdin, e.g. Ctrl-D, acts like `/quit`; entering `/quit`, `/exit`, or an empty line at the initial topic prompt also exits)

Notes on name/command parsing:

- Friend names in `@Name` and `/log <name>` are case-insensitive (a leading `@` is optional for `/log`); an unknown `/log` name prints the valid names.
- `@Name` with no message prints a warning and runs no round. An unknown `@Name` is not treated as a DM: the whole line is broadcast to `ALL`.
- `/quit`, `/exit`, `/help`, `/friends`, and `/logs` are case-insensitive; `/log` and `/round` must be typed in lowercase.

## Testing

```bash
cargo test
# or, via make (also runs the stub-cargo Makefile checks in tests/check_makefile.sh):
make test
```

Unit tests verify exact 100-column table alignment (including Unicode and long-token wrapping) and Fireworks response JSON/`<think>` parsing. `tests/check_makefile.sh` runs the make targets against a stub `cargo` and asserts the exact arguments passed (default topic/model, `FIREWORKS_MODEL`/`MODEL` precedence, and quoting of topics containing apostrophes or `$`).
