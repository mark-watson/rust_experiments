# 5 AI Friends

A Rust CLI application that runs **5 independent concurrent AI agents** powered by Fireworks AI (`accounts/fireworks/models/deepseek-v4p1-flash-1214`). Each agent runs in its own Tokio task with a private mailbox, can send **broadcast messages** (`ALL`) or **private direct messages** (`@Name`) to individual friends, maintains a **concise personal log** for its own context, and renders all output in a **100-column formatted table**.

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

- Rust toolchain (`rustc` / `cargo`)
- A Fireworks AI API key exported in your environment:

```bash
export FIREWORKS_API_KEY="your-fireworks-api-key"
```

## Quick Start

### Using `make`

```bash
# Run a 2-round example discussion (non-interactive, prints table + concise logs)
make example

# Run interactively (prompts for a topic, then lets you chat and inspect logs)
make run

# Customize topic and rounds
make example TOPIC="Should our team adopt a 4-day workweek?" ROUNDS=2

# Build and run unit tests
make build
make test
```

### Using `cargo` directly

```bash
# Interactive mode
cargo run

# Start with a topic and 2 initial rounds, then enter interactive mode
cargo run -- --topic "Let us plan a 3-day weekend trip together on a $500 budget." --rounds 2

# Single-run non-interactive mode (prints conversation table and concise logs, then exits)
cargo run -- --topic "Let us plan a 3-day weekend trip together on a $500 budget." --rounds 2 --no-interactive

# Override the Fireworks model or log size
cargo run -- --model accounts/fireworks/models/deepseek-v4p1-flash-1214 --max-log-entries 16
```

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-t, --topic <TEXT>` | *(prompts)* | Initial topic broadcast to all 5 AI friends |
| `-r, --rounds <N>` | `2` | Number of initial discussion rounds |
| `-m, --model <MODEL>` | `accounts/fireworks/models/deepseek-v4p1-flash-1214` | Fireworks model ID (also reads `FIREWORKS_MODEL`) |
| `--max-log-entries <N>` | `16` | Maximum concise log entries retained per agent |
| `--no-interactive` | `false` | Run initial rounds, print all concise logs, and exit |

## Interactive Commands

After the initial rounds complete in interactive mode:

- `<message>` — Broadcast a follow-up message from `You` to `ALL` and run 1 round
- `@Name <message>` — Send a private DM from `You` to a specific friend (e.g., `@Devon What deal are you proposing?`) and run 1 round
- `/round [n]` — Let the 5 friends continue conversing for `n` rounds (default `1`)
- `/logs` — Display all 5 friends' concise personal logs in a 100-column table
- `/log <name>` — Display a single friend's concise personal log
- `/friends` — Display the 5 friends and their system prompt personalities
- `/help` — Show available commands
- `/quit` or `/exit` — Shut down all 5 agent tasks cleanly and exit

## Testing

```bash
cargo test
```

Unit tests verify exact 100-column table alignment (including Unicode and long-token wrapping) and Fireworks response JSON/`<think>` parsing.
