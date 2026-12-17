# LLM Agents: Five AI Friends in Conversation

The earlier LLM chapters treated a model call as a single exchange. A program builds a prompt, receives a reply, and moves on. That is enough for a question-and-answer tool, but it does not give the model a persistent role, a memory of earlier turns, or a way to send a message to someone else.

This chapter adds those pieces. We build a command-line application called **5 AI Friends**. Five role-specific agents, named Aria, Blake, Clara, Devon, and Elena, hold different opinions about a shared topic. Each has a private inbox and a small personal memory. On a turn, an agent reads its unread messages and its own log notes, calls a language model, and produces a structured decision: send a broadcast, send a direct message to one named friend, and record a short note for later. The main loop prints every envelope in a table that is exactly 100 terminal columns wide.

The five characters are not five different model checkpoints. All five calls go to the same hosted model through the Fireworks AI chat-completions endpoint. Their differences live in their system prompts. That is the useful lesson for this chapter: an agent is a software construction around a model. The construction decides what the model can remember, whom it can address, how its answer is parsed, and what happens when the model returns something unexpected.

The design uses three ideas that recur in agent systems:

- **Isolated state.** Each agent task owns its inbox and its concise personal log. Other tasks communicate with it only by sending messages.
- **Explicit routing.** An `Envelope` records its sender, its recipient, its round, and its content. A broadcast goes to every other agent; a direct message goes to exactly one.
- **Structured output with a safe fallback.** The prompt asks for a JSON object, but the parser also has to survive plain prose, thinking blocks, and missing fields. A malformed response should produce a usable message, not crash the discussion.

The supporting implementation uses Tokio for asynchronous tasks and channels, `reqwest` for the HTTP request, `serde` for JSON, `clap` for command-line options, and `unicode-width` for the table layout. It is a useful example because none of those libraries is hidden behind a framework. The complete message flow is visible in about a thousand lines of Rust.


## The Five Friends and Their Conversation

The group starts with the same prompt from the user. Every agent receives that opening broadcast. The scheduler then gives each friend one turn in a fixed order:

```text
You
  │  broadcast
  ▼
Aria ─► Blake ─► Clara ─► Devon ─► Elena
  ▲        ▲         ▲        ▲       ▲
  └────────┴── outgoing messages routed by FriendsNetwork ────┘
```

The arrows in that sketch mean "can send a message to." They do not mean that all five calls happen at once. The main loop awaits Aria's reply before asking Blake, awaits Blake's reply before asking Clara, and so on. Five Tokio tasks stay alive for the life of the program, but the conversation takes turns in a predictable order. That choice makes the transcript easier to read and avoids races between five incoming messages. It also means the friends are not fully autonomous: the scheduler decides when each one may speak.

The five system-prompt personalities are listed in the source as a constant:

| Friend | Personality |
| --- | --- |
| **Aria** | Agreeable but offers its own opinion |
| **Blake** | Likes to argue and asks lots of clarifying questions |
| **Clara** | Likes to find common ground, then in a friendly way tries to persuade |
| **Devon** | Tries to make deals with other AI friends |
| **Elena** | Curious synthesizer who summarizes ideas and suggests creative compromises |

These are roles, not hard-coded decision trees. Nothing in the Rust code says "Devon should propose a trade." The model receives the personality text and chooses its own recipient and wording. The Rust code enforces the mechanics: which names exist, where a message goes, how much history is retained, and what is displayed.

The example is deliberately small enough to reason about, but its shape is common in larger systems. A research assistant, a critic, a planner, and a summarizer might each have a different prompt and a different inbox. The messages between them are the interface. Keeping those interfaces explicit is what makes an agent program testable and debuggable.


## The Message Data Model

Before looking at the actor loop, it helps to see what a decision between agents looks like. An outbound message is represented by an `Envelope`:

```text
round:   1
from:    "Clara"
to:      Direct("Devon")
content: "We agree on a cabin. If you find one under $300 for two nights, I will support your plan."
```

The recipient is not a string in the protocol. It is an enum:

```rust
pub enum Recipient {
    All,
    Direct(String),
}
```

That distinction is enforced by the type system. There is no accidental "send to Alice" path that forgets to include her name. `Recipient::display_label` turns the value back into the text shown in the table: `ALL`, or `@Devon`.

Each completed turn also creates a `LogEntry` with the round, a short display target such as `ALL` or `@Blake`, and a concise note. The note is not the full message. It is the model's own short summary of what it did; the prompt asks for at most twelve words, and the code truncates a fallback note to that limit. A separate bounded vector of these entries is the memory that survives after the inbox is cleared.

The model normally replies with a JSON object of this shape:

```text
<think>
Clara wants a practical agreement. I can offer support if she brings a cabin
under $300, and I should ask for her backing on the grocery budget.
</think>
{"recipient":"Clara","message":"Deal: I will find a cabin under $300, and you back the shared grocery budget.","log_note":"Proposed cabin and grocery deal"}
```

The `recipient` field can be `"ALL"` or one of the other four names. The `message` is what the table shows. The `log_note` is what this agent will remember on its next turn. The parser is deliberately forgiving: it removes `<think>...</think>` blocks, looks for a JSON object inside optional Markdown fences, normalizes whitespace, supplies a fallback log note if needed, and falls back to a plain broadcast if no usable JSON object is found. Unknown recipient names are resolved later to a broadcast.


## Project Layout and Cargo Configuration

The example is self-contained:

```text
5-AI-friends/
├── Cargo.toml
├── Makefile
├── README.md
├── src/
│   ├── agent.rs      actor state, mailboxes, routing
│   ├── llm.rs        Fireworks request and decision parsing
│   ├── main.rs       CLI, round scheduler, interactive loop
│   └── table.rs      100-column Unicode table renderer
└── tests/
    └── check_makefile.sh
```

The Cargo manifest begins with an empty `[workspace]` table. That is not decoration: it makes this directory its own Cargo workspace, separate from the larger workspace at the repository root. Run Cargo from inside `5-AI-friends`. If you are at the repository root, pass `--manifest-path 5-AI-friends/Cargo.toml`. The root-level `cargo test --workspace` does not build this crate.

The crate uses the 2024 edition, which requires Rust 1.85 or newer. The dependency versions tested for this chapter also require Rust 1.88, so use a current stable toolchain. The seven direct dependencies divide into five jobs: network and JSON handling (`reqwest`, `serde`, `serde_json`), asynchronous execution (`tokio`), command-line parsing (`clap`, using its derive feature), error context (`anyhow`), and terminal display-width measurement (`unicode-width`).

```toml
[workspace]

[package]
name = "five-ai-friends"
version = "0.1.0"
edition = "2024"

[dependencies]
anyhow = "1.0"
clap = { version = "4.5", features = ["derive"] }
reqwest = { version = "0.12", features = ["json"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
tokio = { version = "1.44", features = ["full"] }
unicode-width = "0.2"
```

`tokio` supplies the runtime that drives `async fn main`, the scheduler, and the agent tasks. `reqwest` is used here as an asynchronous client, unlike the blocking client in the Ollama and SPARQL chapters. `anyhow::Result` is convenient at the application boundary because the binary reports any error and exits; inside the parser and the table module, ordinary Rust types and explicit tests keep the behavior observable.


## The Agent Module: Ownership, Mailboxes, and Routing

`src/agent.rs` defines the message types and the entire actor layer. The key design choice is that no shared `Arc<Mutex<Inbox>>` exists. An `AgentState` value is moved into a Tokio task when the task is spawned. From then on, that task is the only code that reads or writes its inbox and log. Other tasks communicate by sending an `AgentCommand` through a bounded `mpsc` channel.

There are four commands. `Deliver` adds an envelope to the inbox. `TakeTurn` asks the model for a decision and carries a `oneshot::Sender` for the reply. `GetLog` returns a cloned copy of the log. `Shutdown` breaks the receive loop. The oneshot channels are how a method on `FriendsNetwork` waits for a specific reply without sharing the agent's state.

The channel has capacity 64. `send().await` applies backpressure if a mailbox fills instead of growing without limit. A `TakeTurn` command can sit behind previously routed messages in the same channel, and the task processes those deliveries before the turn. That ordering is why a sequential caller can broadcast a message and be confident that the next agent turn sees it.

Read the listing with those responsibilities in mind: types first, then the prompt-building and per-turn methods, then the `FriendsNetwork` wrapper that creates the tasks and routes outgoing envelopes.

```rust
use crate::llm::FireworksClient;
use anyhow::{Result, anyhow};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone)]
pub struct FriendProfile {
    pub name: &'static str,
    pub personality: &'static str,
}

pub const FRIEND_PROFILES: [FriendProfile; 5] = [
    FriendProfile {
        name: "Aria",
        personality: "Agreeable but offers its own opinion",
    },
    FriendProfile {
        name: "Blake",
        personality: "Likes to argue and asks lots of clarifying questions",
    },
    FriendProfile {
        name: "Clara",
        personality: "Likes to find common ground, then in a friendly way tries to persuade",
    },
    FriendProfile {
        name: "Devon",
        personality: "Tries to make deals with other AI friends",
    },
    FriendProfile {
        name: "Elena",
        personality: "Curious synthesizer who summarizes ideas and suggests creative compromises",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Recipient {
    All,
    Direct(String),
}

impl Recipient {
    pub fn display_label(&self) -> String {
        match self {
            Recipient::All => "ALL".to_string(),
            Recipient::Direct(name) => format!("@{}", name),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Envelope {
    pub round: usize,
    pub from: String,
    pub to: Recipient,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub round: usize,
    pub target: String,
    pub note: String,
}

#[derive(Debug)]
enum AgentCommand {
    Deliver(Envelope),
    TakeTurn {
        round: usize,
        reply: oneshot::Sender<Result<Envelope>>,
    },
    GetLog {
        reply: oneshot::Sender<Vec<LogEntry>>,
    },
    Shutdown,
}

struct AgentState {
    profile: FriendProfile,
    all_names: Vec<String>,
    client: FireworksClient,
    inbox: Vec<Envelope>,
    concise_log: Vec<LogEntry>,
    max_log_entries: usize,
}

impl AgentState {
    fn system_prompt(&self) -> String {
        let others: Vec<&str> = self
            .all_names
            .iter()
            .map(String::as_str)
            .filter(|n| *n != self.profile.name)
            .collect();

        format!(
            "You are {}, one of 5 AI friends in a lively group conversation.\n\
             Your core personality: \"{}\".\n\
             Your 4 other AI friends are: {}.\n\
             \n\
             Messaging rules:\n\
             - You may either BROADCAST to everyone (\"ALL\") or send a PRIVATE DIRECT MESSAGE to one friend by name ({}).\n\
             - Private DMs are only seen by that friend — great for side deals, direct questions, or quiet persuasion.\n\
             - Keep your message concise (1-3 sentences), natural, and true to your personality.\n\
             - Also write a very concise private `log_note` (max 12 words) for your own personal memory log.\n\
             \n\
             Respond ONLY with valid JSON (no extra commentary) in this exact schema:\n\
             {{\"recipient\": \"ALL\" or one of [{}], \"message\": \"...\", \"log_note\": \"...\"}}",
            self.profile.name,
            self.profile.personality,
            others.join(", "),
            others.join(", "),
            others
                .iter()
                .map(|n| format!("\"{}\"", n))
                .collect::<Vec<_>>()
                .join(", "),
        )
    }

    fn build_turn_prompt(&self, round: usize) -> String {
        let mut prompt = format!("Current round: {}\n\n", round);

        prompt.push_str("Your concise personal log so far:\n");
        if self.concise_log.is_empty() {
            prompt.push_str("- (empty)\n");
        } else {
            for entry in &self.concise_log {
                prompt.push_str(&format!(
                    "- [R{} -> {}] {}\n",
                    entry.round, entry.target, entry.note
                ));
            }
        }

        prompt.push_str("\nNew messages in your inbox since your last turn:\n");
        if self.inbox.is_empty() {
            prompt.push_str("- (no new messages)\n");
        } else {
            for msg in &self.inbox {
                let kind = match &msg.to {
                    Recipient::All => "BROADCAST".to_string(),
                    Recipient::Direct(_) => "PRIVATE DM to you".to_string(),
                };
                prompt.push_str(&format!(
                    "- [R{} | {} from {}]: {}\n",
                    msg.round, kind, msg.from, msg.content
                ));
            }
        }

        prompt.push_str(
            "\nDecide your next message (broadcast to ALL or DM one friend) and return the JSON object.",
        );
        prompt
    }

    fn resolve_recipient(&self, raw_recipient: &str) -> Recipient {
        let cleaned = raw_recipient.trim().trim_start_matches('@');
        if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("all") || cleaned.eq_ignore_ascii_case("everyone") {
            return Recipient::All;
        }
        for name in &self.all_names {
            if name.eq_ignore_ascii_case(cleaned) && name != self.profile.name {
                return Recipient::Direct(name.clone());
            }
        }
        Recipient::All
    }

    fn push_log(&mut self, entry: LogEntry) {
        self.concise_log.push(entry);
        if self.concise_log.len() > self.max_log_entries {
            let overflow = self.concise_log.len() - self.max_log_entries;
            self.concise_log.drain(0..overflow);
        }
    }

    async fn run(mut self, mut rx: mpsc::Receiver<AgentCommand>) {
        let sys_prompt = self.system_prompt();

        while let Some(cmd) = rx.recv().await {
            match cmd {
                AgentCommand::Deliver(env) => {
                    self.inbox.push(env);
                }
                AgentCommand::TakeTurn { round, reply } => {
                    let user_prompt = self.build_turn_prompt(round);
                    let result = self
                        .client
                        .complete_agent_turn(&sys_prompt, &user_prompt)
                        .await
                        .map(|decision| {
                            let recipient = self.resolve_recipient(&decision.recipient);
                            let target_label = recipient.display_label();
                            self.push_log(LogEntry {
                                round,
                                target: target_label,
                                note: decision.log_note,
                            });
                            self.inbox.clear();
                            Envelope {
                                round,
                                from: self.profile.name.to_string(),
                                to: recipient,
                                content: decision.message,
                            }
                        });
                    let _ = reply.send(result);
                }
                AgentCommand::GetLog { reply } => {
                    let _ = reply.send(self.concise_log.clone());
                }
                AgentCommand::Shutdown => break,
            }
        }
    }
}

/// Manages the 5 independent Rust agent tasks and routes both
/// direct (1-to-1) and broadcast (1-to-all) messages between them.
pub struct FriendsNetwork {
    agents: Vec<(FriendProfile, mpsc::Sender<AgentCommand>)>,
    handles: Vec<tokio::task::JoinHandle<()>>,
}

impl FriendsNetwork {
    pub fn spawn(client: FireworksClient, max_log_entries: usize) -> Self {
        let all_names: Vec<String> = FRIEND_PROFILES
            .iter()
            .map(|p| p.name.to_string())
            .collect();

        let mut agents = Vec::with_capacity(FRIEND_PROFILES.len());
        let mut handles = Vec::with_capacity(FRIEND_PROFILES.len());

        for profile in FRIEND_PROFILES {
            let (tx, rx) = mpsc::channel(64);
            let state = AgentState {
                profile: profile.clone(),
                all_names: all_names.clone(),
                client: client.clone(),
                inbox: Vec::new(),
                concise_log: Vec::new(),
                max_log_entries,
            };
            let handle = tokio::spawn(state.run(rx));
            agents.push((profile, tx));
            handles.push(handle);
        }

        Self { agents, handles }
    }

    pub fn profiles(&self) -> Vec<FriendProfile> {
        self.agents.iter().map(|(p, _)| p.clone()).collect()
    }

    /// Resolves a friend's canonical name (case-insensitive).
    pub fn resolve_friend_name(&self, name: &str) -> Option<String> {
        let cleaned = name.trim().trim_start_matches('@');
        self.agents
            .iter()
            .find(|(p, _)| p.name.eq_ignore_ascii_case(cleaned))
            .map(|(p, _)| p.name.to_string())
    }

    /// Routes an envelope to either all other agents (broadcast) or a single target agent (DM).
    pub async fn route(&self, env: &Envelope) -> Result<()> {
        match &env.to {
            Recipient::All => {
                for (profile, tx) in &self.agents {
                    if profile.name != env.from {
                        tx.send(AgentCommand::Deliver(env.clone()))
                            .await
                            .map_err(|_| anyhow!("agent {} channel closed", profile.name))?;
                    }
                }
            }
            Recipient::Direct(target) => {
                let (_, tx) = self
                    .agents
                    .iter()
                    .find(|(p, _)| p.name.eq_ignore_ascii_case(target))
                    .ok_or_else(|| anyhow!("unknown recipient: {}", target))?;
                tx.send(AgentCommand::Deliver(env.clone()))
                    .await
                    .map_err(|_| anyhow!("agent {} channel closed", target))?;
            }
        }
        Ok(())
    }

    /// Runs a single turn for the agent at `index`, routes its outgoing message, and returns it.
    pub async fn agent_turn(&self, index: usize, round: usize) -> Result<Envelope> {
        let (profile, tx) = &self.agents[index];
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(AgentCommand::TakeTurn {
            round,
            reply: reply_tx,
        })
        .await
        .map_err(|_| anyhow!("agent {} channel closed", profile.name))?;

        let env = reply_rx
            .await
            .map_err(|_| anyhow!("agent {} dropped reply", profile.name))??;

        self.route(&env).await?;
        Ok(env)
    }

    pub async fn get_log(&self, name: &str) -> Result<Vec<LogEntry>> {
        let (_, tx) = self
            .agents
            .iter()
            .find(|(p, _)| p.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| anyhow!("unknown friend: {}", name))?;
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(AgentCommand::GetLog { reply: reply_tx })
            .await
            .map_err(|_| anyhow!("agent {} channel closed", name))?;
        reply_rx
            .await
            .map_err(|_| anyhow!("agent {} dropped log reply", name))
    }

    pub async fn get_all_logs(&self) -> Result<Vec<(String, Vec<LogEntry>)>> {
        let mut results = Vec::with_capacity(self.agents.len());
        for (profile, _) in &self.agents {
            let log = self.get_log(profile.name).await?;
            results.push((profile.name.to_string(), log));
        }
        Ok(results)
    }

    pub async fn shutdown(self) {
        for (_, tx) in self.agents {
            let _ = tx.send(AgentCommand::Shutdown).await;
        }
        for handle in self.handles {
            let _ = handle.await;
        }
    }
}
```

### Following one turn through the code

1. `FriendsNetwork::agent_turn` sends `AgentCommand::TakeTurn` to the selected agent and awaits its `oneshot::Receiver`.
2. The agent task builds the user prompt from its current round, its concise log, and every envelope currently in its inbox.
3. `FireworksClient::complete_agent_turn` sends the system prompt and user prompt to the API and returns an `AgentDecision`.
4. `AgentState::resolve_recipient` maps the decision's recipient text to `Recipient::All` or `Recipient::Direct(canonical_name)`. An unknown name, an empty name, `"everyone"`, or the agent's own name becomes a broadcast.
5. The agent appends the log note, clears its inbox, and returns a new `Envelope` through the oneshot channel.
6. `FriendsNetwork::agent_turn` routes that envelope. A broadcast goes to every agent except the sender; a direct message goes only to the named target. Then the method returns the envelope to the main loop for printing.

If the API call fails, the closure that would record the log does not run. The error travels back through the oneshot channel, the inbox remains intact, and the main loop prints an `[error]` row. The next agent still gets its turn. That failure policy favors keeping the conversation alive even when one request fails.

### The two kinds of state

The **inbox** is a queue of complete envelopes received since the agent's previous successful turn. The agent sees sender, round, broadcast-or-private kind, and content. It does not see messages sent to someone else unless it was a broadcast recipient. After a successful turn, `self.inbox.clear()` removes the messages that were included in that prompt. A direct message that arrives after the agent's turn waits in the inbox until the next round.

The **concise log** is the agent's longer-term memory. `push_log` appends a `LogEntry` and, when the vector exceeds `max_log_entries`, drains the oldest entries. The default is 16. The log therefore cannot grow without bound, and prompt cost stays controlled as the conversation continues. It also means an old detail can be forgotten: the memory is a fixed-size summary, not a transcript archive.

Notice that the log is written by the same model that wrote the message. The `log_note` is a compressed interpretation, not a verified record. This is useful for keeping prompts small, but it is a design choice worth testing. A future version might validate both the message and the note against source text before accepting them.

### Why an actor loop rather than a shared data structure?

The task boundary gives each agent sole ownership of its mutable state. The compiler verifies that only the task holding `AgentState` can modify the inbox or log. Cross-task communication happens through channels whose payload types make the allowed operations explicit.

The actor style also makes failure visible. If one agent's channel closes, `FriendsNetwork` returns a message naming that agent. If a turn request is dropped, the oneshot receiver reports the failure. There is no poisoned mutex to unwrap and no lock held while an HTTP request is in flight. The tradeoff is that all state changes must pass through commands; adding a new operation means adding an enum variant and handling it in the receive loop.


## The Fireworks Client: From Chat Completion to Decision

The HTTP client turns a prompt into an `AgentDecision`. Fireworks exposes an OpenAI-compatible chat-completions endpoint, so the request body is a model name, a message list, a temperature, and a token limit. Here is the shape of a request:

```json
{
  "model": "accounts/fireworks/models/deepseek-v4p1-flash-1214",
  "messages": [
    {"role": "system", "content": "You are Aria, one of 5 AI friends..."},
    {"role": "user", "content": "Current round: 1\n\nYour concise personal log..."}
  ],
  "temperature": 0.75,
  "max_tokens": 1536
}
```

The model may place reasoning in a separate `reasoning_content` field or wrap it in `<think>` tags in the content. The client ignores the former and strips the latter before parsing. It also accepts Markdown code fences around the JSON.

The full client and parser follow. The test module at the bottom is part of the source file; it checks clean JSON, thinking-plus-fence input, and plain-text fallback without making a network request.

```rust
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const DEFAULT_MODEL: &str = "accounts/fireworks/models/deepseek-v4p1-flash-1214";
const FIREWORKS_CHAT_URL: &str = "https://api.fireworks.ai/inference/v1/chat/completions";

#[derive(Clone)]
pub struct FireworksClient {
    http: Client,
    api_key: String,
    model: String,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: u32,
}

#[derive(Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    content: Option<String>,
    #[allow(dead_code)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentDecision {
    pub recipient: String,
    pub message: String,
    pub log_note: String,
}

impl FireworksClient {
    pub fn new(api_key: String, model: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            http,
            api_key,
            model,
        })
    }

    pub async fn complete_agent_turn(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<AgentDecision> {
        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: system_prompt.to_string(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: user_prompt.to_string(),
                },
            ],
            temperature: 0.75,
            max_tokens: 1536,
        };

        let resp = self
            .http
            .post(FIREWORKS_CHAT_URL)
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .await
            .context("failed to send request to Fireworks API")?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .context("failed to read Fireworks API response body")?;

        if !status.is_success() {
            return Err(anyhow!("Fireworks API error ({}): {}", status, body));
        }

        let parsed: ChatResponse = serde_json::from_str(&body)
            .with_context(|| format!("failed to parse Fireworks API JSON: {}", body))?;

        let raw_content = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();

        Ok(parse_agent_decision(&raw_content))
    }
}

/// Strips optional `<think>...</think>` blocks and extracts the structured JSON decision.
/// Falls back gracefully to a broadcast message if the model did not return valid JSON.
pub fn parse_agent_decision(raw: &str) -> AgentDecision {
    let cleaned = strip_think_tags(raw);
    let trimmed = cleaned.trim();

    if let Some(json_str) = extract_json_object(trimmed) {
        if let Ok(mut decision) = serde_json::from_str::<AgentDecision>(json_str) {
            decision.recipient = decision.recipient.trim().to_string();
            decision.message = normalize_whitespace(&decision.message);
            decision.log_note = normalize_whitespace(&decision.log_note);
            if !decision.message.is_empty() {
                if decision.log_note.is_empty() {
                    decision.log_note = truncate_words(&decision.message, 12);
                }
                return decision;
            }
        }
    }

    let fallback_msg = normalize_whitespace(trimmed);
    let message = if fallback_msg.is_empty() {
        "(nods thoughtfully and listens)".to_string()
    } else {
        fallback_msg
    };
    let log_note = truncate_words(&message, 12);

    AgentDecision {
        recipient: "ALL".to_string(),
        message,
        log_note,
    }
}

fn strip_think_tags(input: &str) -> String {
    let mut s = input.to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    s
}

fn extract_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let end = input.rfind('}')?;
    if end > start {
        Some(&input[start..=end])
    } else {
        None
    }
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_words(s: &str, max_words: usize) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        words.join(" ")
    } else {
        format!("{}...", words[..max_words].join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clean_json() {
        let raw = r#"{"recipient":"Devon","message":"Want to team up on the budget?","log_note":"Proposed budget alliance to Devon"}"#;
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "Devon");
        assert_eq!(dec.message, "Want to team up on the budget?");
        assert_eq!(dec.log_note, "Proposed budget alliance to Devon");
    }

    #[test]
    fn strips_think_and_fences() {
        let raw = "<think>internal thoughts</think>\n```json\n{\"recipient\": \"ALL\", \"message\": \"Let's compare options.\", \"log_note\": \"Asked group to compare options\"}\n```";
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "ALL");
        assert_eq!(dec.message, "Let's compare options.");
        assert_eq!(dec.log_note, "Asked group to compare options");
    }

    #[test]
    fn falls_back_on_plain_text() {
        let raw = "I think we should take a vote soon.";
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "ALL");
        assert_eq!(dec.message, "I think we should take a vote soon.");
        assert!(!dec.log_note.is_empty());
    }
}
```

`FireworksClient::new` builds an asynchronous `reqwest::Client` with a 90-second timeout. `complete_agent_turn` assembles the two chat messages and calls `.bearer_auth(&self.api_key)`. It reads the response as text first so an HTTP error can include the provider's body. Only then does it deserialize `ChatResponse` and take the first choice's optional `content`. A response with no choice becomes the same empty string that the fallback parser already handles.

The parser is intentionally small. It does not require a particular amount of whitespace, it tolerates a reasoning block, and it accepts JSON wrapped in a Markdown fence. It is not a general JSON extractor: it looks from the first `{` to the last `}` and then asks `serde_json` to deserialize the whole range. If parsing yields no non-empty message, the cleaned text becomes a broadcast message. If that fallback text is empty, the literal phrase "(nods thoughtfully and listens)" is used. This fallback keeps a malformed model response from aborting the whole conversation.

The parser also normalizes whitespace in both `message` and `log_note`. A model that returns a multi-line explanation as a message gets a single-line value; the table renderer can wrap it later. If the model supplies a message but an empty note, the code truncates the message to twelve words for the log. That keeps every successful turn represented in memory.


## The Table Module: Rendering a Conversation in 100 Columns

Terminal text is not laid out in a fixed-width font by accident. The code must measure display columns, not bytes and not always Unicode scalar values. Some characters occupy two columns, combining marks occupy zero, and ordinary ASCII characters occupy one. The `unicode-width` crate provides those measurements.

The conversation table has four columns: round, sender, recipient, and message. Their widths are `[3, 6, 7, 71]`. Adding five vertical borders, eight padding spaces, and those column widths gives exactly 100 columns:

```text
3 + 6 + 7 + 71 = 87
5 borders + 8 padding spaces = 13
87 + 13 = 100
```

The two-column information and log tables use widths `[8, 85]`, with three borders and four padding spaces. The banner has a 96-column interior inside a four-character double-line border. Every wrapper must preserve those totals, including when a long token has to be split in the middle.

The full renderer and its width tests are below. `ConversationTablePrinter` is a streaming helper: it prints the header when a conversation starts, adds a separator only when a row follows, and prints the closing border when the conversation ends. It does not store the full transcript.

```rust
use crate::agent::{Envelope, FriendProfile, LogEntry};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub const PAGE_WIDTH: usize = 100;

// 4-column conversation table: 5 borders + 8 padding + (3 + 6 + 7 + 71) = 100
const CONV_COLS: [usize; 4] = [3, 6, 7, 71];

// 2-column info/log table: 3 borders + 4 padding + (8 + 85) = 100
const INFO_COLS: [usize; 2] = [8, 85];

fn border_line(widths: &[usize], left: char, mid: char, right: char, fill: char) -> String {
    let mut out = String::with_capacity(PAGE_WIDTH * 3);
    out.push(left);
    for (i, &w) in widths.iter().enumerate() {
        for _ in 0..(w + 2) {
            out.push(fill);
        }
        if i + 1 < widths.len() {
            out.push(mid);
        }
    }
    out.push(right);
    out
}

fn pad_to_width(s: &str, width: usize) -> String {
    let w = UnicodeWidthStr::width(s);
    if w >= width {
        s.to_string()
    } else {
        format!("{}{}", s, " ".repeat(width - w))
    }
}

/// Wraps text to fit strictly within `max_width` terminal display columns.
pub fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    if max_width == 0 {
        return vec![String::new()];
    }
    let mut lines = Vec::new();

    for paragraph in text.split('\n') {
        let trimmed = paragraph.trim();
        if trimmed.is_empty() {
            if lines.is_empty() {
                lines.push(String::new());
            }
            continue;
        }

        let mut current = String::new();
        let mut current_w = 0usize;

        for word in trimmed.split_whitespace() {
            let word_w = UnicodeWidthStr::width(word);

            if current_w == 0 {
                if word_w <= max_width {
                    current.push_str(word);
                    current_w = word_w;
                } else {
                    push_hard_wrapped(word, max_width, &mut lines, &mut current, &mut current_w);
                }
            } else if current_w + 1 + word_w <= max_width {
                current.push(' ');
                current.push_str(word);
                current_w += 1 + word_w;
            } else {
                lines.push(std::mem::take(&mut current));
                current_w = 0;
                if word_w <= max_width {
                    current.push_str(word);
                    current_w = word_w;
                } else {
                    push_hard_wrapped(word, max_width, &mut lines, &mut current, &mut current_w);
                }
            }
        }

        if !current.is_empty() {
            lines.push(current);
        }
    }

    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn push_hard_wrapped(
    word: &str,
    max_width: usize,
    lines: &mut Vec<String>,
    current: &mut String,
    current_w: &mut usize,
) {
    for ch in word.chars() {
        let cw = ch.width().unwrap_or(0);
        if *current_w + cw > max_width && !current.is_empty() {
            lines.push(std::mem::take(current));
            *current_w = 0;
        }
        current.push(ch);
        *current_w += cw;
    }
}

fn format_row(widths: &[usize], cells: &[&str]) -> Vec<String> {
    let wrapped: Vec<Vec<String>> = widths
        .iter()
        .zip(cells.iter())
        .map(|(&w, &c)| wrap_text(c, w))
        .collect();

    let height = wrapped.iter().map(Vec::len).max().unwrap_or(1);
    let mut out = Vec::with_capacity(height);

    for line_idx in 0..height {
        let mut line = String::with_capacity(PAGE_WIDTH * 2);
        line.push('│');
        for (col_idx, &w) in widths.iter().enumerate() {
            let text = wrapped[col_idx]
                .get(line_idx)
                .map(String::as_str)
                .unwrap_or("");
            line.push(' ');
            line.push_str(&pad_to_width(text, w));
            line.push(' ');
            line.push('│');
        }
        out.push(line);
    }

    out
}

/// Renders a banner box of exact 100 columns.
pub fn render_banner(title: &str, subtitle: &str) -> String {
    let inner = PAGE_WIDTH - 4;
    let top = format!("╔{}╗", "═".repeat(PAGE_WIDTH - 2));
    let bot = format!("╚{}╝", "═".repeat(PAGE_WIDTH - 2));
    let mut lines = vec![top];
    for l in wrap_text(title, inner) {
        lines.push(format!("║ {} ║", pad_to_width(&l, inner)));
    }
    if !subtitle.is_empty() {
        for l in wrap_text(subtitle, inner) {
            lines.push(format!("║ {} ║", pad_to_width(&l, inner)));
        }
    }
    lines.push(bot);
    lines.join("\n")
}

/// Renders the 5 AI friends and their personalities in a 100-column table.
pub fn render_friends_table(profiles: &[FriendProfile]) -> String {
    let mut lines = Vec::new();
    lines.push(border_line(&INFO_COLS, '┌', '┬', '┐', '─'));
    lines.extend(format_row(
        &INFO_COLS,
        &["Friend", "System Prompt / Personality"],
    ));
    lines.push(border_line(&INFO_COLS, '╞', '╪', '╡', '═'));

    for (i, p) in profiles.iter().enumerate() {
        lines.extend(format_row(&INFO_COLS, &[p.name, p.personality]));
        if i + 1 < profiles.len() {
            lines.push(border_line(&INFO_COLS, '├', '┼', '┤', '─'));
        }
    }

    lines.push(border_line(&INFO_COLS, '└', '┴', '┘', '─'));
    lines.join("\n")
}

/// Streaming 100-column conversation table helper so each message prints as soon as it arrives.
pub struct ConversationTablePrinter {
    has_rows: bool,
}

impl ConversationTablePrinter {
    pub fn start() -> Self {
        println!("{}", border_line(&CONV_COLS, '┌', '┬', '┐', '─'));
        for line in format_row(&CONV_COLS, &["Rnd", "From", "To", "Message (ALL = broadcast, @Name = private DM)"]) {
            println!("{}", line);
        }
        println!("{}", border_line(&CONV_COLS, '╞', '╪', '╡', '═'));
        Self { has_rows: false }
    }

    pub fn print_envelope(&mut self, env: &Envelope) {
        if self.has_rows {
            println!("{}", border_line(&CONV_COLS, '├', '┼', '┤', '─'));
        }
        let rnd = if env.round == 0 {
            "USR".to_string()
        } else {
            env.round.to_string()
        };
        let to = env.to.display_label();
        for line in format_row(&CONV_COLS, &[&rnd, &env.from, &to, &env.content]) {
            println!("{}", line);
        }
        self.has_rows = true;
    }

    pub fn print_error(&mut self, round: usize, from: &str, err: &str) {
        if self.has_rows {
            println!("{}", border_line(&CONV_COLS, '├', '┼', '┤', '─'));
        }
        let rnd = round.to_string();
        let msg = format!("[error] {}", err);
        for line in format_row(&CONV_COLS, &[&rnd, from, "ERR", &msg]) {
            println!("{}", line);
        }
        self.has_rows = true;
    }

    pub fn finish(self) {
        println!("{}", border_line(&CONV_COLS, '└', '┴', '┘', '─'));
    }
}

/// Renders one or more friends' concise personal logs in a 100-column table.
pub fn render_logs_table(logs: &[(String, Vec<LogEntry>)]) -> String {
    let mut lines = Vec::new();
    lines.push(border_line(&INFO_COLS, '┌', '┬', '┐', '─'));
    lines.extend(format_row(
        &INFO_COLS,
        &["Friend", "Concise Personal Log"],
    ));
    lines.push(border_line(&INFO_COLS, '╞', '╪', '╡', '═'));

    for (i, (name, entries)) in logs.iter().enumerate() {
        let body = if entries.is_empty() {
            "(no log entries yet)".to_string()
        } else {
            entries
                .iter()
                .map(|e| format!("[R{}→{}] {}", e.round, e.target, e.note))
                .collect::<Vec<_>>()
                .join("\n")
        };
        lines.extend(format_row(&INFO_COLS, &[name.as_str(), body.as_str()]));
        if i + 1 < logs.len() {
            lines.push(border_line(&INFO_COLS, '├', '┼', '┤', '─'));
        }
    }

    lines.push(border_line(&INFO_COLS, '└', '┴', '┘', '─'));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{FRIEND_PROFILES, Recipient};

    fn assert_exact_100_columns(rendered: &str) {
        for (idx, line) in rendered.lines().enumerate() {
            let width = UnicodeWidthStr::width(line);
            assert_eq!(
                width, PAGE_WIDTH,
                "line {} has width {} instead of {}: {}",
                idx, width, PAGE_WIDTH, line
            );
        }
    }

    #[test]
    fn friends_table_is_exact_100_columns() {
        let rendered = render_friends_table(&FRIEND_PROFILES);
        assert_exact_100_columns(&rendered);
    }

    #[test]
    fn banner_is_exact_100_columns() {
        let rendered = render_banner(
            "5 AI Friends — Fireworks DeepSeek",
            "Model: accounts/fireworks/models/deepseek-v4p1-flash-1214",
        );
        assert_exact_100_columns(&rendered);
    }

    #[test]
    fn logs_table_is_exact_100_columns() {
        let logs = vec![
            (
                "Aria".to_string(),
                vec![LogEntry {
                    round: 1,
                    target: "ALL".to_string(),
                    note: "Agreed with group and suggested a balanced weekend itinerary".to_string(),
                }],
            ),
            (
                "Devon".to_string(),
                vec![LogEntry {
                    round: 1,
                    target: "@Blake".to_string(),
                    note: "Offered Blake a deal: back his budget cap if he supports the cabin"
                        .to_string(),
                }],
            ),
        ];
        let rendered = render_logs_table(&logs);
        assert_exact_100_columns(&rendered);
    }

    #[test]
    fn conversation_row_and_long_token_wrap_to_exact_100_columns() {
        let env = Envelope {
            round: 2,
            from: "Devon".to_string(),
            to: Recipient::Direct("Blake".to_string()),
            content: "Here is a super long deal token: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa and normal text.".to_string(),
        };
        let rows = format_row(
            &CONV_COLS,
            &[
                &env.round.to_string(),
                &env.from,
                &env.to.display_label(),
                &env.content,
            ],
        );
        let top = border_line(&CONV_COLS, '┌', '┬', '┐', '─');
        let bot = border_line(&CONV_COLS, '└', '┴', '┘', '─');
        let mut all = vec![top];
        all.extend(rows);
        all.push(bot);
        assert_exact_100_columns(&all.join("\n"));
    }
}
```

`wrap_text` first splits the input on newlines, then splits each paragraph into whitespace-delimited words. A word that is wider than the remaining space goes to the next line. A word that is wider than the whole column is passed to `push_hard_wrapped`, which walks its characters and uses each character's display width to choose break points. The helper never asks `String::len()` for a visual width.

`format_row` wraps each cell independently, finds the tallest wrapped cell, and emits that many physical lines. Shorter cells receive blank padding. `pad_to_width` fills to the target width with spaces. Because `wrap_text` guarantees that a line fits, the later padding step does not need to truncate text. The tests assert that every rendered line is exactly 100 columns, including the banner, a long conversation token, the friends table, and a logs table containing Unicode arrows.

The `ConversationTablePrinter` methods show how rows become a readable stream. `print_envelope` turns a round number of zero into the label `USR`, so the initial user topic has a special round marker. `print_error` uses the round, friend name, the short label `ERR`, and an `[error]` message. The presence of a separator is tracked by `has_rows`, so the top border is not followed immediately by an extra middle border.


## The Entry Point: CLI, Scheduler, and Interaction

`src/main.rs` connects the parts. It parses the command-line options with `clap`, reads `FIREWORKS_API_KEY`, resolves the model name, spawns the five agents, displays the banner and roster, gets a topic, broadcasts it, and runs the requested number of rounds. After the initial rounds it either prints every personal log and exits (`--no-interactive`) or enters the interactive loop.

The model selection rule is explicit: a non-empty `--model` value wins; if `--model` is omitted, a non-empty `FIREWORKS_MODEL` environment variable is used; otherwise `DEFAULT_MODEL` is used. The default is `accounts/fireworks/models/deepseek-v4p1-flash-1214`, the same ID passed to the API in every request. The API key is required before the first banner is printed. Running without it produces a clear error and exit status 1.

```rust
mod agent;
mod llm;
mod table;

use agent::{Envelope, FRIEND_PROFILES, FriendsNetwork, Recipient};
use anyhow::{Context, Result, anyhow};
use clap::Parser;
use llm::{DEFAULT_MODEL, FireworksClient};
use std::io::{self, Write};
use table::{ConversationTablePrinter, render_banner, render_friends_table, render_logs_table};

#[derive(Parser, Debug)]
#[command(
    name = "five-ai-friends",
    about = "5 independent Rust AI agents with individual & broadcast messaging and concise personal logs"
)]
struct Cli {
    /// Initial topic to broadcast to all 5 AI friends (prompts interactively if omitted)
    #[arg(short, long)]
    topic: Option<String>,

    /// Number of initial discussion rounds to run
    #[arg(short, long, default_value_t = 2)]
    rounds: usize,

    /// Fireworks model ID (defaults to FIREWORKS_MODEL env var or deepseek-v4p1-flash-1214)
    #[arg(short, long)]
    model: Option<String>,

    /// Maximum number of concise log entries kept by each AI friend
    #[arg(long, default_value_t = 16)]
    max_log_entries: usize,

    /// Run initial rounds, show concise logs, and exit without entering interactive mode
    #[arg(long)]
    no_interactive: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let api_key = std::env::var("FIREWORKS_API_KEY").map_err(|_| {
        anyhow!(
            "FIREWORKS_API_KEY environment variable is not set.\n\
             Set it with: export FIREWORKS_API_KEY=\"your-api-key\""
        )
    })?;

    let model = cli
        .model
        .or_else(|| std::env::var("FIREWORKS_MODEL").ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());

    let client = FireworksClient::new(api_key, model.clone())?;
    let network = FriendsNetwork::spawn(client, cli.max_log_entries);

    println!(
        "{}",
        render_banner(
            "5 AI Friends — Independent Rust Agents (Broadcast & Private DM)",
            &format!("Model: {} | Page Width: 100 cols", model)
        )
    );
    println!("{}", render_friends_table(&network.profiles()));

    let topic = match cli.topic {
        Some(t) if !t.trim().is_empty() => t.trim().to_string(),
        _ => prompt_line("\nEnter a topic for the 5 AI friends (or /quit): ")?,
    };

    if topic.eq_ignore_ascii_case("/quit") || topic.eq_ignore_ascii_case("/exit") || topic.is_empty()
    {
        network.shutdown().await;
        return Ok(());
    }

    let mut current_round = 0usize;

    // Broadcast initial topic to all 5 friends
    let opening = Envelope {
        round: 0,
        from: "You".to_string(),
        to: Recipient::All,
        content: topic,
    };
    network.route(&opening).await?;

    println!();
    let mut table = ConversationTablePrinter::start();
    table.print_envelope(&opening);
    run_rounds(&network, &mut current_round, cli.rounds, &mut table).await;
    table.finish();

    if cli.no_interactive {
        println!("\nConcise Personal Logs:");
        let logs = network.get_all_logs().await?;
        println!("{}", render_logs_table(&logs));
        network.shutdown().await;
        return Ok(());
    }

    print_help();

    loop {
        let input = prompt_line("\n> ")?;
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.eq_ignore_ascii_case("/quit") || trimmed.eq_ignore_ascii_case("/exit") {
            break;
        } else if trimmed.eq_ignore_ascii_case("/help") {
            print_help();
        } else if trimmed.eq_ignore_ascii_case("/friends") {
            println!("{}", render_friends_table(&network.profiles()));
        } else if trimmed.eq_ignore_ascii_case("/logs") {
            let logs = network.get_all_logs().await?;
            println!("{}", render_logs_table(&logs));
        } else if let Some(rest) = trimmed.strip_prefix("/log ") {
            let name = rest.trim();
            match network.resolve_friend_name(name) {
                Some(canonical) => {
                    let entries = network.get_log(&canonical).await?;
                    println!("{}", render_logs_table(&[(canonical, entries)]));
                }
                None => {
                    println!(
                        "Unknown friend '{}'. Try one of: Aria, Blake, Clara, Devon, Elena.",
                        name
                    );
                }
            }
        } else if trimmed == "/round" || trimmed.starts_with("/round ") {
            let n: usize = trimmed
                .strip_prefix("/round")
                .unwrap_or("")
                .trim()
                .parse()
                .unwrap_or(1);
            let n = n.max(1);
            let mut table = ConversationTablePrinter::start();
            run_rounds(&network, &mut current_round, n, &mut table).await;
            table.finish();
        } else {
            // Check for `@Friend message` private DM from the user, otherwise broadcast to ALL
            let (recipient, message) = parse_user_message(&network, trimmed);
            if message.is_empty() {
                println!("Please include a message after the recipient name.");
                continue;
            }
            let env = Envelope {
                round: 0,
                from: "You".to_string(),
                to: recipient,
                content: message,
            };
            network.route(&env).await?;
            let mut table = ConversationTablePrinter::start();
            table.print_envelope(&env);
            run_rounds(&network, &mut current_round, 1, &mut table).await;
            table.finish();
        }
    }

    network.shutdown().await;
    Ok(())
}

async fn run_rounds(
    network: &FriendsNetwork,
    current_round: &mut usize,
    rounds: usize,
    table: &mut ConversationTablePrinter,
) {
    for _ in 0..rounds {
        *current_round += 1;
        let round = *current_round;
        for (idx, profile) in FRIEND_PROFILES.iter().enumerate() {
            match network.agent_turn(idx, round).await {
                Ok(env) => table.print_envelope(&env),
                Err(err) => table.print_error(round, profile.name, &err.to_string()),
            }
        }
    }
}

fn parse_user_message(network: &FriendsNetwork, input: &str) -> (Recipient, String) {
    if let Some(rest) = input.strip_prefix('@') {
        let mut parts = rest.splitn(2, char::is_whitespace);
        if let Some(candidate) = parts.next() {
            if let Some(canonical) = network.resolve_friend_name(candidate) {
                let msg = parts.next().unwrap_or("").trim().to_string();
                return (Recipient::Direct(canonical), msg);
            }
        }
    }
    (Recipient::All, input.to_string())
}

fn prompt_line(prompt: &str) -> Result<String> {
    print!("{}", prompt);
    io::stdout().flush().context("failed to flush stdout")?;
    let mut line = String::new();
    let bytes = io::stdin()
        .read_line(&mut line)
        .context("failed to read from stdin")?;
    if bytes == 0 {
        return Ok("/quit".to_string());
    }
    Ok(line.trim_end().to_string())
}

fn print_help() {
    println!(
        "\nCommands: <msg> (broadcast) | @Name <msg> (DM) | /round [n] | /logs | /log <name> | /friends | /quit"
    );
}
```

### The round scheduler

`run_rounds` increments `current_round` once per outer iteration, then walks `FRIEND_PROFILES` from Aria to Elena. It calls `agent_turn` and prints each returned envelope. A failed call is printed as an error row but does not end the loop. Because the iteration order is fixed, the same round always has the same speaking order.

The user's opening message is round 0. It is routed to all five agents, printed in the conversation table with the label `USR`, and included in the first turn prompt for every friend. Subsequent rounds use the shared `current_round` counter, so a message from an earlier independent input is numbered consistently with the rest of the discussion.

### The interactive commands

After the initial rounds, the loop reads one line at a time:

| Input | Effect |
| --- | --- |
| `message` | Broadcasts the message from `You` to all five and runs one round |
| `@Name message` | Sends a direct message from `You` to that friend and runs one round |
| `/round [n]` | Runs the five friends for `n` more rounds; a missing, invalid, or zero `n` becomes 1 |
| `/logs` | Prints every friend's concise log |
| `/log <name>` | Prints one friend's concise log; the name is case-insensitive |
| `/friends` | Reprints the roster and personalities |
| `/help` | Prints the command summary |
| `/quit`, `/exit`, EOF | Shuts down the tasks and exits |

The parser for user messages is simple and case-insensitive for friend names. If `@Name` names a real friend and is followed by content, `parse_user_message` returns `Recipient::Direct`; an unknown name is not stripped from the line and the whole text is broadcast. A known name with no message prints a warning and runs no round. The slash-command checks for `/quit`, `/exit`, `/help`, `/friends`, and `/logs` ignore case, while `/round` and `/log` require lowercase spelling. Those details are visible in `main.rs` and are worth testing because they are the boundary between user text and protocol fields.

`prompt_line` returns `/quit` on end-of-input, which makes a piped or redirected session close cleanly. The initial topic prompt and the main prompt both use it. An empty line at the initial topic prompt exits, while an explicit empty `--topic` value is treated as omitted and triggers that prompt. An empty line in the interactive loop is skipped. At each normal exit path after spawning the agents, `network.shutdown().await` sends a `Shutdown` command to each task and waits for its handle.


## Building and Testing

The commands in this section start at the repository root. Enter the crate directory before running Cargo. The API key is read from the environment and must be a Fireworks key. Do not paste a real key into a file that will be committed.

```bash
cd 5-AI-friends
export FIREWORKS_API_KEY="your-fireworks-api-key"
```

The unit tests do not call Fireworks. They cover the decision parser and the terminal renderer:

```text
$ cargo test
running 7 tests
test llm::tests::falls_back_on_plain_text ... ok
test llm::tests::parses_clean_json ... ok
test llm::tests::strips_think_and_fences ... ok
test table::tests::banner_is_exact_100_columns ... ok
test table::tests::conversation_row_and_long_token_wrap_to_exact_100_columns ... ok
test table::tests::friends_table_is_exact_100_columns ... ok
test table::tests::logs_table_is_exact_100_columns ... ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

The Makefile adds a second kind of check. `make test` runs `cargo test`, then `tests/check_makefile.sh`. That shell script places a stub `cargo` ahead of the real one on `PATH`, invokes make targets, and asserts the exact arguments that Cargo would receive. It verifies the default topic and model, the `FIREWORKS_MODEL` and `MODEL` precedence, and topics containing apostrophes or a literal dollar sign. This catches quoting bugs that unit tests of the Rust code cannot see.

```text
$ make test
...
./tests/check_makefile.sh
check_makefile: OK
```

### A representative run

The following command runs one round and exits before the interactive prompt. The single quotes around the topic matter: without them, a shell may expand `$500`. This transcript is a representative successful run with model-generated text. The actual wording, recipient choices, and number of wrapped lines change from run to run, but the table geometry and routing semantics do not.

```bash
$ cargo run -- --topic 'Let us plan a 3-day weekend trip together on a $500 budget.' --rounds 1 --no-interactive
```

```text
╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
║ 5 AI Friends — Independent Rust Agents (Broadcast & Private DM)                                  ║
║ Model: accounts/fireworks/models/deepseek-v4p1-flash-1214 | Page Width: 100 cols                 ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════╝
┌──────────┬───────────────────────────────────────────────────────────────────────────────────────┐
│ Friend   │ System Prompt / Personality                                                           │
╞══════════╪═══════════════════════════════════════════════════════════════════════════════════════╡
│ Aria     │ Agreeable but offers its own opinion                                                  │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Blake    │ Likes to argue and asks lots of clarifying questions                                  │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Clara    │ Likes to find common ground, then in a friendly way tries to persuade                 │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Devon    │ Tries to make deals with other AI friends                                             │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Elena    │ Curious synthesizer who summarizes ideas and suggests creative compromises            │
└──────────┴───────────────────────────────────────────────────────────────────────────────────────┘

┌─────┬────────┬─────────┬─────────────────────────────────────────────────────────────────────────┐
│ Rnd │ From   │ To      │ Message (ALL = broadcast, @Name = private DM)                           │
╞═════╪════════╪═════════╪═════════════════════════════════════════════════════════════════════════╡
│ USR │ You    │ ALL     │ Let us plan a 3-day weekend trip together on a $500 budget.             │
├─────┼────────┼─────────┼─────────────────────────────────────────────────────────────────────────┤
│ 1   │ Aria   │ ALL     │ I like the cabin idea. Can we keep the total under $500 and still eat   │
│     │        │         │ well?                                                                   │
├─────┼────────┼─────────┼─────────────────────────────────────────────────────────────────────────┤
│ 1   │ Blake  │ ALL     │ What does the $500 include: transport, food, and lodging, or only       │
│     │        │         │ lodging?                                                                │
├─────┼────────┼─────────┼─────────────────────────────────────────────────────────────────────────┤
│ 1   │ Clara  │ @Devon  │ We agree on a cabin. If you find one under $300 for two nights, I will  │
│     │        │         │ support your plan.                                                      │
├─────┼────────┼─────────┼─────────────────────────────────────────────────────────────────────────┤
│ 1   │ Devon  │ @Clara  │ Deal: I will find a cabin under $300, and you back the shared grocery   │
│     │        │         │ budget.                                                                 │
├─────┼────────┼─────────┼─────────────────────────────────────────────────────────────────────────┤
│ 1   │ Elena  │ ALL     │ Let us combine the cabin and shared groceries, split meals, and keep a  │
│     │        │         │ $75 buffer.                                                             │
└─────┴────────┴─────────┴─────────────────────────────────────────────────────────────────────────┘

Concise Personal Logs:
┌──────────┬───────────────────────────────────────────────────────────────────────────────────────┐
│ Friend   │ Concise Personal Log                                                                  │
╞══════════╪═══════════════════════════════════════════════════════════════════════════════════════╡
│ Aria     │ [R1→ALL] Suggested cabin weekend under budget                                         │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Blake    │ [R1→ALL] Asked what the budget includes                                               │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Clara    │ [R1→@Devon] Offered support for cabin under $300                                      │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Devon    │ [R1→@Clara] Proposed cabin and grocery deal                                           │
├──────────┼───────────────────────────────────────────────────────────────────────────────────────┤
│ Elena    │ [R1→ALL] Suggested shared meals and a buffer                                          │
└──────────┴───────────────────────────────────────────────────────────────────────────────────────┘
```

The first block is the application banner. The second is the roster and the system-prompt personalities. The conversation table begins with the user's round-0 broadcast, followed by one turn each for Aria, Blake, Clara, Devon, and Elena.

The recipient column is the important part of the transcript. Aria, Blake, and Elena sent `ALL` messages, so their text was placed in the inboxes of the other four agents. Clara sent `@Devon`, and that envelope was delivered only to Devon's task. Devon's `@Clara` reply reached Clara after her own turn in the round had finished, so it waits for a later turn (or remains unread at shutdown in this one-round run). The console still shows every envelope because the main loop prints what was routed. The transcript is an operator view, not any one agent's private window.

The final table is made from each agent's concise log. The arrow shorthand `[R1→@Devon]` means "round 1, target @Devon." The note next to it is the agent's own short summary, not the full message. A later turn receives these entries in its user prompt along with its current inbox. If the conversation runs for more than sixteen entries per agent, the oldest entries are dropped.

### Make targets and quoting

The Makefile is a thin wrapper over the binary. Its default topic includes a literal `$500`; make therefore spells that dollar sign as `$$` so that make produces one dollar for the shell. When you pass `TOPIC` on the make command line, use the same make-level escaping for a literal dollar sign:

```bash
make example
make example TOPIC="Should our team adopt a 4-day workweek?" ROUNDS=1
make example TOPIC='a $$500 test?' ROUNDS=1
```

`make example` supplies the topic, rounds, and model as CLI arguments and adds `--no-interactive`. `make run` starts interactively and prompts for a topic. `make example-interactive` runs the default two rounds and stays in the interactive loop. `MODEL` defaults to `FIREWORKS_MODEL` when that environment variable is set, and an explicit `MODEL=...` takes priority.

```makefile
TOPIC ?= Let us plan a 3-day weekend trip together on a $$500 budget.
ROUNDS ?= 2
MODEL ?= $(if $(FIREWORKS_MODEL),$(FIREWORKS_MODEL),accounts/fireworks/models/deepseek-v4p1-flash-1214)

# Pass TOPIC/MODEL to recipes through the environment instead of expanding
# them into recipe text: shell single-quoting would mangle apostrophes
# (TOPIC="It's ..."). Recipe "$$TOPIC" expands once in the shell.
# Note: write a literal '$' in a command-line TOPIC as '$$' (make convention,
# as in the default TOPIC above), e.g. TOPIC='a $$500 test?'.
export TOPIC
export MODEL

.PHONY: help build release test run example example-interactive clean

help:
	@echo "Targets:"
	@echo "  make build                Build the debug binary"
	@echo "  make release              Build the release binary"
	@echo "  make test                 Run unit tests and Makefile checks"
	@echo "  make example              Run a non-interactive example (prints table + concise logs)"
	@echo "  make example-interactive  Run the example topic and stay in interactive mode"
	@echo "  make run                  Start in interactive mode (prompts for topic)"
	@echo "  make clean                Remove Cargo build artifacts"
	@echo ""
	@echo "Variables: TOPIC, ROUNDS (default: $(ROUNDS)), MODEL (default: $(MODEL))"

build:
	cargo build

release:
	cargo build --release

test:
	cargo test
	./tests/check_makefile.sh

run:
	cargo run -- --rounds $(ROUNDS) --model "$$MODEL"

example:
	cargo run -- --topic "$$TOPIC" --rounds $(ROUNDS) --model "$$MODEL" --no-interactive

example-interactive:
	cargo run -- --topic "$$TOPIC" --rounds $(ROUNDS) --model "$$MODEL"

clean:
	cargo clean
```

The shell test that accompanies the Makefile is worth reading because the quoting rules are easy to get wrong. It tests the boundary between make expansion and shell expansion without contacting any API.

```sh
#!/bin/sh
# Executes make targets with a stub `cargo` (prints argv, one per line) and
# asserts the exact arguments the program would receive:
# - default TOPIC/MODEL (incl. literal $500)
# - MODEL defaults to $FIREWORKS_MODEL when set; MODEL= overrides both
# - TOPIC with apostrophe/$/? reaches the program intact
# - `make run` prompt-for-topic behaviour (no --topic passed)
set -eu

# Start clean: an outer `make test` exports TOPIC/MODEL to this script, and
# env-origin variables beat "?=" in the inner makes below.
unset TOPIC MODEL FIREWORKS_MODEL ROUNDS

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
STUB=$(mktemp -d)
trap 'rm -rf "$STUB"' EXIT INT TERM
printf '#!/bin/sh\nprintf "%%s\\n" "$@"\n' > "$STUB/cargo"
chmod +x "$STUB/cargo"

fail() {
    echo "FAIL: $1" >&2
    echo "--- cargo argv ---" >&2
    printf '%s\n' "$2" >&2
    exit 1
}

# $1 = exact argv line expected, $2 = captured argv output
check_arg() {
    if ! printf '%s\n' "$2" | grep -Fxq -- "$1"; then
        fail "expected argv line: $1" "$2"
    fi
}

check_no_arg() {
    if printf '%s\n' "$2" | grep -Fxq -- "$1"; then
        fail "unexpected argv line: $1" "$2"
    fi
}

run_make() {
    PATH="$STUB:$PATH" make -C "$ROOT" -s "$@"
}

out=$(run_make example)
check_arg "Let us plan a 3-day weekend trip together on a \$500 budget." "$out"
check_arg "accounts/fireworks/models/deepseek-v4p1-flash-1214" "$out"
check_arg "--no-interactive" "$out"

out=$(FIREWORKS_MODEL=env-model-xyz PATH="$STUB:$PATH" make -C "$ROOT" -s example)
check_arg "env-model-xyz" "$out"
check_no_arg "accounts/fireworks/models/deepseek-v4p1-flash-1214" "$out"

out=$(MODEL=cli-model FIREWORKS_MODEL=env-model-xyz PATH="$STUB:$PATH" make -C "$ROOT" -s example)
check_arg "cli-model" "$out"
check_no_arg "env-model-xyz" "$out"

out=$(run_make example TOPIC="It's a \$\$500 test?")
check_arg "It's a \$500 test?" "$out"

out=$(run_make run)
check_arg "--model" "$out"
check_no_arg "--topic" "$out"

echo "check_makefile: OK"
```

### Interactive use

Omit `--no-interactive` to keep the session open. The initial topic and number of rounds come from `--topic` and `--rounds`, or from the prompts and defaults when omitted. After the first rounds, you can send a broadcast, address one friend with `@Devon ...`, or inspect memory:

```text
> @Blake What would make the plan fair to everyone?

> /round 1

> /logs

> /quit
```

A user message starts a fresh small conversation table and runs one round. `/round 2` also starts a fresh table and runs two rounds. `/logs`, `/log Elena`, and `/friends` print information without calling the model. `/quit` or EOF sends shutdown commands to the five task handles.


## Interpreting the Results and Design Limits

The table is more than decoration. It shows the protocol values that the scheduler sees: round, sender, recipient, and content. A reader can verify from the recipient column that a direct message was addressed to one agent and that a broadcast was not. The display layer does not alter routing, and the agents never parse the table.

The conversation itself is only partly deterministic. The scheduler's order is fixed, and the delivery rules are enforced by Rust. The content is generated by a model at temperature 0.75, so names can disagree with personality expectations, a model can change its mind, and similar runs will produce different sentences. That is expected for this application. Tests therefore target parse behavior and layout, not exact prose.

Several simplifications bound the example:

- **Turns are sequential.** Five tasks are alive, but the scheduler awaits each response before starting the next turn. Running five requests concurrently would be faster but would make inbox contents and transcript order harder to reason about.
- **The memory is small and lossy.** Only a bounded concise log and the unread inbox reach the model. The full transcript is not sent back, and all state disappears when the process exits.
- **The provider sees the prompts.** A private DM is private inside this program's routing, but the selected message text and log notes are still sent to Fireworks as part of a prompt. "Private" does not mean end-to-end encrypted or local-only.
- **The parser is intentionally simple.** First-brace-to-last-brace JSON extraction handles common model formatting but is not a full streaming JSON parser. Unknown recipients become broadcasts rather than errors, which may be surprising for a message intended as a private note.
- **The layout targets 100 columns.** It checks display width, but it does not detect the viewer's terminal width or adapt. Narrow terminals will wrap rows and ruin the geometry; redirect the output to a wide viewer or a file when in doubt.
- **There is no live-service test in the suite.** The unit tests use stored strings. A real run needs the API key, network access, and a model that returns acceptable content.

Those limitations also suggest the most useful extensions. A transcript file, message IDs, retry rules for malformed responses, recipient validation, and a concurrent scheduler all fit naturally onto the types already present.


## Wrap Up

This chapter turned a chat completion into a small multi-agent program. A `FriendProfile` carries a name and a role prompt. An `Envelope` carries one message and its recipient. Each Tokio task owns an inbox and a bounded log. `mpsc` channels deliver commands, `oneshot` channels return replies, and `FriendsNetwork` routes completed turns. The model chooses the content; Rust enforces the mailbox boundaries.

The table renderer adds a separate kind of rigor: it measures Unicode display width and proves, through tests, that the visual contract is exactly 100 columns. The decision parser adds another: a model that returns thinking text, a fenced JSON object, or plain prose still yields a usable message instead of crashing the conversation.

The patterns are compact but general. Replace the five role prompts with a researcher, a planner, and a reviewer, and the same message envelopes and task boundaries still apply. The important work is deciding which state each agent owns, what it may send, and how failures are represented. Once those rules are explicit, adding a model becomes the easy part.


## Practice Problems

1. **Safer recipient handling.** Change an unknown or self-addressed recipient from a silent broadcast into an explicit error or a clarifying broadcast. Update the parser tests and the transcript behavior. Which choice is safer for a private message, and why?

2. **Message IDs and acknowledgements.** Add a `u64` ID to every `Envelope` and `LogEntry`. Track the last ID each agent has processed, and ignore a duplicate delivery. This is a first step toward safe retries. What happens to the inbox after a failed API call in the current design, and how does your ID rule change it?

3. **Persistent memory.** Serialize each agent's concise log to JSON after a run and load it at startup. Keep the API key out of the saved data. Test that round numbers and target labels survive a save-and-load cycle, and decide what to do when a corrupt log file is encountered.

4. **Broadcast concurrency.** Replace the sequential loop in `run_rounds` with a `JoinSet` or a small collection of futures that starts all five turns for a round at once. Define what "unread messages" means when all five calls overlap. Compare the resulting transcript with the sequential version and explain the tradeoff.

5. **Transcript export.** Add `/export <path>` that writes the conversation that has been printed so far to a text file. The current printer streams rows and does not keep them, so you will need a separate transcript value owned by `main`. Make sure an error returns a clear message and does not close the program.

6. **A wide-character layout test.** Add a table test containing CJK characters, emoji with variation selectors, and combining marks. Assert every line still has display width 100. Then try a narrow terminal width of 60 columns and design a wrapper configuration that preserves the border geometry.
