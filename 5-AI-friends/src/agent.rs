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
