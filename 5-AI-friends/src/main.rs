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
