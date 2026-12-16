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
