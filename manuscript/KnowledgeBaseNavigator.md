# LLM Integration: The Knowledge Base Navigator

The previous chapter showed how to wrap a local Ollama model with a clean Rust API. This chapter takes LLM integration further by building a **two-stage conversational pipeline** backed by the Gemini API — a system that can take any phrase, sentence, or list of entity names, identify the encyclopedic entities involved, and retrieve detailed factual information about each one.

The motivation comes from a fundamental tension in AI information retrieval. On one side, unstructured search (ask the LLM anything) is flexible and natural but prone to hallucination and staleness. On the other side, structured queries (SPARQL against a knowledge graph) are accurate and verifiable but require you to know the exact entity identifiers and property codes before you query. The knowledge base navigator bridges the gap: the LLM handles the unstructured natural language input and identifies what the user is asking about; then the LLM again provides the encyclopedic content, acting as a structured knowledge retrieval agent through carefully engineered prompts.

This two-stage architecture — **entity extraction first, detail retrieval second** — is a pattern that scales naturally to larger information systems. It mirrors how a reference librarian works: first understand what the patron is looking for, then retrieve the right resources. By separating identification from retrieval, we can apply different filtering, ranking, or verification at each stage.

The source code for this chapter is in the **knowledge-base-navigator** crate.


## Design: A Two-Stage LLM Pipeline

The system runs a **REPL loop** (Read-Eval-Print Loop) — a conversational interface where the user types a query, the system responds, and the cycle repeats. A successful, nonempty query with a numeric selection makes two LLM calls; empty input, end of input, and an empty selection do not.

**Stage 1 — Entity Extraction**: The user's input (which might be raw entity names, a sentence, or a descriptive phrase) is sent to Gemini with a prompt asking it to identify encyclopedic entities and return a numbered list. This stage normalizes any input format into a clean list that the user can select from.

**Stage 2 — Deep Retrieval**: The user selects one or more entity numbers. A second Gemini call asks for detailed encyclopedic information about each selected entity, plus an analysis of any relationships between them.

The result is a conversational interface that requires no database, no SPARQL knowledge, and no manual entity disambiguation — the LLM handles all of it.


## Crate Dependencies

```toml
[package]
name = "knowledge-base-navigator"
version = "0.1.0"
edition = "2021"

[dependencies]
reqwest = { version = "0.12", features = ["blocking", "json"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
```

The dependency list is minimal: `reqwest` for HTTP, `serde` and `serde_json` for JSON. No LLM SDK is needed — we call the Gemini REST API directly, giving us complete control over the request and response structures.


## Custom Error Type

The crate defines a typed error enum covering all the ways the navigator can fail:

```rust
#[derive(Debug)]
pub enum KbnError {
    /// HTTP-level error from reqwest
    Http(reqwest::Error),
    /// JSON serialization/deserialization error
    Json(serde_json::Error),
    /// Missing API key
    MissingApiKey,
    /// The API response didn't contain usable text
    NoContent(String),
}

impl fmt::Display for KbnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KbnError::Http(e) => {
                // Include the underlying causes ("connection refused", ...),
                // which the top-level reqwest message leaves out.
                write!(f, "HTTP error: {e}")?;
                let mut cause = std::error::Error::source(e);
                while let Some(c) = cause {
                    write!(f, ": {c}")?;
                    cause = c.source();
                }
                Ok(())
            }
            KbnError::Json(e) => write!(f, "JSON error: {e}"),
            KbnError::MissingApiKey => {
                write!(f, "GOOGLE_API_KEY environment variable is not set")
            }
            KbnError::NoContent(msg) => write!(f, "No content in response: {msg}"),
        }
    }
}
```

The `MissingApiKey` variant is important for user experience: instead of a cryptic deserialization error when the API key is absent, the user sees a clear message naming exactly what environment variable to set. This is a common professional pattern — distinguish configuration errors (fixable before the program runs) from runtime errors (fixable by retrying or changing input).


## Gemini API Types

The Gemini `generateContent` REST API uses a nested JSON structure for messages. We define matching Rust structs with `serde` derive macros:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part {
    text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Content {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    parts: Vec<Part>,
}

#[derive(Debug, Serialize)]
struct GenerateContentRequest {
    contents: Vec<Content>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<Content>,
}

#[derive(Debug, Deserialize)]
struct GenerateContentResponse {
    candidates: Option<Vec<Candidate>>,
}
```

The `#[serde(skip_serializing_if = "Option::is_none")]` attribute on the `role` field means the field is omitted from the JSON output when it is `None`. This produces cleaner request bodies and is the correct behavior for APIs that distinguish between an absent field (use server default) and a null field (explicitly set to null).

`GenerateContentRequest` derives only `Serialize` (it is sent but never received). `GenerateContentResponse` derives only `Deserialize` (it is received but never sent). `Content` and `Part` derive both because they appear in both request and response bodies. This is precise annotation — each struct derives only what it needs.


## The Gemini Client

```rust
struct GeminiClient {
    api_key: String,
    model: String,
    client: reqwest::blocking::Client,
}

impl GeminiClient {
    /// Create a new client, reading `GOOGLE_API_KEY` from the environment.
    fn new() -> Result<Self, KbnError> {
        let api_key = std::env::var("GOOGLE_API_KEY").unwrap_or_default();
        Self::with_api_key(api_key)
    }

    /// Create a client from an explicit key (no environment access,
    /// so it is unit-testable without mutating process state).
    fn with_api_key(api_key: impl Into<String>) -> Result<Self, KbnError> {
        let api_key = api_key.into();
        if api_key.is_empty() {
            return Err(KbnError::MissingApiKey);
        }

        Ok(Self {
            api_key,
            model: "gemini-2.5-flash".to_string(),
            client: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()?,
        })
    }

    /// Send a user prompt to Gemini and return the text of the response.
    ///
    /// This mirrors the Common Lisp `get-gemini-chat-completion` function.
    fn chat_completion(&self, user_prompt: &str) -> Result<String, KbnError> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );

        let request_body = GenerateContentRequest {
            contents: vec![Content {
                role: Some("user".to_string()),
                parts: vec![Part {
                    text: user_prompt.to_string(),
                }],
            }],
        };

        let response: GenerateContentResponse = self
            .client
            .post(&url)
            // Send the key in a header, not in the URL: reqwest includes the
            // URL in its error messages, which would print the key.
            .header("x-goog-api-key", &self.api_key)
            .json(&request_body)
            .send()?
            .error_for_status()?
            .json()?;

        // Extract the text from the first candidate's content.
        let text = response
            .candidates
            .as_ref()
            .and_then(|candidates| candidates.first())
            .and_then(|candidate| candidate.content.as_ref())
            .and_then(|content| content.parts.first())
            .map(|part| part.text.clone());

        text.ok_or_else(|| {
            KbnError::NoContent("Gemini API response contained no candidate text".into())
        })
    }
}
```

Two details in `chat_completion` are worth noticing. First, the API key travels in the `x-goog-api-key` HTTP header rather than as a `?key=...` parameter in the URL. Both work with the Gemini API, but `reqwest` includes the request URL in its error messages, so a key in the URL would be printed to the terminal (and possibly to logs) the first time a request failed. Keep secrets out of URLs. Second, `.error_for_status()?` turns an HTTP error status (for example 400 for a bad request or 403 for an invalid key) into an `Err` before we try to parse the body.

Splitting construction into `new` (which reads the environment) and `with_api_key` (which takes the key as an argument) makes the client testable: unit tests can call `with_api_key("")` to check the missing-key error without modifying the process's environment variables.

The chain assigned to `text` in `chat_completion` uses `Option` operations to navigate from the top-level response down to the text of the first content part. Each `.and_then` continues only if the previous step succeeded; the final `text.ok_or_else(...)` converts the `Option` to a `Result`. The nesting in the Gemini API response (response → candidates → first candidate → content → parts → first part → text) is deep, and this chain handles it without any nesting of `match` or `if let` blocks.


## Tokenizer Utilities

The navigator needs two simple text-processing functions: one to split user input into tokens (for normalizing various separator styles), and one to extract positive numeric tokens from a space-separated number list:

```rust
/// Parse a space/comma/tab-separated string into tokens.
///
/// This is the Rust equivalent of the Common Lisp `tokenize-string` function.
fn tokenize_string(input: &str) -> Vec<&str> {
    input
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extract positive numeric tokens from a user's input string.
///
/// Entity lists shown to the user are 1-based, so `0` is dropped along
/// with non-numeric tokens. This parser does not check the upper bound
/// against the number of entities returned by the model.
fn parse_selection_indices(input: &str) -> Vec<usize> {
    tokenize_string(input)
        .iter()
        .filter_map(|token| token.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect()
}
```

`parse_selection_indices` demonstrates a pattern common in interactive tools: accept a string from the user, extract numeric values, and silently ignore non-numeric tokens. A user who types "1 abc 3" gets indices `[1, 3]` without any error message. `.parse::<usize>().ok()` converts a parse success to `Some(n)` and a parse failure to `None`; `filter_map` keeps only the `Some` values. The function checks only that the numbers are positive. It does not check them against the number of entities returned by the model, so a token such as `999` is passed on to the second prompt.


## The Interactive Pipeline

```rust
/// Print a prompt and read one line from stdin, trimmed.
///
/// Returns `None` at end of input (Ctrl-D, or the end of piped input),
/// which `read_line` signals by reading 0 bytes.
fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    // `print!` doesn't end with a newline, so flush to show the prompt now.
    io::stdout().flush().ok()?;

    let mut buf = String::new();
    match io::stdin().read_line(&mut buf) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(buf.trim().to_string()),
    }
}

/// Main user interface loop for the Knowledge Base Navigator.
///
/// This is the Rust equivalent of the Common Lisp `kbn-ui` function.
/// It runs a two-stage LLM pipeline:
///
/// 1. Entity extraction — ask Gemini to identify entities from user text
/// 2. Deep retrieval — ask Gemini for detailed facts on selected entities
fn kbn_ui() -> Result<(), KbnError> {
    let gemini = GeminiClient::new()?;

    loop {
        println!();
        println!("============= GEMINI KNOWLEDGE BASE NAVIGATOR =============");
        println!();
        let Some(prompt) = prompt_line(
            "Enter entity names separated by space or a descriptive sentence (or type 'quit' to exit):\n> ",
        ) else {
            println!("\nGoodbye!");
            return Ok(()); // end of input
        };

        if prompt.eq_ignore_ascii_case("quit") || prompt.eq_ignore_ascii_case("q") {
            println!("Goodbye!");
            return Ok(());
        }

        if prompt.is_empty() {
            continue;
        }

        // --- Stage 1: Entity Extraction ---
        println!();
        println!("[Extracting entities using Gemini 2.5 Flash...]");

        let extract_prompt = format!(
            "Analyze the following user text: \"{prompt}\".\n\
             Identify potential encyclopedic entities (people, companies, countries, \
             cities, products, concepts, etc.) mentioned.\n\
             Categorize them if necessary. Return them as a neatly formatted numbered \
             list (1., 2., 3., etc.) with a short 1-sentence description for each.\n\
             DO NOT return any other conversational text, ONLY the numbered list so \
             the user can see their options."
        );

        let entity_list_text = match gemini.chat_completion(&extract_prompt) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("\n[Error getting entity list from Gemini: {e}. Please try again.]");
                continue;
            }
        };

        println!();
        println!("--- IDENTIFIED ENTITIES ---");
        println!("{entity_list_text}");
        println!("---------------------------");

        // --- Stage 2: User Selection & Deep Retrieval ---
        let Some(selection_line) = prompt_line(
            "\nEnter the numbers of the entities you want detailed information for (space separated):\n> ",
        ) else {
            println!("\nGoodbye!");
            return Ok(()); // end of input
        };
        let indices = parse_selection_indices(&selection_line);

        if indices.is_empty() {
            println!("\n[No valid selections made. Skipping to next prompt.]");
            continue;
        }

        println!("\n[Fetching detailed facts and relationships for selected entities...]");

        let indices_str: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
        let indices_joined = indices_str.join(", ");

        let detail_prompt = format!(
            "Review this numbered list of entities:\n{entity_list_text}\n\n\
             The user has specifically selected the following entity numbers from the \
             list: {indices_joined}.\n\
             Task 1: For each selected entity, generate detailed, factual, encyclopedic \
             information (like birth place, description, and relationships for people; \
             industry, net income, description, relationships for companies; and similar \
             DBpedia-level details for countries, cities, or products).\n\
             Task 2: Evaluate ALL the selected entities collectively and explicitly \
             summarize any known relationships, associations, or historical connections \
             among them.\n\
             Format the output carefully with clean section headers and bullet points."
        );

        match gemini.chat_completion(&detail_prompt) {
            Ok(details_text) => {
                println!();
                println!("{details_text}");
            }
            Err(e) => {
                eprintln!("\n[Error getting detailed information from Gemini: {e}]");
            }
        }
    }
}
```

`prompt_line` returns `Option<String>`: `Some(line)` normally, and `None` at end of input. When stdin is closed (the user presses Ctrl-D, or input was piped from a file that has run out), `read_line` reads 0 bytes and returns `Ok(0)`. A naive loop that treated that as an empty line would `continue` forever, printing the banner in an endless loop. The `let Some(prompt) = prompt_line(...) else { ... };` syntax (*let-else*) handles this neatly: if the pattern doesn't match, the `else` block runs and must leave the function or loop, here by returning `Ok(())`.

The Stage 1 prompt is carefully engineered. The instruction "DO NOT return any other conversational text, ONLY the numbered list" is essential — without it, Gemini might add preamble like "Certainly! Here are the entities I found..." which would confuse the display and make the numbered list harder to parse. This is prompt engineering: telling the model not just what to produce, but what to withhold.

The Stage 2 prompt pastes the entity list from Stage 1 directly into the second prompt. This is a simple form of **prompt chaining** — the output of one LLM call becomes part of the input to the next. The second prompt tells Gemini which entity numbers the user selected and asks for both individual details and relationship analysis, producing a response that is more useful than either would be alone.


## Running the Navigator

```bash
export GOOGLE_API_KEY="your-api-key-here"
cargo run -p knowledge-base-navigator
```

An abridged session might look like this:

```text
============= GEMINI KNOWLEDGE BASE NAVIGATOR =============

Enter entity names separated by space or a descriptive sentence (or type 'quit' to exit):
> Einstein Bohr quantum mechanics

[Extracting entities using Gemini 2.5 Flash...]

--- IDENTIFIED ENTITIES ---
1. Albert Einstein — German-born theoretical physicist who developed the theory of
   general relativity and made foundational contributions to quantum mechanics.
2. Niels Bohr — Danish physicist who made foundational contributions to understanding
   atomic structure and quantum mechanics.
3. Quantum mechanics — Branch of physics describing nature at atomic and subatomic scales.
---------------------------

Enter the numbers of the entities you want detailed information for (space separated):
> 1 2

[Fetching detailed facts and relationships for selected entities...]

Albert Einstein (1879–1955):
- Born in Ulm, Germany
- Nobel Prize in Physics, 1921 (photoelectric effect)
- ...

Niels Bohr (1885–1962):
- Born in Copenhagen, Denmark
- Nobel Prize in Physics, 1922 (atomic model)
- ...

Relationships:
Einstein and Bohr were central figures in the famous Einstein-Bohr debates
about the interpretation of quantum mechanics. Einstein, a critic of the
Copenhagen Interpretation, and Bohr, its champion, engaged in a decades-long
intellectual debate that shaped modern physics...
```

## Wrap-up

The knowledge base navigator demonstrates three ideas that matter for production AI systems.

First, **prompt engineering is software engineering**. The specific wording of the extraction prompt — requiring a numbered list, forbidding conversational preamble — is not decoration; it is logic. A poorly worded prompt produces unstructured output that breaks the Stage 2 pipeline. Good prompts are deterministic enough to build code around.

Second, **multi-stage LLM pipelines compound capability**. Neither stage alone is as useful as both together. Stage 1 translates messy human input into a clean, structured list. Stage 2 uses that structure to produce focused, detailed output. The two-stage architecture also lets you add a verification step between stages — run the identified entities through a SPARQL query to confirm they exist in DBpedia, then pass only the verified entities to Stage 2.

Third, **typed error handling scales with complexity**. The `KbnError` enum, with its specific `MissingApiKey` variant, is the difference between "the program crashed" and "export GOOGLE_API_KEY first." As systems grow more complex, this specificity becomes increasingly valuable.

The next chapter takes us in a different direction entirely: rather than calling external APIs, we build a graphical user interface using macOS's native WebKit engine — showing how Rust's FFI capabilities let you reach beyond the standard library and into the platform itself.
