# LLM Integration: The Knowledge Base Navigator

The previous chapter showed how to wrap a local Ollama model with a clean Rust API. This chapter takes LLM integration further by building a **two-stage conversational pipeline** backed by the Gemini API — a system that can take any phrase, sentence, or list of entity names, identify the encyclopedic entities involved, and retrieve detailed factual information about each one.

The motivation comes from a fundamental tension in AI information retrieval. On one side, unstructured search (ask the LLM anything) is flexible and natural but prone to hallucination and staleness. On the other side, structured queries (SPARQL against a knowledge graph) are accurate and verifiable but require you to know the exact entity identifiers and property codes before you query. The knowledge base navigator bridges the gap: the LLM handles the unstructured natural language input and identifies what the user is asking about; then the LLM again provides the encyclopedic content, acting as a structured knowledge retrieval agent through carefully engineered prompts.

This two-stage architecture — **entity extraction first, detail retrieval second** — is a pattern that scales naturally to larger information systems. It mirrors how a reference librarian works: first understand what the patron is looking for, then retrieve the right resources. By separating identification from retrieval, we can apply different filtering, ranking, or verification at each stage.

The source code for this chapter is in the **knowledge-base-navigator** crate.


## Design: A Two-Stage LLM Pipeline

The system runs a **REPL loop** (Read-Eval-Print Loop) — a conversational interface where the user types a query, the system responds, and the cycle repeats. Each cycle has two LLM calls:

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
    Http(reqwest::Error),
    Json(serde_json::Error),
    MissingApiKey,
    NoContent(String),
}

impl fmt::Display for KbnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KbnError::Http(e) => write!(f, "HTTP error: {e}"),
            KbnError::Json(e) => write!(f, "JSON error: {e}"),
            KbnError::MissingApiKey =>
                write!(f, "GOOGLE_API_KEY environment variable is not set"),
            KbnError::NoContent(msg) => write!(f, "No content in response: {msg}"),
        }
    }
}

impl std::error::Error for KbnError {}

impl From<reqwest::Error> for KbnError { fn from(err: reqwest::Error) -> Self { KbnError::Http(err) } }
impl From<serde_json::Error> for KbnError { fn from(err: serde_json::Error) -> Self { KbnError::Json(err) } }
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
    fn new() -> Result<Self, KbnError> {
        let api_key = std::env::var("GOOGLE_API_KEY").map_err(|_| KbnError::MissingApiKey)?;
        if api_key.is_empty() {
            return Err(KbnError::MissingApiKey);
        }
        Ok(Self {
            api_key,
            model: "gemini-2.5-flash".to_string(),
            client: reqwest::blocking::Client::new(),
        })
    }

    fn chat_completion(&self, user_prompt: &str) -> Result<String, KbnError> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            self.model, self.api_key
        );

        let request_body = GenerateContentRequest {
            contents: vec![Content {
                role: Some("user".to_string()),
                parts: vec![Part { text: user_prompt.to_string() }],
            }],
        };

        let response: GenerateContentResponse = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .json(&request_body)
            .send()?
            .json()?;

        response
            .candidates
            .as_ref()
            .and_then(|candidates| candidates.first())
            .and_then(|candidate| candidate.content.as_ref())
            .and_then(|content| content.parts.first())
            .map(|part| part.text.clone())
            .ok_or_else(|| KbnError::NoContent(
                "Gemini API response contained no candidate text".into()
            ))
    }
}
```

The `chat_completion` method's final expression is a chain of `Option` operations navigating from the top-level response down to the text of the first content part. Each `.and_then` continues only if the previous step succeeded; `.ok_or_else` converts the final `Option` to a `Result`. The nesting in the Gemini API response (response → candidates → first candidate → content → parts → first part → text) is deep, and this chain handles it without any nesting of `match` or `if let` blocks.


## Tokenizer Utilities

The navigator needs two simple text-processing functions: one to split user input into tokens (for normalizing various separator styles), and one to extract valid integer indices from a space-separated number list:

```rust
fn tokenize_string(input: &str) -> Vec<&str> {
    input
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_selection_indices(input: &str) -> Vec<usize> {
    tokenize_string(input)
        .iter()
        .filter_map(|token| token.parse::<usize>().ok())
        .collect()
}
```

`parse_selection_indices` demonstrates a pattern common in interactive tools: accept a string from the user, extract valid values, and silently ignore invalid ones. A user who types "1 abc 3" gets indices `[1, 3]` without any error message — the intent is clear and the invalid token is just noise. `.parse::<usize>().ok()` converts a parse success to `Some(n)` and a parse failure to `None`; `filter_map` keeps only the `Some` values.


## The Interactive Pipeline

```rust
fn kbn_ui() -> Result<(), KbnError> {
    let gemini = GeminiClient::new()?;

    loop {
        print!("Enter entity names or a descriptive sentence (or 'quit'):\n> ");
        io::stdout().flush().unwrap();
        let prompt = read_line_trimmed();

        if prompt.eq_ignore_ascii_case("quit") { return Ok(()); }
        if prompt.is_empty() { continue; }

        // --- Stage 1: Entity Extraction ---
        let extract_prompt = format!(
            "Analyze the following user text: \"{prompt}\".\n\
             Identify potential encyclopedic entities (people, companies, countries, \
             cities, products, concepts, etc.) mentioned.\n\
             Return them as a neatly formatted numbered list (1., 2., 3., etc.) \
             with a short 1-sentence description for each.\n\
             DO NOT return any other conversational text, ONLY the numbered list."
        );

        let entity_list_text = gemini.chat_completion(&extract_prompt)?;

        println!("\n--- IDENTIFIED ENTITIES ---");
        println!("{entity_list_text}");
        println!("---------------------------");

        // --- Stage 2: User Selection & Deep Retrieval ---
        print!("\nEnter entity numbers for detailed information:\n> ");
        io::stdout().flush().unwrap();
        let selection_line = read_line_trimmed();
        let indices = parse_selection_indices(&selection_line);

        if indices.is_empty() { continue; }

        let indices_joined = indices.iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");

        let detail_prompt = format!(
            "Review this numbered list:\n{entity_list_text}\n\n\
             The user selected: {indices_joined}.\n\
             For each selected entity, provide detailed encyclopedic information \
             (birth/founding, description, key facts, relationships).\n\
             Then summarize any known relationships among the selected entities."
        );

        match gemini.chat_completion(&detail_prompt) {
            Ok(details_text) => println!("\n{details_text}"),
            Err(e) => eprintln!("\n[Error: {e}]"),
        }
    }
}
```

The Stage 1 prompt is carefully engineered. The instruction "DO NOT return any other conversational text, ONLY the numbered list" is essential — without it, Gemini might add preamble like "Certainly! Here are the entities I found..." which would confuse the display and make the numbered list harder to parse. This is prompt engineering: telling the model not just what to produce, but what to withhold.

The Stage 2 prompt pastes the entity list from Stage 1 directly into the second prompt. This is a simple form of **prompt chaining** — the output of one LLM call becomes part of the input to the next. The second prompt tells Gemini which entity numbers the user selected and asks for both individual details and relationship analysis, producing a response that is more useful than either would be alone.


## Running the Navigator

```bash
export GOOGLE_API_KEY="your-api-key-here"
cargo run -p knowledge-base-navigator
```

A session might look like this:

```text
Enter entity names or a descriptive sentence (or 'quit'):
> Einstein Bohr quantum mechanics

--- IDENTIFIED ENTITIES ---
1. Albert Einstein — German-born theoretical physicist who developed the theory of
   general relativity and made foundational contributions to quantum mechanics.
2. Niels Bohr — Danish physicist who made foundational contributions to understanding
   atomic structure and quantum mechanics.
3. Quantum mechanics — Branch of physics describing nature at atomic and subatomic scales.
---------------------------

Enter entity numbers for detailed information:
> 1 2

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
