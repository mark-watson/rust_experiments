# Knowledge Base Navigator (Rust / Gemini Edition)

Ported from the Common Lisp implementation in [`loving-common-lisp`](https://github.com/mark-watson/loving-common-lisp).

An AI-powered text interface that extracts, disambiguates, and retrieves encyclopedic data on entities from natural language input.

## Program Design

The system follows a two-stage LLM pipeline powered by the **Gemini 2.5 Flash** model:

1. **Entity Extraction & Disambiguation** — The user provides a sentence or a list of words. The system sends this text to the Gemini API, instructing it to identify potential encyclopedic entities (people, companies, countries, cities, concepts) and return them as a numbered list with short descriptive summaries.

2. **Deep Retrieval & Relationship Mapping** — The user types the numeric indices of the entities they wish to learn more about. The system sends a second prompt to Gemini, feeding it the user's specific selections. It asks for detailed, factual information on each entity (e.g., birthplaces, financial data, industries) and explicitly requests an analysis of the relationships and associations among all selected entities.

## Rust Concepts Covered

- **`std::env`**: Reading the `GOOGLE_API_KEY` environment variable
- **`reqwest::blocking`**: Synchronous HTTP POST to the Gemini REST API
- **`serde` derive**: Strongly-typed request/response structs for JSON
- **`Result` chains**: Propagating errors with `?`
- **Interactive I/O**: `std::io::stdin().read_line()` for the REPL loop
- **String parsing**: Tokenizing user input and filtering valid indices
- **Custom error types**: `KbnError` enum with `Display` and `From` implementations

## Requirements

- A valid Google Gemini API key in the `GOOGLE_API_KEY` environment variable:

```bash
export GOOGLE_API_KEY="your_actual_api_key_here"
```

## Building & Running

From the workspace root:

```bash
cargo build -p knowledge-base-navigator
cargo run -p knowledge-base-navigator
```

Or from this directory:

```bash
cargo run
```

## Example Session

```text
============= GEMINI KNOWLEDGE BASE NAVIGATOR =============

Enter entity names separated by space or a descriptive sentence (or type 'quit' to exit):
> Bill Gates and Microsoft

[Extracting entities using Gemini 2.5 Flash...]

--- IDENTIFIED ENTITIES ---
1. Bill Gates: An American business magnate, software developer, and philanthropist who co-founded Microsoft Corporation.
2. Microsoft: A multinational technology corporation that develops, manufactures, and licenses computer software, consumer electronics, and personal computers.
---------------------------

Enter the numbers of the entities you want detailed information for (space separated):
> 1 2

[Fetching detailed facts and relationships for selected entities...]
```

The system will retrieve detailed attributes about each entity, followed by a dynamically generated factual summary of how they relate to each other.

## Running Tests

```bash
cargo test -p knowledge-base-navigator
```
