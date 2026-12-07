# Contributing

## Bug reports

Include:

* Mac model and macOS version
* picoforge commit
* model file and its SHA-256
* the exact command and the full error message

Remove API keys and private conversation text from logs before sharing them.

## Pull requests

Open an issue before starting a large change or adding a model.

1. Keep the change focused. State what it does and why.
2. Add or update tests when behavior changes.
3. Run `make test-all` and report failed or skipped tests.
4. For a numerical change, compare with the reference and report the differences
   ([Testing](docs/TESTING.md)).
5. For a performance change, include measurements before and after, made with the
   [benchmark protocol](docs/BENCHMARKS.md), and commit the raw data under `bench/`.
6. A change to stored weights or their precision is a model change: measure it against the original
   and keep it opt-in.

Do not commit model weights.

## Conventions

* C11, Metal Shading Language, Objective-C only where Metal requires it. No new dependency in the
  engine.
* Model dimensions come from the GGUF metadata, never from constants in the code.
* Small commits with imperative subjects.
* Use the terms of the [Glossary](docs/GLOSSARY.md) in documentation.
