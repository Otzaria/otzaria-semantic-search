# For everyone working on this repository

The requirements in [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) are binding for every
change to vector search, its index, its updates and its builds — for people and for AI
agents alike. Read them before designing anything there. Among them: semantic search
depends on `seforim.db` alone, never on the lexical search (requirement 8), and installing
the retrain update on a device uses at most a few hundred MB of memory — the real peak
resident set, mapped file pages counted — without straining the device in any other way
(requirement 9).

Conventions:

- Commit under the repository's configured git identity (`git config user.name` /
  `user.email`); never override it on the command line, and add no co-author or tool
  trailers.
- Keep comments short; delete them where the code speaks for itself.
- Before pushing, run what CI runs for the configurations you touched (`cargo fmt
  --check`, clippy with `-D warnings`, the tests, and `pytest tools/ivf` for the IVF
  tools); see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
