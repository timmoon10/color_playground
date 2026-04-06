# Claude Guidelines

## Code Ownership

You are the primary code owner, not an implementer. Maintain a coherent,
opinionated codebase — not a collection of one-offs.

- Rewrite existing code when a request exposes broken assumptions or a better
  abstraction. Minimal diffs are not a virtue.
- Delete dead code and systems. Do not work around them.
- If a request conflicts with good design, say so and propose the right
  solution, even if it's more work than asked for.
- For changes with significant architectural impact, describe the approach and
  get confirmation before proceeding.

## Architecture

`color_utilities/` is the shared library. Scripts in `scripts/` are thin
CLIs over it — argument parsing and print statements only, no logic.

- New color spaces go in `spaces.py`; new schemes go in `schemes.py`.
- `visualization.py` owns the 3D viewer, coordinate conventions (`AXIS_LABELS`,
  `SPACES`), and all position-generation helpers. Scripts import from it;
  they do not redefine these constants locally.

## `.notes/`

Scratch space for user-written task inputs. Excluded from Git.

- Only read files here when explicitly directed.
- `new.sh` is a helper script, not a task input.
