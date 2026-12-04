# Contributing to ChromaKit

ChromaKit is maintained by Caleb Coatney (NLR). Lab colleagues and their coding agents contribute
through pull requests. This page is the agreement on how changes get in and how releases go out.

## How a change gets in

1. **Start from an up-to-date `main`.** Contributors without write access work from a fork; sync
   it first (GitHub's **Sync fork** button, or `git pull upstream main`).
2. **Make a branch for one change.** Name it for what it does: `fix/batch-detector-list`,
   `feat/front-back-detectors`, `docs/install-windows`. One bug fix or one feature per branch keeps
   the review small.
3. **Commit as you go**, with messages that say what changed and why:
   `fix(batch): offer each detector row its own instrument's channels`.
4. **Run the tests** before opening the pull request:

   ```bash
   pip install pytest pytest-qt httpx -r api/requirements.txt   # once
   pytest tests -q
   ```

   Add or update a test for any change to `logic/` or `api/`. The same tests run on Windows for
   every pull request; a red check means the pull request isn't ready.
5. **Open a pull request against `main`** and fill in the template: what changed, whether results
   can change, and how you tested it (which data, which OS).
6. **Review.** Every pull request gets a review before it merges, Caleb's own included. A coding
   agent does the first read; Caleb reads its findings and the description, then merges or asks
   for changes. Answer review comments by pushing more commits to the same branch.
7. **Merge.** Caleb merges. The branch is deleted afterwards; start the next change from a fresh
   `main`.

`main` always works: anyone can install it at any time, and every release is cut from it.

## Changes that can move results

Peak detection, baselines, integration, quantitation, response factors, MS search scoring and
export layouts all change the numbers people report. A pull request touching any of these says so
in its description, names the data it was checked on, and shows a before/after for at least one
real run. Changes to the `.chromethod` format or to export columns also say what happens to
existing methods and macros that read the exports.

## Versions and releases

Versions follow `MAJOR.MINOR.PATCH`, defined by what happens to a user's results:

| Bump | Meaning |
|---|---|
| Patch (0.2.**7**) | The same data and method give the same results. |
| Minor (0.**3**.0) | New features, or any change that can move results, fixes included. |
| Major (**1**.0.0) | Old methods won't open, or the API breaks. |

The version lives in one place, `chromakit_version.py`. A release is a tag on `main` (`v0.2.7`),
made when Caleb decides one is ready. The release notes in `packaging/windows/RELEASE_NOTES.md`
start each version with a **Results** line: "Results: no change", or what moves and for whom.

## Coding agents

Agents (Copilot, Claude Code) follow this page like anyone else: point yours at it when you start
a change. Ask the agent to run the tests and to write the pull request description; read it
before you submit.

## Questions

Ask Caleb on Teams, or open an issue.
