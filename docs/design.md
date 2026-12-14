# Shortlist design notes

Plain-language reasons for the main decisions. Each entry is updated in the same commit as the change it explains.

## Getting the data (`data/download.py`)

**Verify before trusting.** MovieLens 32M is a few hundred megabytes. A cut-off download can still unzip partway and produce a quietly smaller dataset, which would skew every number downstream. So the archive streams to a `.part` file while its MD5 is computed, and it is only renamed into place once the hash matches. A mismatch deletes the partial file and stops.

**Where the expected hash comes from.** GroupLens serves an `.md5` file beside each archive, so by default the script reads it from there. A hash passed with `--md5` overrides that, for pinning a known-good value. MD5 is fine here: the goal is catching corruption, not defending against a forged file.

**Idempotent reruns.** If the archive is already on disk and its hash matches, nothing is downloaded. The one-command rebuild planned for the last milestone can then call this step every time at no cost.

**Safe unzip.** Each archive entry is checked to stay inside the output folder before it is written, so a malformed archive can't write elsewhere on disk.

**Tests stay offline.** The tests build a tiny MovieLens-shaped zip and serve it over a `file://` URL, which exercises the same streaming and hashing code without a network or the real 32M download.
