#!/usr/bin/env python3
"""pr_summary.py — the evidence-backed summary of a pull request (fidfab-pr-summary runs it).

Five jobs, each a command, so that only one of them needs a model:

  collect   facts about the change, from git and from GitHub's checks: the base and the head
            compared, the files, hunks and symbols that differ, the run's review records, the
            checks of the head, and what the repository's evidence producers measured
            (.fidfab-evidence.toml, only when the run approved them). Writes facts.json.
  (explain) a model reads facts.json and the diff and writes summary.json: prose, a diagram
            as nodes and edges, a code tour, a verification table, each tied to the ids of
            facts. Not in this file: components/prompts/pr-summary.md.
  check     summary.json against its schema (pr-summary.schema.json) and against the facts:
            every id cited exists, every path and line is in the commit named, every status
            is what its evidence says. --route prints a routing directive for the graph,
            --fallback writes a summary from the facts alone.
  render    Markdown for the pull request's description, a full Markdown report and a
            self-contained HTML report, the same for the same input.
  publish   the HTML report as the pull request artifact `change-summary`, tied to the head
            GitHub has, once that head has the tree the facts describe; and the section of
            the description between two markers, whatever else the description holds.

  plan      for the graph: is a summary to be written (generate), only bound again to a head
            that moved without a change to the code (rebind), or nothing (off).
  settle    publish without a stage: bind again where the code is the same, mark the
            description out of date where it is not. For the steward's wait and the
            run_complete hook; never fails and prints no brace, and writes the description
            for nothing the checks' progress alone changes (beside_checks).
  dry-run   collect, check and render into a directory, with no request to GitHub.
  schema    print the schema of summary.json.

All of it reads commits, never the work tree, and writes .fidfab/summary/ at the top of the
checkout (--dir) alone.
docs/pr-summary.md describes the formats, the limits and what is not checked.
"""
import argparse
import base64
import hashlib
import html
import io
import json
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
import zlib
from datetime import datetime, timezone

try:
    import tomllib
except ModuleNotFoundError:  # Python before 3.11: evidence producers are reported unavailable
    tomllib = None

VERSION = "1"
SUMMARY_SCHEMA = "fidfab.pr-summary/1"
FACTS_SCHEMA = "fidfab.pr-facts/1"
STATE_SCHEMA = "fidfab.pr-summary-state/1"
ARTIFACT = "change-summary"
ARTIFACT_MARKDOWN = "change-summary-markdown"  # an artifact's type cannot change: the fallback has its own name
START = "<!-- fidfab:pr-summary:start -->"
END = "<!-- fidfab:pr-summary:end -->"
EVIDENCE_FILE = ".fidfab-evidence.toml"
HERE = os.path.dirname(os.path.realpath(__file__))
SCHEMA_FILE = os.path.join(HERE, "pr-summary.schema.json")

# Bounds on what is collected, rendered and run. docs/pr-summary.md lists them.
MAX_FILES = 200           # files listed in facts.json; the rest are counted
MAX_HUNKS = 40            # hunks listed per file
MAX_SYMBOLS = 20          # symbols listed per file
MAX_COMMITS = 50
MAX_DIFF_LINES = 400_000  # lines of `git diff -U0` read for hunks and symbols
MAX_RECORDS = 40
MAX_CHECKS = 60
LARGE_FILES = 60          # a change beyond either is "large": the summary covers its main thread
LARGE_LINES = 3000
MAX_SUMMARY_BYTES = 64 * 1024
MAX_HTML_BYTES = 900 * 1024
MAX_DESCRIPTION = 6000    # characters of the section in the description
MAX_BODY = 65000          # GitHub holds 65536 characters of a description; a margin for how it counts them
MAX_SPAN = 120            # lines a tour step may point at
MAX_EXCERPT = 30          # lines of a tour step shown
MAX_PRODUCERS = 8
MAX_METRICS = 40
MAX_SAMPLES = 1000
MAX_MAGNITUDE = 1e300     # the largest number a metric may give, whose differences a float still holds
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 256 * 1024   # the images stay in the summary's directory, which fidfab-state
MAX_IMAGES_BYTES = 1024 * 1024  # saves to origin with every checkpoint: small ones only
MAX_EVIDENCE_JSON = 256 * 1024
MAX_PRODUCER_FILE = 16 * 1024 * 1024  # RLIMIT_FSIZE of a producer, its log included
DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 900
MAX_EVIDENCE_SECONDS = 1800  # all producers of one collection together, their checkouts included
ATTEMPTS = 2              # times the model may write the summary before the facts alone are used
RETRIES = 3               # requests for the artifact: a 5xx, a rate limit or no answer is tried again
MAX_WAIT = 120            # seconds waited for one retry; a longer delay counts as a refusal

STATUSES = ("passed", "failed", "skipped", "unavailable", "unknown", "stale")
MARK = {"added": "+", "changed": "~", "removed": "-", "context": "="}
FILE_KIND = {"added": "added", "modified": "changed", "deleted": "removed", "renamed": "changed",
             "copied": "added", "type-changed": "changed"}
BASIS = {"observed": "Observed", "interpretation": "Interpretation", "unverified": "Unverified"}


class Fail(Exception):
    """What ends a command with a message and exit status 1."""


# --------------------------------------------------------------------------------------------
# Processes, git, files
# --------------------------------------------------------------------------------------------

def run(cmd, cwd=None, env=None, timeout=None):
    """The command's output as text. Decoded here, not with text=True, whose universal newlines
    take a lone carriage return in a file for the end of a line, where git sees none. A command
    with a `timeout` runs in a process group of its own, which is killed whole when the time is
    up: what it started (a smudge filter of git's, say) does not run on past it."""
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=timeout is not None)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", "%s: not installed" % cmd[0])
    except OSError as error:  # an argument longer than the kernel takes (E2BIG), say: a failed command
        return subprocess.CompletedProcess(cmd, 126, "", "%s: could not be started (%s)" % (cmd[0], error.strerror or "error"))
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException as error:  # the time is up, or settle's alarm or an interrupt came first
        try:
            (os.killpg if timeout is not None else os.kill)(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()  # not communicate(): a process that left the group could hold the pipes open
        proc.stdout.close()
        proc.stderr.close()
        if not isinstance(error, subprocess.TimeoutExpired):
            raise
        return subprocess.CompletedProcess(cmd, 124, "", "%s: no answer in %s s" % (cmd[0], timeout))
    return subprocess.CompletedProcess(cmd, proc.returncode, out.decode("utf-8", "replace"),
                                       err.decode("utf-8", "replace"))


def first_line(text):
    """The first line of what a command said, cleaned (Scrub) and then cut short: a cut first
    could leave a credential the filter no longer sees whole (a URL's password without its
    `@host`)."""
    for line in (text or "").splitlines():
        if line.strip():
            return Scrub("")(line)[:200]
    return ""


def git_try(*args):
    """git's output, or None where it fails."""
    p = run(["git", "-c", "core.quotepath=off", *args])
    return None if p.returncode else p.stdout


def git(*args):
    p = run(["git", "-c", "core.quotepath=off", *args])
    if p.returncode:
        raise Fail("git %s: %s" % (" ".join(args[:2]), first_line(p.stderr) or "failed"))
    return p.stdout


def commit_of(name):
    out = git_try("rev-parse", "--verify", "--quiet", "%s^{commit}" % name)
    return out.strip() if out else None


def tree_of(sha):
    out = git_try("rev-parse", "--verify", "--quiet", "%s^{tree}" % sha)
    return out.strip() if out else None


def settled(sha):
    """The newest commit at or below sha that changed the tree: Fabro's empty checkpoints, which
    come with every stage and go with the trim, are passed over."""
    for _ in range(10000):
        parents = (git_try("rev-list", "--parents", "-n", "1", sha) or "").split()[1:]
        if len(parents) != 1 or tree_of(parents[0]) != tree_of(sha):
            break
        sha = parents[0]
    return sha


def present(sha, path):
    """Whether the commit has a file at that path, asked of git without reading the file."""
    return (git_try("cat-file", "-t", "%s:%s" % (sha, path)) or "").strip() == "blob"


def blob(sha, path):
    """The file's text in that commit, or None where it has no such file."""
    if not present(sha, path):
        return None
    return git_try("show", "%s:%s" % (sha, path))


def binary_blob(sha, path):
    """Whether the file's first 8000 bytes hold a NUL, as git tells a binary file: read without
    the rest, which may be a large image."""
    proc = subprocess.Popen(["git", "cat-file", "blob", "%s:%s" % (sha, path)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        return b"\0" in proc.stdout.read(8000)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def line_count(text):
    return text.count("\n") + (0 if text.endswith("\n") or not text else 1)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def now():
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    when = datetime.fromtimestamp(int(epoch), timezone.utc) if (epoch or "").isdigit() else datetime.now(timezone.utc)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def moment(text):
    """A time as GitHub and now() write it, or None: none given, or Go's zero time, which gh
    prints for a run that has not started or not ended."""
    try:
        when = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when.replace(tzinfo=when.tzinfo or timezone.utc) if when.year > 1970 else None


class Store:
    """The directory the commands share: facts.json, summary.json, state.json and the reports."""

    def __init__(self, path):
        self.dir = path

    def path(self, name):
        return os.path.join(self.dir, name)

    def prepare(self):
        """Makes the directory, or takes one this helper made (its state.json says so): collect
        and render replace and remove files in it by name, so a directory that holds anything
        else, a checkout's say, is refused before a file of it is touched."""
        # .fidfab/ is the run's state, never the repository's: out of git before anything is
        # written there, as fidfab-state does, so that no checkpoint takes it.
        top = os.path.normpath(self.dir).split(os.sep)[0]
        exclude = (git_try("rev-parse", "--git-path", "info/exclude") or "").strip()
        if top == ".fidfab" and exclude:
            try:
                have = open(exclude, encoding="utf-8").read().splitlines() if os.path.exists(exclude) else []
                if ".fidfab/" not in have:
                    os.makedirs(os.path.dirname(exclude), exist_ok=True)
                    with open(exclude, "a", encoding="utf-8") as f:
                        f.write(".fidfab/\n")
            except OSError:
                pass
        if not os.path.isdir(self.dir):
            if os.path.lexists(self.dir):
                raise Fail("%s is not a directory" % self.dir)
            os.makedirs(self.dir)
        elif os.listdir(self.dir) and self.state().get("schema") != STATE_SCHEMA:
            raise Fail("%s holds files this helper did not write (it has no state.json of its own); "
                       "name a new or an empty directory with --dir" % self.dir)
        if not os.path.exists(self.path("state.json")):
            self.save_state({"schema": STATE_SCHEMA})

    def state(self):
        value = read_json(self.path("state.json"))
        return value if isinstance(value, dict) else {}

    def save_state(self, state):
        write_json(self.path("state.json"), state)


# --------------------------------------------------------------------------------------------
# Text that is not ours: cleaned once, then escaped for where it goes
# --------------------------------------------------------------------------------------------

CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]")
SURROGATE = re.compile("[\ud800-\udfff]")  # what JSON's escapes give and UTF-8 cannot hold
# The password of a URL (scheme://user:password@host), not a placeholder for one (that word, a
# variable, <it>); `keep` is what stays of the match. The `@` after it is the pattern's to add.
URL_PASSWORD = (r"(?P<keep>\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@\[\]]+:)"
                r"(?![$<{]|(?i:pass(?:word)?|passwd|pwd|secret|token)@)[^\s/@\[\]]+")
SECRETS = [re.compile(p) for p in (
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"sk-ant-[A-Za-z0-9_-]{20,}",
    r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{32,}",
    r"AKIA[0-9A-Z]{16}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    # a private key's block whole where the text holds it (prose, its lines joined), else from
    # its first line to the end of the text (a line of code: Report.excerpt takes the rest)
    r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----|.*)",
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}",
    URL_PASSWORD + r"(?=@)",
    # NAME_TOKEN = value, where the value reads like a credential: 16 characters with a letter and
    # a digit, the whole of what follows the name up to a space or a mark that ends it (a quote,
    # a comma, a semicolon, a bracket), not 16 letters (an identifier) at its end
    r"(?i)(?P<keep>(?:token|secret|passw(?:or)?d|api_?key|credential)[A-Za-z0-9_]*[\"']?\s*[=:]\s*[\"']?)"
    r"(?=[A-Za-z0-9+/=_.-]*[0-9])(?=[A-Za-z0-9+/=_.-]*[A-Za-z])[A-Za-z0-9+/=_.-]{16,}(?![A-Za-z0-9+/=_.-])(?<![a-z]{16})",
)]
# Where Scrub.line cut a line inside a password whose `@` lies after the cut: the cut is its end.
URL_PASSWORD_CUT = re.compile(URL_PASSWORD + r"\Z")
REST_TO_AT = re.compile(r"[^\s/@\[\]]*@")
# A private key's block in a file, its lines between the markers included; one without its end
# marker runs to the end of the file.
KEY_BLOCK = re.compile(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)")
PATH_START = r"(?<![\w./~-])"            # a path of this machine starts here, not inside another's
PATH_END = r"(?=/|$|[\s\"':,;)\]]|\.(?:\s|$))"  # and its last name ends here
REDACTED = "[redacted]"
MAX_CLEANED = 4000  # characters of a line or a paragraph the filter reads (Scrub.line)


class Scrub:
    """Cleans text from the repository, the model and the producers before it is published:
    no control or direction characters, no string that looks like a credential, no path of
    this machine. `count` is the number of credentials taken out."""

    def __init__(self, root):
        self.count = 0
        self.root = root.rstrip("/")
        home = os.path.expanduser("~").rstrip("/")
        self.home = home if home not in ("", "/") else None

    def _secret(self, match):
        self.count += 1
        return (match.groupdict().get("keep") or "") + REDACTED

    def line(self, text, code=False):
        """One line, its spaces kept: an id, or a line of code. Its paths are the commit's,
        which the pull request shows anyway: they stay as they are. A carriage return, which
        ends a line in Markdown and in HTML though not in git, is a space. What an earlier
        cleaning took out (collect cleans what it keeps) is counted as taken out again, but in
        code, whose words are the repository's.

        Cut at MAX_CLEANED characters first: two of the patterns take time that grows with the
        square of a line's length (`token=` or `a-` repeated: a line of 1 MB would take
        minutes, which no alarm interrupts inside `re`). A report shows 200 of a line of code or
        a subject, and the schema bounds prose at 900, so a credential that starts in what is
        shown starts before the cut. The patterns that end at a credential's last character
        then take it to the cut; the URL's password, which is one only before an `@`, is taken
        to the cut too where the text after the cut runs on to an `@` without a character that
        ends it."""
        text = str(text)
        cut = len(text) > MAX_CLEANED and REST_TO_AT.match(text, MAX_CLEANED)
        text = CONTROL.sub("", text[:MAX_CLEANED].replace("\r", " "))
        if not code:
            self.count += text.count(REDACTED)
        for pattern in SECRETS:
            text = pattern.sub(self._secret, text)
        if cut:
            text = URL_PASSWORD_CUT.sub(self._secret, text)
        return text

    def __call__(self, text):
        """Prose: one paragraph, runs of white space as one space, no path of this machine. Such
        a path is one only where it starts and ends: `app/Users/models.py` and `/workspaces`
        are the repository's words, which stay as they are."""
        text = " ".join(self.line(str(text).replace("\n", " ").replace("\t", " ")).split())
        if self.root:
            text = re.sub(PATH_START + re.escape(self.root) + "/", "", text)
            text = re.sub(PATH_START + re.escape(self.root) + PATH_END, ".", text)
        if self.home:
            text = re.sub(PATH_START + re.escape(self.home) + PATH_END, "~", text)
        return re.sub(PATH_START + r"/(home|Users)/[^/\s\"']+", r"/\1/...", text)


def h(text):
    return html.escape(str(text), quote=True)


MD_SPECIAL = re.compile(r"([\\`*_\[\]#!|~$])")


def md(text):
    """Text for a Markdown paragraph or table cell: nothing in it is markup, a link, a mention
    or a reference to an issue, and it cannot close the section it stands in."""
    s = re.sub(r"[\r\n]", " ", str(text))  # either ends a line, and with it a paragraph or a cell
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = MD_SPECIAL.sub(r"\\\1", s)
    s = s.replace("@", "@\u200b").replace("://", ":\u200b//")
    s = re.sub(r"(?i)\bwww\.", "www\u200b.", s)
    s = re.sub(r"\\#(?=\d)", "\\\\#\u200b", s)
    s = re.sub(r"(?i)\bGH-(?=\d)", "GH-\u200b", s)
    s = re.sub(r"^(\d+)([.)])(?=\s)", r"\1\\\2", s)
    return "\\" + s if s[:1] in ("-", "+") else s


def md_code(text):
    """Text as code: a code span, where nothing is markup. One that a backtick, a pipe (a
    table's cell) or the end of a line (a line feed or a carriage return, which git takes in a
    file's name) would end is an HTML <code>, on one line, inside which Markdown still reads
    links, images and emphasis: there it is escaped as a paragraph is."""
    s = str(text)
    if re.search(r"[`|\r\n]", s) or not s.strip():
        return "<code>%s</code>" % md(s)
    return "`%s`" % s


def number(x):
    return ("%.6g" % x) if isinstance(x, float) else str(x)


# --------------------------------------------------------------------------------------------
# A JSON Schema validator for the keywords pr-summary.schema.json uses
# --------------------------------------------------------------------------------------------

def _is(value, kind):
    return {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        "null": value is None,
    }[kind]


def schema_errors(value, schema, root, at="$"):
    if "$ref" in schema:
        target = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            target = target[part]
        return schema_errors(value, target, root, at)
    if "oneOf" in schema:
        results = [schema_errors(value, s, root, at) for s in schema["oneOf"]]
        if sum(1 for r in results if not r) == 1:
            return []
        for s, r in zip(schema["oneOf"], results):
            if "type" in s and _is(value, s["type"]) and r:
                return r
        return ["%s: is none of the forms allowed here" % at]
    if "const" in schema:
        return [] if value == schema["const"] else ["%s: must be %s" % (at, json.dumps(schema["const"]))]
    if "enum" in schema:
        return [] if value in schema["enum"] else ["%s: must be one of %s" % (at, ", ".join(map(str, schema["enum"])))]
    kind = schema.get("type")
    if kind and not _is(value, kind):
        return ["%s: must be %s %s" % (at, "an" if kind[0] in "aeio" else "a", kind)]
    errors = []
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append("%s: shorter than %d characters" % (at, schema["minLength"]))
        if len(value) > schema.get("maxLength", len(value)):
            errors.append("%s: longer than %d characters" % (at, schema["maxLength"]))
        # ECMA-262's $ is the end of the string, Python's also before a final newline
        if "pattern" in schema and not re.search(re.sub(r"\$$", r"\\Z", schema["pattern"]), value):
            errors.append("%s: does not match %s" % (at, schema["pattern"]))
    elif isinstance(value, bool):
        pass
    elif isinstance(value, (int, float)):
        if value < schema.get("minimum", value):
            errors.append("%s: below %s" % (at, schema["minimum"]))
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append("%s: fewer than %d items" % (at, schema["minItems"]))
        if len(value) > schema.get("maxItems", len(value)):
            errors.append("%s: more than %d items" % (at, schema["maxItems"]))
        for i, item in enumerate(value):
            if "items" in schema:
                errors += schema_errors(item, schema["items"], root, "%s[%d]" % (at, i))
    elif isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append("%s: lacks \"%s\"" % (at, name))
        for name, item in value.items():
            if name in properties:
                errors += schema_errors(item, properties[name], root, "%s.%s" % (at, name))
            elif schema.get("additionalProperties") is False:
                errors.append("%s: has \"%s\", which the schema does not know" % (at, name))
    return errors


# --------------------------------------------------------------------------------------------
# collect: the facts
# --------------------------------------------------------------------------------------------

SYMBOLS = [(re.compile(ext), re.compile(pattern)) for ext, pattern in (
    (r"\.pyi?$", r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)"),
    (r"\.rs$", r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|mod|type)\s+([A-Za-z_]\w*)"),
    (r"\.(?:[cm]?js|jsx|tsx?)$", r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum)\s+([A-Za-z_$][\w$]*)"),
    (r"\.go$", r"^(?:func\s+(?:\([^)]*\)\s*)?|type\s+)([A-Za-z_]\w*)"),
    (r"(?:\.(?:sh|bash)|(?:^|/)fidfab-[a-z-]+)$", r"^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)"),
    (r"\.(?:c|h|cc|cpp|hpp|java|cs|kt|swift)$", r"^\s*(?:class|struct|interface|enum)\s+([A-Za-z_]\w*)"),
    (r"\.(?:md|markdown)$", r"^(#{1,4}\s+\S.*)$"),
    (r"\.toml$", r"^\s*(\[\[?[^\]]+\]\]?)"),
    (r"\.fabro$", r"^\s*([A-Za-z_]\w*)\s*\["),
)]


def repository():
    """Where the repository is, from origin's URL as it is configured; a credential in the URL
    is not read, and a URL that is no host/owner/name gives None (the reports then have no links)."""
    url = (git_try("config", "--get", "remote.origin.url") or "").strip()
    m = re.match(r"^(?:https?://(?:[^@/]*@)?|ssh://(?:[^@/]*@)?|[^@/:]+@)([A-Za-z0-9.-]+)(?::\d+)?[:/]+"
                 r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$", url)
    if not m:
        return None
    host, owner, name = m.groups()
    return {"host": host, "owner": owner, "name": name, "url": "https://%s/%s/%s" % (host, owner, name)}


def run_env(name):
    """A value of .fidfab/run.env, which fidfab-bootstrap writes, where the shell does not have it."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        for line in open(".fidfab/run.env", encoding="utf-8"):
            key, _, value = line.strip().partition("=")
            if key == name:
                return value.strip("'\"")
    except OSError:
        pass
    return ""


def current_branch():
    return (git_try("branch", "--show-current") or "").strip()


def pull_request():
    """The open pull request of the current branch as gh gives it, and why there is none:
    "none" where gh found none, else gh's error."""
    branch = current_branch()
    if not branch:
        return None, "HEAD is detached"
    p = run(["gh", "pr", "view", branch, "--json", "number,url,state,headRefOid,baseRefName,baseRefOid,body,statusCheckRollup"],
            timeout=120)
    if p.returncode:
        return None, "none" if "no pull requests found" in p.stderr else (first_line(p.stderr) or "gh failed")
    try:
        pr = json.loads(p.stdout)
    except ValueError:
        return None, "gh printed no JSON"
    if not isinstance(pr, dict) or not isinstance(pr.get("number"), int) or pr.get("state", "OPEN") != "OPEN":
        return None, "none"
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+/[\w.-]+/[\w.-]+/pull/\d+", str(pr.get("url") or "")):
        pr["url"] = None
    for key in ("headRefOid", "baseRefOid"):
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(pr.get(key) or "")):
            pr[key] = None
    return pr, ""


def base_commit(head, branch, fetch):
    """The merge base of head with the base branch as origin has it, else as it is here."""
    note = ""
    if fetch and run(["git", "fetch", "-q", "origin", "+refs/heads/%s:refs/remotes/origin/%s" % (branch, branch)],
                     timeout=300).returncode:
        note = "The base branch %s could not be fetched: the comparison is with the copy in the checkout." % branch
    for ref in ("refs/remotes/origin/" + branch, "refs/heads/" + branch):
        out = git_try("merge-base", head, ref)
        if out and out.strip():
            return out.strip(), ("origin/" if "remotes" in ref else "") + branch, note
    recorded = run_env("FIDFAB_MERGE_BASE")
    if recorded and commit_of(recorded) and git_try("merge-base", "--is-ancestor", recorded, head) is not None:
        return commit_of(recorded), branch, "The base branch %s is not in the checkout: the comparison is with the merge base recorded when the run started." % branch
    raise Fail("no merge base of %s with the base branch %s; name a commit with --base" % (head[:12], branch))


def file_kind(path, binary):
    if binary:
        return "binary"
    low, name = path.lower(), os.path.basename(path).lower()
    if low.endswith((".md", ".markdown", ".rst", ".txt", ".adoc")) or re.search(r"(^|/)docs?/", low) \
            or name in ("license", "notice", "authors", "changelog"):
        return "docs"
    if re.search(r"(^|/)(tests?|specs?|__tests__|fixtures)/|(^|/)test[-_]|[-_.](test|spec)\.", low):
        return "test"
    if low.endswith((".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".conf", ".lock")) or name.startswith("."):
        return "config"
    return "code"


def changed_files(base, head):
    """Every file that differs, in git's order: status, paths, lines added and deleted. A file
    whose content at the head is that of another changed file names it (`same_as`): a vendored
    or generated copy, which a reader takes in with its source."""
    status = {"A": "added", "M": "modified", "D": "deleted", "R": "renamed", "C": "copied", "T": "type-changed"}
    tokens = git("diff", "--raw", "-z", "-M", "--no-abbrev", base, head).split("\0")
    files, i = [], 0
    while i < len(tokens) and tokens[i]:
        fields = tokens[i].split()
        if len(fields) != 5 or not fields[0].startswith(":"):
            raise Fail("git diff --raw printed a line this helper does not read")
        letter = fields[4][0]
        entry = {"status": status.get(letter, "modified")}
        if letter in "RC":
            entry.update(old_path=tokens[i + 1], path=tokens[i + 2])
            i += 3
        else:
            entry["path"] = tokens[i + 1]
            i += 2
        entry["blob"] = fields[3] if entry["status"] != "deleted" and fields[1] in ("100644", "100755") else None
        files.append(entry)
    tokens = git("diff", "--numstat", "-z", "-M", base, head).split("\0")
    i = n = 0
    while i < len(tokens) and tokens[i] and n < len(files):
        added, deleted, path = tokens[i].split("\t", 2)
        i += 3 if path == "" else 1  # a rename: its two paths follow, each its own token
        files[n]["binary"] = added == "-"
        files[n]["additions"] = 0 if added == "-" else int(added)
        files[n]["deletions"] = 0 if deleted == "-" else int(deleted)
        n += 1
    if n != len(files):
        raise Fail("git diff --numstat and --raw list different files")
    first = {}
    for f in sorted(files, key=lambda f: (len(f["path"]), f["path"])):
        key = f.pop("blob")
        if key and not re.fullmatch("0+", key):
            if key in first:
                f["same_as"] = first[key]
            else:
                first[key] = f["path"]
    return files


def read_hunks(base, head, files):
    """Hunks and symbols of each file, from one pass over `git diff -U0`, whose files come in the
    order of `files`. Returns False where the pass was cut short or lost that order."""
    for f in files:
        f["hunks"], f["symbols"] = [], []
    proc = subprocess.Popen(["git", "-c", "core.quotepath=off", "diff", "-U0", "-M", "--no-color", "--no-ext-diff",
                             base, head], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    index, current, in_hunk, at, patterns, complete, header = -1, None, False, 0, [], True, None
    # Lines end at "\n" alone, as git's do: a carriage return inside a line is the file's text,
    # not the start of a header of the diff.
    lines_ = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="\n")
    try:
        for count, line in enumerate(lines_):
            if count > MAX_DIFF_LINES:
                complete = False
                break
            if line.startswith("diff --git "):
                in_hunk = False
                # A file whose type changed (a file replaced by a link, or by a submodule) is
                # one entry of the listing and two of the patch, a deletion and a creation,
                # under the same header: its hunks are both.
                if current and current["status"] == "type-changed" and line == header:
                    header = None
                    continue
                index += 1
                current = files[index] if index < len(files) else None
                header = line
                patterns = [p for ext, p in SYMBOLS if current and ext.search(current["path"])]
            elif current is None:
                continue
            elif line.startswith("@@ "):
                m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)", line)
                if not m:
                    continue
                in_hunk, at = True, int(m.group(3))
                lines = int(m.group(4) or 1)
                if len(current["hunks"]) < MAX_HUNKS:
                    current["hunks"].append({
                        "id": "hunk:%s#%d" % (current["path"], len(current["hunks"]) + 1),
                        "start": at, "lines": lines,
                        "base_start": int(m.group(1)), "base_lines": int(m.group(2) or 1),
                        "context": m.group(5).strip()[:80]})
                else:
                    current["hunks_truncated"] = True
            elif in_hunk and line.startswith("+"):
                for pattern in patterns:
                    found = pattern.match(line[1:].rstrip("\n"))
                    if found and len(current["symbols"]) < MAX_SYMBOLS:
                        name = next((g for g in found.groups() if g), "").strip()[:80]
                        if name and name not in [s["name"] for s in current["symbols"]]:
                            current["symbols"].append({"name": name, "line": at})
                at += 1
    finally:
        lines_.close()
        proc.kill()
        proc.wait()
    if complete and index + 1 != len(files):  # the patch and the listing disagree: neither is trusted for lines
        for f in files:
            f["hunks"], f["symbols"] = [], []
        return False
    return complete


def records():
    """The run's own records of its reviews, by the names their prompts give them. Their text is
    not read here: a record shows that a stage ran and wrote down what it did, not a verdict.
    Nothing else in .fidfab/reviews/ is listed: the steward keeps text from the pull request there."""
    found = []
    folders = sorted((d for d in os.listdir(".fidfab") if re.fullmatch(r"reviews-\d+", d)),
                     key=lambda d: int(d.split("-")[1])) if os.path.isdir(".fidfab") else []
    for folder in folders + ["reviews"]:
        base = os.path.join(".fidfab", folder)
        if not os.path.isdir(base) or os.path.islink(base):
            continue
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            mine = name.endswith("-response.md") or (folder == "reviews" and name in (
                "coverage.md", "personal-data-decision.md", "preflight.md", "review-loop.md"))
            # A name with a control character would be an id no summary can cite (validate)
            if not mine or CONTROL.search(name) or os.path.islink(path) or not os.path.isfile(path) or len(found) >= MAX_RECORDS:
                continue
            try:
                text = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            found.append({"id": "record:%s/%s" % (folder, name), "path": ".fidfab/%s/%s" % (folder, name),
                          "kind": "review-record", "lines": line_count(text), "bytes": len(text.encode()),
                          "status": "unknown",
                          "detail": "written by the run; shows that the stage ran, not a verdict"})
    return found


def check_names(identities):
    """The name of each check, which is its id, from the workflow and the name GitHub gives it:
    each cleaned whole and then cut short (a cut first could leave a credential's start, too
    short for the filter), joined by `/`. Where the cleaning or the cut took something out, or
    the name alone could be another check's (a `/` or ` #` in a part, a check without a name), a
    digest of the whole of what GitHub gave follows. Whether it does is the check's own to say,
    never the other checks listed: a check keeps its id when another appears beside it or
    whatever order GitHub lists them in, and two keep two. The digest is of text a report does
    not show; it gives nothing of a credential back."""
    clean = Scrub("").line
    out, taken = {}, set()
    for identity in identities:
        workflow, check = identity
        w, c = clean(workflow), clean(check)
        joined = "/".join(x for x in (w[:60], c[:80]) if x)
        name = clean(joined)
        # Without a digest, a name is `workflow/check` (one `/`) or a check alone (none): no
        # two checks get one name, and none that of a check with a digest (` #`).
        if (w, c) != (workflow, check) or len(w) > 60 or len(c) > 80 or name != joined or not c \
                or any("/" in x or " #" in x for x in (w, c)):
            name += " #" + hashlib.sha256("\0".join(identity).encode()).hexdigest()[:10]
        base, n = name, 1
        while name in taken:  # two digests alike in ten hex digits
            n += 1
            name = "%s (%d)" % (base, n)
        taken.add(name)
        out[identity] = name
    return out


def checks(pr, tree, since=None, earlier=(), cited=()):
    """GitHub's checks of the pull request's head, each passed, failed, skipped or unknown as
    checks.jq counts them for the steward, but for a run still going, which says nothing yet
    where a run of the check for this head has ended; stale where that head is not the code
    compared. Of a check's entries, a cancelled run is set aside where a later run of it stands
    beside it, or where it ended before `since`, a time when the head was another commit.
    `earlier`, the checks read for an earlier head with this tree: one GitHub does not list now
    (none yet, for a head pushed seconds before) stands as it was read, and says for which
    commit; so does a result read for another head where no run for this head has ended (one
    queued after the push, or only runs set aside), the result being of the same code. A
    failure of this head is its own. Only then are the checks cut to the bound: the failed, then
    those the summary cites (`cited`), then the running, then the rest, each by what GitHub
    says of this head, of which alone those left out are counted. So a check past the bound is
    never taken for one GitHub no longer lists, and the next reading of the same checks, whose
    `earlier` is this one, cuts and counts the same."""
    if pr is None:
        return {"source": "github", "items": [], "unavailable": "no pull request was read"}
    commit = pr.get("headRefOid")
    p = subprocess.run(
        ["jq", "-c", "-L", HERE, 'include "checks"; [.statusCheckRollup[]? | {name: ((.name // .context // "check") | tostring), '
         'workflow: ((.workflowName // "") | tostring), failed: failed, pending: pending, '
         'result: ((.conclusion // .state // "") | tostring | ascii_upcase), '
         'started: ((.startedAt // "") | tostring), ended: ((.completedAt // "") | tostring)}]'],
        input=json.dumps(pr), capture_output=True, text=True)
    if p.returncode:
        return {"source": "github", "commit": commit, "items": [], "unavailable": "the check rollup could not be read"}
    same = bool(commit) and tree_of(commit) == tree
    merged = {}
    # A check's runs are told apart by its whole name as GitHub gives it; the name shown, which
    # is its id, is cut short and cleaned below.
    for entry in json.loads(p.stdout):
        name = (entry["workflow"], entry["name"])
        if entry["failed"]:
            status = "failed"
        elif entry["pending"]:
            status = "unknown"
        elif entry["result"] == "SUCCESS":
            status = "passed"
        elif entry["result"] in ("SKIPPED", "NEUTRAL"):
            status = "skipped"
        else:
            status = "unknown"
        merged.setdefault(name, []).append({
            "status": status, "result": "in progress" if entry["pending"] else entry["result"] or "no result",
            "cancelled": entry["result"] == "CANCELLED" and not entry["pending"], "pending": entry["pending"],
            "started": moment(entry["started"]), "ended": moment(entry["ended"])})

    def after(other, run):
        """Whether `other` is a later run than `run`: it started after `run` did (or ended, for
        a run cancelled before it started), or is queued and has not started."""
        mark = run["started"] or run["ended"]
        if other["started"]:
            return bool(mark) and other["started"] > mark
        return other["pending"]

    note, this_head = "; read for the earlier head ", "; for this head: "
    before = {i["id"]: i for i in earlier}

    def stands(i, now=""):
        """A check as it was read for an earlier head, standing for this one: it names the
        commit it was read for, and what this head has of it (`now`), once each."""
        detail = i["detail"].split(this_head)[0]
        if note not in detail and i.get("commit") not in (None, commit):
            detail += note + i["commit"][:12]
        return dict(i, detail=detail + (this_head + now if now else ""))

    rank = lambda status, id_: 0 if status == "failed" else 1 if id_ in cited else 2 if status == "unknown" else 3  # noqa: E731
    items = []
    # A check's name is its id, kept in facts.json, which fidfab-state saves to origin: what reads
    # like a credential is taken out here, as every reading of the checks takes it out.
    names = check_names(merged)
    for identity, entries in merged.items():
        name = names[identity]
        # The rollup keeps every run of a check, and a commit pushed again (the trim of the
        # history rewrite's checkpoints takes the branch back to one that was the head before)
        # has the runs of each time it was the head. A run cancelled there says nothing of the
        # code: where a later run stands beside it, or where it ended while another commit was
        # the head (`since`; a push to that one cancelled it), it is named, not counted.
        aside = {}
        for n, e in enumerate(entries):
            if not e["cancelled"]:
                continue
            if any(after(o, e) for o in entries if o is not e):
                aside[n] = "CANCELLED, followed by a later run"
            elif since and e["ended"] and e["ended"] < since:
                aside[n] = "CANCELLED before this commit was the head again"
        counted = [e for n, e in enumerate(entries) if n not in aside]
        # A run still going says nothing yet: where a run of this head has ended, that decides.
        ended = [e for e in counted if not e["pending"]]
        statuses = [e["status"] for e in ended or counted]
        status = next((s for s in ("failed", "unknown", "passed", "skipped") if s in statuses), "unknown")
        detail = ", ".join(sorted({e["result"] for e in counted})) or "no run since"
        if aside:
            detail += "; not counted: " + "; ".join(sorted(set(aside.values())))
        order = rank(status, "check:" + name)
        if not same:
            status, detail = "stale", detail + "; for a head with other code than the commit compared"
        item = {"id": "check:" + name, "name": name, "status": status, "detail": detail, "commit": commit}
        # No run of this head has ended, and the check was read for an earlier head with this
        # tree (the trim's push, or a checkpoint's, seconds before; a run cancelled there) with a
        # result: that result, of the same code, stands. Ranked and counted by what GitHub says
        # of this head.
        earlier_one = before.get(item["id"])
        if same and not ended and earlier_one and earlier_one["status"] in ("passed", "failed", "skipped") \
                and earlier_one.get("commit") not in (None, commit):
            item = stands(earlier_one, detail)
        items.append(dict(item, rank=order, own=status))
    listed = {i["id"] for i in items}
    for i in earlier:
        if i["id"] not in listed:
            items.append(dict(stands(i), rank=rank(i["status"], i["id"]), own=None))
    # Beyond the bound, the failed are listed first, then those the summary cites, then the
    # running, then the rest, in GitHub's order; of those GitHub lists now and are left out, how
    # many there are of each status. An earlier reading left out is not counted: the next
    # reading, which starts from this one, no longer has it.
    keep = set(sorted(range(len(items)), key=lambda n: (items[n]["rank"], n))[:MAX_CHECKS])
    out = {"source": "github", "commit": commit, "items": [i for n, i in enumerate(items) if n in keep]}
    left = [i["own"] for n, i in enumerate(items) if n not in keep and i["own"]]
    if left:
        out.update(truncated=len(left), omitted={s: left.count(s) for s in STATUSES if s in left})
    for i in items:
        del i["rank"], i["own"]
    return out


# ---- evidence producers ----------------------------------------------------------------------

SECRET_NAME = r"(?i)token|secret|passw|credential|api[-_]?key|auth|cookie|session"
SECRET_ENV = re.compile(SECRET_NAME + r"|^(GH|GITHUB|FABRO|GIT|SSH|AWS|ANTHROPIC|OPENAI|CLAUDE|CODEX|CODERABBIT|GOOGLE|VERTEX|LITELLM|XDG)_")
IMAGE_TYPES = ((b"\x89PNG\r\n\x1a\n", "image/png", "png"), (b"\xff\xd8\xff", "image/jpeg", "jpg"),
               (b"GIF87a", "image/gif", "gif"), (b"GIF89a", "image/gif", "gif"))
PRODUCER_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
KEPT = re.compile(r"(base|head)-[1-9][0-9]?\.(png|jpg|gif|webp)")  # the names collect gives the images it keeps


def image_type(data):
    """The media type and the extension of an image by its first bytes, or None."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    return next(((media, ext) for magic, media, ext in IMAGE_TYPES if data.startswith(magic)), None)


def image_size(data, media):
    """The width and height of a whole image, read from its structure to its last byte: a file
    that only starts as an image does (its signature alone, one cut short, chunks or blocks that
    do not add up) is refused. Not a decoder: PNG's pixel data is inflated and counted, the
    others' coded data is walked, not decoded."""
    try:
        size = {"image/png": _png_size, "image/jpeg": _jpeg_size, "image/gif": _gif_size,
                "image/webp": _webp_size}[media](data)
    except (IndexError, struct.error, zlib.error):
        size = None
    if not size or not all(size):
        raise Bad("an image is not a whole %s: its structure is cut short or does not hold together"
                  % media.split("/")[1].upper())
    return size


def _png_size(data):
    at, kinds, idat = 8, [], []
    while at < len(data) and (not kinds or kinds[-1] != b"IEND"):
        n, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        if len(body) != n or data[at + 8 + n:at + 12 + n] != struct.pack(">I", zlib.crc32(kind + body)):
            return None
        kinds.append(kind)
        if kind == b"IDAT":
            idat.append(body)
        if kind == b"IHDR":
            ihdr = body
        at += 12 + n
    if at != len(data) or kinds[:1] != [b"IHDR"] or kinds[-1] != b"IEND" or not idat or len(ihdr) != 13:
        return None
    width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", ihdr)
    depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    if depth not in depths.get(color, ()) or interlace > 1:
        return None
    bits = depth * {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    # The bytes the pixel data inflates to: each row of each pass with its filter byte.
    passes = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)) \
        if interlace else ((0, 0, 1, 1),)
    expected = 0
    for x, y, dx, dy in passes:
        w, h = -(-max(0, width - x) // dx), -(-max(0, height - y) // dy)
        expected += h * (1 + -(-w * bits // 8)) if w and h else 0
    inflate, rest, total = zlib.decompressobj(), b"".join(idat), 0
    while not inflate.eof and total <= expected:
        out = inflate.decompress(rest, 1 << 20)  # a piece at a time: the count, not the pixels
        rest = inflate.unconsumed_tail
        total += len(out)
        if not out and not rest:
            break
    return (width, height) if inflate.eof and total == expected and not inflate.unused_data else None


def _jpeg_size(data):
    at, size = 2, None
    while True:  # the segments before the first scan, each with its length
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # a fill byte
            at += 1
            continue
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD9:
            return None
        n = struct.unpack(">H", data[at + 2:at + 4])[0]
        if n < 2 or at + 2 + n > len(data):
            return None
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # a frame: its lines and columns
            if n < 8:
                return None
            height, width = struct.unpack(">HH", data[at + 5:at + 9])
            size = (width, height)
        at += 2 + n
        if marker == 0xDA:
            break
    # The coded data and the scans after it, to the end of the image as the file's last bytes.
    return size if len(data) >= at + 2 and data.endswith(b"\xff\xd9") else None


def _gif_size(data):
    width, height, flags = struct.unpack("<HHB", data[6:11])
    at, images = 13 + (3 << ((flags & 7) + 1) if flags & 0x80 else 0), 0
    while data[at] != 0x3B:  # blocks to the trailer
        if data[at] == 0x2C:  # an image: its descriptor, its own colours, the code size, its data
            local = data[at + 9]
            at += 10 + (3 << ((local & 7) + 1) if local & 0x80 else 0) + 1
            images += 1
        elif data[at] == 0x21:  # an extension: its label, its data
            at += 2
        else:
            return None
        while data[at]:  # sub-blocks, each its length and its bytes, to an empty one
            at += 1 + data[at]
        at += 1
    return (width, height) if images and at + 1 == len(data) else None


def _webp_size(data):
    if struct.unpack("<I", data[4:8])[0] != len(data) - 8:
        return None
    at, size, coded = 12, None, False
    while at < len(data):  # chunks, each its name, its length, its bytes padded to an even count
        kind, n = struct.unpack("<4sI", data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        if len(body) != n:
            return None
        frame = _webp_frame(kind, body)
        if kind in (b"VP8 ", b"VP8L", b"ANMF"):
            if frame is None:  # each image chunk holds its bitstream's header, whatever came before
                return None
            coded = True
        if size is None:
            if kind == b"VP8X" and n >= 10:
                size = (1 + int.from_bytes(body[4:7], "little"), 1 + int.from_bytes(body[7:10], "little"))
            elif kind in (b"VP8 ", b"VP8L"):
                size = frame
            else:
                return None
        at += 8 + n + (n & 1)
    return size if coded and at == len(data) else None


def _webp_frame(kind, body):
    """The size a WebP image chunk's bitstream header gives, or None where it has none: of a lossy
    (`VP8 `) or lossless (`VP8L`) image, or of an animation's frame (`ANMF`: its 16 bytes, then
    an optional alpha chunk and one of those two)."""
    if kind == b"VP8 " and len(body) >= 10 and body[3:6] == b"\x9d\x01\x2a":
        return struct.unpack("<H", body[6:8])[0] & 0x3FFF, struct.unpack("<H", body[8:10])[0] & 0x3FFF
    if kind == b"VP8L" and len(body) >= 5 and body[0] == 0x2F:
        bits = struct.unpack("<I", body[1:5])[0]
        return 1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF)
    if kind == b"ANMF":
        at = 16
        while at + 8 <= len(body):
            inner, n = struct.unpack("<4sI", body[at:at + 8])
            if inner != b"ALPH":
                return _webp_frame(inner, body[at + 8:at + 8 + n]) if inner in (b"VP8 ", b"VP8L") else None
            at += 8 + n + (n & 1)
    return None


class Bad(Exception):
    """A producer's declaration or output that does not hold to the interface."""


# What an image needs to be decoded and shown as drawn; all else (EXIF, XMP, text and comment
# chunks, ICC profiles, unknown chunks) is metadata a capture or conversion tool adds, which the
# producer's author never sees and which may name a person, a device or a place.
PNG_KEEP = {b"IHDR", b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"sBIT", b"pHYs", b"bKGD", b"IDAT",
            b"IEND", b"acTL", b"fcTL", b"fdAT"}
JPEG_DROP = set(range(0xE1, 0xEE)) | {0xEF, 0xFE}  # APP1-APP13, APP15, COM: APP0 (JFIF), APP14 (Adobe) stay
GIF_APPS = (b"NETSCAPE2.0", b"ANIMEXTS1.0")  # the loop count of an animation
WEBP_KEEP, WEBP_FLAGS = {b"VP8X", b"VP8 ", b"VP8L", b"ALPH", b"ANIM", b"ANMF"}, 0x08 | 0x04 | 0x20  # flags: EXIF, XMP, ICC


def without_metadata(data, media):
    """The image with only what draws it: its metadata dropped, of a whole image (image_size)."""
    try:
        return {"image/png": _png_strip, "image/jpeg": _jpeg_strip, "image/gif": _gif_strip,
                "image/webp": _webp_strip}[media](data)
    except (IndexError, struct.error):
        raise Bad("an image is not a whole %s: its structure is cut short or does not hold together"
                  % media.split("/")[1].upper())


def _png_strip(data):
    out, at = [data[:8]], 8
    while at < len(data):
        n, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind in PNG_KEEP:
            out.append(data[at:at + 12 + n])
        at += 12 + n
    return b"".join(out)


def _jpeg_strip(data):
    out, at = [data[:2]], 2
    while at < len(data):
        if data[at] != 0xFF:
            raise IndexError
        marker = data[at + 1]
        if marker == 0xFF:  # a fill byte
            at += 1
            continue
        if marker == 0xD9:
            out.append(data[at:at + 2])
            at += 2
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            out.append(data[at:at + 2])
            at += 2
            continue
        n = struct.unpack(">H", data[at + 2:at + 4])[0]
        if marker not in JPEG_DROP:
            out.append(data[at:at + 2 + n])
        at += 2 + n
        if marker == 0xDA:  # coded data: to the next marker that is no stuffed byte or restart
            end = at
            while not (data[end] == 0xFF and data[end + 1] != 0 and not 0xD0 <= data[end + 1] <= 0xD7):
                end += 1
            out.append(data[at:end])
            at = end
    if at != len(data):
        raise IndexError
    return b"".join(out)


def _gif_strip(data):
    flags = data[10]
    at = 13 + (3 << ((flags & 7) + 1) if flags & 0x80 else 0)
    out = [data[:at]]
    while data[at] != 0x3B:
        start = at
        if data[at] == 0x2C:
            local = data[at + 9]
            at += 10 + (3 << ((local & 7) + 1) if local & 0x80 else 0) + 1
        else:
            at += 2
        label, first = data[start + 1], data[at + 1:at + 1 + data[at]]
        while data[at]:
            at += 1 + data[at]
        at += 1
        if data[start] == 0x2C or not (label == 0xFE or label == 0xFF and first not in GIF_APPS):
            out.append(data[start:at])
    return b"".join(out) + b"\x3b"


def _webp_strip(data):
    out, at = [], 12
    while at < len(data):
        kind, n = struct.unpack("<4sI", data[at:at + 8])
        chunk = data[at:at + 8 + n + (n & 1)]
        if kind == b"VP8X":
            chunk = chunk[:8] + bytes([chunk[8] & ~WEBP_FLAGS & 0xFF]) + chunk[9:]
        if kind in WEBP_KEEP:
            out.append(chunk)
        at += 8 + n + (n & 1)
    body = b"WEBP" + b"".join(out)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def declared_producers(head):
    """The producers .fidfab-evidence.toml declares in the head commit, and what is wrong with
    the file where it cannot be read."""
    text = blob(head, EVIDENCE_FILE)
    if text is None:
        return [], ""
    if tomllib is None:
        return [], "%s needs Python 3.11 to be read." % EVIDENCE_FILE
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return [], "%s is not valid TOML (%s)." % (EVIDENCE_FILE, str(error)[:120])
    declared = data.get("producer")
    if data.get("version") != 1 or not isinstance(declared, list):
        return [], "%s needs `version = 1` and `[[producer]]` tables." % EVIDENCE_FILE
    out, seen = [], set()
    for entry in declared[:MAX_PRODUCERS]:
        try:
            out.append(producer(entry, seen))
        except Bad as error:
            # Listed under its id where it has one of its own, so that the report says which one
            # was refused; else the file as a whole is at fault.
            name = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not PRODUCER_ID.fullmatch(name) or name in [o["id"] for o in out]:
                return out, "%s: a producer is not declared as the interface asks (%s)." % (EVIDENCE_FILE, error)
            seen.add(name)
            out.append({"id": name, "title": name, "kind": "metric", "invalid": str(error)})
    note = "" if len(declared) <= MAX_PRODUCERS else "%s declares more than %d producers; the rest were left out." % (EVIDENCE_FILE, MAX_PRODUCERS)
    return out, note


def producer(entry, seen):
    if not isinstance(entry, dict):
        raise Bad("not a table")
    known = {"id", "title", "kind", "command", "compare", "timeout_seconds", "requires", "inputs", "parameters", "lfs"}
    if set(entry) - known:
        raise Bad("unknown key %s" % sorted(set(entry) - known)[0])
    name = entry.get("id")
    if not isinstance(name, str) or not PRODUCER_ID.fullmatch(name) or name in seen:
        raise Bad("id must be unique, lower-case letters, digits and hyphens")
    seen.add(name)
    title = entry.get("title", name)
    # Copied into the summary from the facts alone, whose check refuses a control character
    if not isinstance(title, str) or not 1 <= len(title) <= 100 or CONTROL.search(title):
        raise Bad("title must be 1 to 100 characters, none of them a control or text-direction character")
    kind = entry.get("kind")
    if kind not in ("screenshot", "image-comparison", "metric", "benchmark"):
        raise Bad("kind must be screenshot, image-comparison, metric or benchmark")
    command = entry.get("command")
    if not isinstance(command, list) or not 1 <= len(command) <= 32 or \
            not all(isinstance(a, str) and 0 < len(a) <= 400 and "\0" not in a for a in command):
        raise Bad("command must be a list of 1 to 32 arguments (no shell reads it)")
    timeout = entry.get("timeout_seconds", DEFAULT_TIMEOUT)
    if not _is(timeout, "integer") or not 1 <= timeout <= MAX_TIMEOUT:
        raise Bad("timeout_seconds must be 1 to %d" % MAX_TIMEOUT)
    compare = entry.get("compare", False)
    if not isinstance(compare, bool):
        raise Bad("compare must be true or false")
    lfs = entry.get("lfs", False)
    if not isinstance(lfs, bool):
        raise Bad("lfs must be true or false")
    requires = entry.get("requires", [])
    if not isinstance(requires, list) or len(requires) > 16 or \
            not all(isinstance(r, str) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,64}", r) for r in requires):
        raise Bad("requires must be a list of program names")
    inputs = entry.get("inputs", [])
    # Bounded in bytes: git is handed each in an argument, which the kernel bounds (E2BIG)
    if not isinstance(inputs, list) or len(inputs) > 16 or not all(
            isinstance(i, str) and relative(i) and len(i.encode("utf-8", "surrogatepass")) <= 1024 for i in inputs):
        raise Bad("inputs must be paths inside the repository, of 1024 bytes at most")
    parameters = entry.get("parameters", {})
    # A value goes into the command's environment, which holds no NUL (TOML's "\u0000" does)
    if not isinstance(parameters, dict) or len(parameters) > 16 or not all(
            re.fullmatch(r"[a-z][a-z0-9_]{0,31}", str(k)) and isinstance(v, (str, int, float, bool)) and len(str(v)) <= 200
            and "\0" not in str(v) for k, v in parameters.items()):
        raise Bad("parameters must be a table of up to 16 lower-case names with plain values")
    return {"id": name, "title": title, "kind": kind, "command": command, "compare": compare, "timeout": timeout, "lfs": lfs,
            "requires": requires, "inputs": inputs, "parameters": {k: str(v) for k, v in sorted(parameters.items())}}


def relative(path):
    """A path that stays inside the directory it is read against."""
    return bool(path) and not os.path.isabs(path) and "\\" not in path and "\0" not in path and \
        all(part not in ("", ".", "..") for part in path.split("/"))


def links_on_the_way(root, rel):
    """Whether the relative path, read beneath root, is a symbolic link or lies under one."""
    at = root
    for part in rel.split("/"):
        at = os.path.join(at, part)
        if os.path.islink(at):
            return True
    return False


USED_UP = "the %d minutes one collection has for evidence were used up" % (MAX_EVIDENCE_SECONDS // 60)


def checkout(sha, directory, deadline, lfs=False):
    """The commit's files in a directory of their own, without its .git, and every one of them:
    through an index of its own, not `git archive`, which leaves out what .gitattributes marks
    export-ignore (a repository's benchmarks or tests, often). A file of Git LFS is its pointer,
    as git holds it, unless the producer asks for the data (`lfs`): the smudge filter fetches
    what the local store lacks, with the stage's credentials, and fails the checkout where it
    cannot. Each git command has what is left of the collection's time (`deadline`, of
    time.monotonic()). Returns the directory."""
    if deadline - time.monotonic() < 1:
        raise Bad(USED_UP)
    os.makedirs(directory)
    env = dict(os.environ, GIT_INDEX_FILE=os.path.abspath(directory) + ".index")
    # The filter git-lfs installs is the driver `lfs`: without a command and not required, git
    # writes the blob, the pointer, as it is, and starts no git-lfs.
    off = [] if lfs else ["-c", "filter.lfs.process=", "-c", "filter.lfs.smudge=", "-c", "filter.lfs.required=false"]
    try:
        for args in (["read-tree", sha], ["checkout-index", "-a", "--prefix=%s/" % os.path.abspath(directory)]):
            left = deadline - time.monotonic()
            if left < 1:
                raise Bad(USED_UP)
            p = run(["git", *off, *args], env=env, timeout=left)
            if p.returncode:
                raise Bad(USED_UP if deadline - time.monotonic() < 1 else "the commit could not be checked out")
    finally:
        if os.path.exists(env["GIT_INDEX_FILE"]):
            os.remove(env["GIT_INDEX_FILE"])
    return directory


def read_below(top, rel, limit):
    """The bytes of the plain file at rel beneath the directory open as the descriptor `top`,
    opened a name at a time without following a link (O_NOFOLLOW), and no more than limit of
    them. Bad("link"), Bad("size") or Bad("file") where it is none such: the caller says which.
    A descriptor, not a path: a producer that put a link in place of the directory it was given
    does not lead the reading out of it."""
    fds, parts = [], rel.split("/")
    try:
        for n, part in enumerate(parts):
            at = fds[-1] if fds else top
            last = n == len(parts) - 1
            try:
                fds.append(os.open(part, os.O_RDONLY | os.O_NOFOLLOW | (os.O_NONBLOCK if last else os.O_DIRECTORY), dir_fd=at))
            except OSError:
                try:
                    linked = stat.S_ISLNK(os.stat(part, dir_fd=at, follow_symlinks=False).st_mode)
                except OSError:
                    linked = False
                raise Bad("link" if linked else "file")
        info = os.fstat(fds[-1])
        if not stat.S_ISREG(info.st_mode):
            raise Bad("file")
        data, chunk = b"", b"-"
        while chunk and len(data) <= limit:
            chunk = os.read(fds[-1], limit + 1 - len(data))
            data += chunk
        if len(data) > limit:
            raise Bad("size")
        return data
    except OSError:
        raise Bad("file")
    finally:
        for fd in fds:
            os.close(fd)


def asset(out, rel):
    """An image a producer names, read only where it is a plain file inside the producer's own
    output directory (`out`, a descriptor of it): no path out of it, no symbolic link on the
    way, a whole image by its structure (image_size), not by its first bytes alone. Its
    metadata is dropped here, so the hash, the kept file and the report all have the same bytes."""
    if not isinstance(rel, str) or not relative(rel):
        raise Bad("an image path is not a relative path inside the output directory")
    try:
        data = read_below(out, rel, MAX_IMAGE_BYTES)
    except Bad as error:
        raise Bad({"link": "an image path leads through a symbolic link",
                   "size": "an image is larger than %d KiB" % (MAX_IMAGE_BYTES // 1024)}.get(
                       str(error), "an image is not a file in the output directory"))
    kind = image_type(data)
    if kind is None:
        raise Bad("an image is not PNG, JPEG, GIF or WebP")
    image_size(data, kind[0])
    data = without_metadata(data, kind[0])
    image_size(data, kind[0])  # still whole without it
    return (data,) + kind


def producer_output(out, side, kind):
    """What a producer wrote, held to the interface: evidence.json and the images it names, at
    least one image for a screenshot or an image comparison, one metric for the others. The
    images are held here, not written: collect keeps those its report shows, once it has them all.
    `out` is a descriptor of the output directory, opened before the command ran (run_side)."""
    try:
        raw = read_below(out, "evidence.json", MAX_EVIDENCE_JSON)
    except Bad as error:
        raise Bad("evidence.json is larger than %d KiB" % (MAX_EVIDENCE_JSON // 1024) if str(error) == "size"
                  else "wrote no evidence.json")
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:  # not UTF-8, or not JSON
        data = None
    if not isinstance(data, dict) or set(data) - {"metrics", "images", "conditions", "dataset"}:
        raise Bad("evidence.json is not an object of metrics, images, conditions and dataset")
    # JSON's escapes give what UTF-8 cannot hold (a lone surrogate, "\ud800"): kept, it would end
    # the collection where the facts are written, not this producer's run.
    try:
        json.dumps(data, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise Bad("evidence.json holds a string that is not Unicode text (a lone surrogate)")
    result = {"metrics": [], "images": []}
    for key, limit in (("conditions", 300), ("dataset", 200)):
        if key in data:
            if not isinstance(data[key], str) or len(data[key]) > limit:
                raise Bad("%s is not a string of up to %d characters" % (key, limit))
            result[key] = data[key]
    metrics = data.get("metrics", [])
    if not isinstance(metrics, list) or len(metrics) > MAX_METRICS:
        raise Bad("metrics is not a list of up to %d" % MAX_METRICS)
    # A number a float holds with room for the sums the report makes of two (a difference, a
    # percentage, a deviation): an integer of 400 digits is no measurement, and must not end
    # the collection with an OverflowError. NaN and the infinities compare false.
    finite = lambda x: _is(x, "number") and -MAX_MAGNITUDE <= x <= MAX_MAGNITUDE  # noqa: E731
    for m in metrics:
        if not isinstance(m, dict) or set(m) - {"name", "value", "unit", "samples", "lower_is_better"}:
            raise Bad("a metric has keys the interface does not know")
        if not isinstance(m.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _./%-]{0,59}", m["name"]):
            raise Bad("a metric's name is not 1 to 60 letters, digits, spaces or _ . / % -")
        if m["name"] in [x["name"] for x in result["metrics"]]:
            raise Bad("the metric %s is given twice" % m["name"])
        if not finite(m.get("value")):
            raise Bad("the metric %s has no finite number of at most %g as its value" % (m["name"], MAX_MAGNITUDE))
        entry = {"name": m["name"], "value": m["value"]}
        if "unit" in m:
            if not isinstance(m["unit"], str) or len(m["unit"]) > 16:
                raise Bad("the metric %s has a unit longer than 16 characters" % m["name"])
            entry["unit"] = m["unit"]
        if "lower_is_better" in m:
            if not isinstance(m["lower_is_better"], bool):
                raise Bad("lower_is_better of %s is not true or false" % m["name"])
            entry["lower_is_better"] = m["lower_is_better"]
        if "samples" in m:
            samples = m["samples"]
            if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_SAMPLES or not all(finite(s) for s in samples):
                raise Bad("samples of %s is not a list of 1 to %d finite numbers of at most %g" % (m["name"], MAX_SAMPLES, MAX_MAGNITUDE))
            entry.update(n=len(samples), min=min(samples), max=max(samples))
            if len(samples) > 1:
                entry["stdev"] = statistics.stdev(samples)
        result["metrics"].append(entry)
    images = data.get("images", [])
    if not isinstance(images, list) or len(images) > MAX_IMAGES:
        raise Bad("images is not a list of up to %d" % MAX_IMAGES)
    for n, image in enumerate(images):
        if not isinstance(image, dict) or set(image) - {"path", "title", "alt"}:
            raise Bad("an image has keys the interface does not know")
        title, alt = image.get("title", ""), image.get("alt", "")
        if not isinstance(title, str) or not isinstance(alt, str) or not 1 <= len(title) <= 100 or len(alt) > 300:
            raise Bad("an image needs a title of 1 to 100 characters and an alt text of up to 300")
        data_, media, ext = asset(out, image.get("path"))
        result["images"].append({"title": title, "alt": alt, "file": "%s-%d.%s" % (side, n + 1, ext), "media": media,
                                 "bytes": len(data_), "sha256": hashlib.sha256(data_).hexdigest(), "data": data_})
    if kind in ("screenshot", "image-comparison") and not result["images"]:
        raise Bad("evidence.json names no image, which a %s producer must" % kind)
    if kind in ("metric", "benchmark") and not result["metrics"]:
        raise Bad("evidence.json holds no metric, which a %s producer must" % kind)
    return result


def _limit_files():
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_PRODUCER_FILE, MAX_PRODUCER_FILE))


def run_side(spec, side, sha, tree_dir, scratch, timeout):
    """One producer on one commit: ok with its output, or unavailable or failed with the reason."""
    missing = [r for r in spec["requires"] if not shutil.which(r)]
    if missing:
        return {"revision": sha, "status": "unavailable", "reason": "not installed: " + ", ".join(missing)}
    # git compares a symbolic link by the path it holds, the command reads what it points at: an
    # input or a command that is one, or lies under one, is not measured, since the comparison of
    # inputs (evidence) would call two different files the same.
    linked = "%s %s is a symbolic link in the %s commit, or lies under one; name the file it points at"
    for path in spec["inputs"]:
        if links_on_the_way(tree_dir, path):
            return {"revision": sha, "status": "unavailable", "reason": linked % ("the input", path, side)}
        if not os.path.isfile(os.path.join(tree_dir, path)):
            return {"revision": sha, "status": "unavailable", "reason": "the input %s is not in the %s commit" % (path, side)}
    program = spec["command"][0]
    if "/" in program:
        name = program[2:] if program.startswith("./") else program
        if relative(name) and links_on_the_way(tree_dir, name):
            return {"revision": sha, "status": "unavailable", "reason": linked % ("the command", program, side)}
        if not relative(name) or not os.path.isfile(os.path.join(tree_dir, program)):
            return {"revision": sha, "status": "unavailable", "reason": "the command %s is not in the %s commit" % (program, side)}
    elif not shutil.which(program):
        return {"revision": sha, "status": "unavailable", "reason": "not installed: " + program}
    out = tempfile.mkdtemp(prefix="out-", dir=scratch)
    # Read through a descriptor opened now (producer_output), not through the path: a command
    # that puts a link in place of the directory does not lead the reading out of it.
    out_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        home = tempfile.mkdtemp(prefix="home-", dir=scratch)
        # The command is the repository's, and may be anything: it gets no token of the run in its
        # environment and a home of its own. It is still this user's process, on this file system:
        # it can read what this user can, the parents' environment in /proc included. The approval
        # (summary_evidence) is the boundary; the toolchains a producer needs are this user's.
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
        env.update(HOME=home, FIDFAB_EVIDENCE_OUT=out, FIDFAB_EVIDENCE_SIDE=side, FIDFAB_EVIDENCE_REVISION=sha)
        for key, value in spec["parameters"].items():
            env["FIDFAB_EVIDENCE_PARAM_" + key.upper()] = value
        # What the command prints is kept out of the summary's directory and out of every report: a
        # log may hold anything. It stays on this machine, for whoever looks into a failure.
        log_path = os.path.join(scratch, "logs", "%s-%s.log" % (spec["id"], side))
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "wb") as log:
            try:
                proc = subprocess.Popen(spec["command"], cwd=tree_dir, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_limit_files)
            except (OSError, ValueError) as error:  # ValueError: what the declaration's checks did not foresee
                reason = error.strerror if isinstance(error, OSError) else None
                return {"revision": sha, "status": "unavailable", "reason": "the command could not be started (%s)" % (reason or "error")}
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = None
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # whatever the command left running
            except OSError:
                pass
            proc.wait()
        if code is None:
            return {"revision": sha, "status": "failed", "reason": "timed out after %d s" % timeout}
        if code:
            return {"revision": sha, "status": "failed", "reason": "exit status %d" % code}
        try:
            result = dict(producer_output(out_fd, side, spec["kind"]), revision=sha, status="ok", reason="")
        except Bad as error:
            return {"revision": sha, "status": "failed", "reason": "its output was refused: %s" % error}
        except Exception as error:  # what the checks above did not foresee costs this run, not the summary
            return {"revision": sha, "status": "failed", "reason": "its output was refused: it could not be read (%s)" % type(error).__name__}
        os.remove(log_path)
        return result
    finally:
        os.close(out_fd)


def shown_command(argv, scrub):
    """A producer's command as the facts keep it and a report shows it; the command runs as it
    was declared. The value of an option or an assignment named as a credential is taken out,
    given with the name (`--api-key=…`, `API_TOKEN=…`) or after it (`--api-key …`), whatever it
    looks like, and every argument is cleaned as text is. shortcut: a short option (`-p …`) or
    a credential among the plain arguments is not seen by its name. The redaction keeps a
    credential out of the report, not out of git: the declaration is committed. Whether an
    argument opens such an option is asked of each, the one taken out as the value of the one
    before included: in `--no-auth-cache --password value`, both the flag's supposed value and
    the value after it are taken out."""
    out, hide = [], False
    for arg in argv:
        name, assigned, _ = arg.partition("=")
        secret = bool(re.search(SECRET_NAME, name)) and bool(assigned or name.startswith("-"))
        if hide:
            out.append(scrub(REDACTED))  # through the filter, which counts what was taken out
        elif secret:
            out.append(scrub(name + "=" + REDACTED) if assigned else scrub(arg))
        else:
            out.append(scrub(arg))
        hide = secret and not assigned
    return out


def evidence(store, base, head, approved, scrub):
    """Runs the declared producers, where the run approved that, and returns their results and
    what to say where there are none. What a producer writes, and a parameter's value, is
    cleaned (scrub) before it is kept: facts.json is saved to origin with the run's state."""
    specs, note = declared_producers(head)
    notes = [note] if note else []
    results = []
    keep_root = store.path("evidence")
    clear_kept(keep_root)
    if specs and not approved:
        notes.append("%s declares evidence producers; they were not run, since this run did not approve "
                     "repository commands (summary_evidence)." % EVIDENCE_FILE)
    scratch = tempfile.mkdtemp(prefix="fidfab-evidence-") if specs and approved else None
    deadline = time.monotonic() + MAX_EVIDENCE_SECONDS
    try:
        for spec in specs:
            # The title cleaned whole, before any label is cut from it: a cut first could leave
            # a URL's password without the `@host` the filter needs to see it.
            entry = {"id": "evidence:" + spec["id"], "producer": spec["id"], "kind": spec["kind"], "title": scrub(spec["title"]),
                     "comparison": "none", "runs": {}, "metrics": [], "images": []}
            results.append(entry)
            if "invalid" in spec:
                entry.update(status="unavailable", reason=scrub("its declaration was refused: " + spec["invalid"]))
                continue
            # What both runs read: the inputs declared, and the command where it is a file of the
            # repository (a path, ./measure included, as run_side takes it; a bare name is an
            # installed command). A comparison is of like with like only where these are the same
            # in both commits.
            command = spec["command"][0]
            program = command[2:] if command.startswith("./") else command
            read = spec["inputs"] + ([program] if "/" in command and relative(program) and program not in spec["inputs"] else [])
            # A parameter named as a credential is, whatever its value: the command gets it, no
            # report and no saved file does. So is an option's value (shown_command).
            entry.update(command=shown_command(spec["command"], scrub), timeout_seconds=spec["timeout"], compare=spec["compare"],
                         **({"lfs": True} if spec["lfs"] else {}),
                         parameters={k: REDACTED if re.search(SECRET_NAME, k) else scrub(v) for k, v in spec["parameters"].items()},
                         inputs=[{"path": p, "same": (git_try("rev-parse", "%s:%s" % (base, p)) or "a") ==
                                  (git_try("rev-parse", "%s:%s" % (head, p)) or "b")} for p in read],
                         environment={"platform": platform.platform(), "cpus": os.cpu_count() or 0,
                                      "target": os.environ.get("FIDFAB_TARGET", "")})
            if not approved:
                entry.update(status="skipped", reason="not approved for this run (summary_evidence)")
                continue
            sides = (("base", base), ("head", head)) if spec["compare"] else (("head", head),)
            for side, sha in sides:
                # A checkout of its own for each run, removed after it: a producer that changes a
                # file of its checkout would otherwise hand a later one other inputs than the
                # commit's, which the comparison of inputs above reads from git.
                # The checkout counts against the collection's time as the command does.
                tree = os.path.join(scratch, "tree-%s-%s" % (spec["id"], side))
                try:
                    tree = checkout(sha, tree, deadline, spec["lfs"])
                    left = int(deadline - time.monotonic())
                    if left < 1:
                        raise Bad(USED_UP)
                    entry["runs"][side] = run_side(spec, side, sha, tree, scratch, min(spec["timeout"], left))
                except Bad as error:
                    entry["runs"][side] = {"revision": sha, "status": "unavailable", "reason": str(error)}
                finally:
                    shutil.rmtree(tree, ignore_errors=True)
                # A line for each run: a stage that prints nothing for long is taken for stalled.
                print("evidence %s (%s): %s" % (spec["id"], side, entry["runs"][side]["status"]), flush=True)
            combine_sides(entry, spec["compare"], scrub)
    finally:
        if scratch:
            logs = os.path.join(scratch, "logs")
            for name in os.listdir(scratch):
                if name != "logs":
                    shutil.rmtree(os.path.join(scratch, name), ignore_errors=True)
            if os.path.isdir(logs) and os.listdir(logs):
                print("evidence: what the producers that failed printed is in %s (not published, not saved with the run)" % logs)
            else:
                shutil.rmtree(scratch, ignore_errors=True)
    # Only the images the report shows are written, and of all producers together no more than
    # one bound: the directory is saved to origin with every checkpoint (fidfab-state). An image
    # of a refused output, an unpaired one of the base, or one past the bound is not.
    total = 0
    for entry in results:
        for image in entry["images"]:
            for side in ("base", "head"):
                item = image.get(side)
                if not item:
                    continue
                data = item.pop("data")
                total += item["bytes"]
                if total > MAX_IMAGES_BYTES or not keep_image(keep_root, entry["producer"], item["file"], data):
                    item["omitted"] = True
    return results, notes


def keep_image(root, producer, name, data):
    """Writes an image beneath root/producer as a new file, following no link on the way (a
    folder put there as a link to somewhere else is not written through) and replacing no file.
    False where it was not written: the report then leaves the figure out."""
    flags, fds = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, []
    try:
        for directory in (root, producer):
            try:
                os.mkdir(directory, dir_fd=fds[-1] if fds else None)
            except FileExistsError:
                pass
            fds.append(os.open(directory, flags, dir_fd=fds[-1] if fds else None))
        fds.append(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=fds[-1]))
        view = memoryview(data)
        while view:
            view = view[os.write(fds[-1], view):]
        return True
    except OSError:
        return False
    finally:
        for fd in fds:
            os.close(fd)


def clear_kept(root):
    """Removes the images an earlier collection kept, by the names it gives them, and the folders
    they leave empty; nothing else in the directory."""
    if os.path.islink(root) or not os.path.isdir(root):
        return
    for name in os.listdir(root):
        folder = os.path.join(root, name)
        if not PRODUCER_ID.fullmatch(name) or os.path.islink(folder) or not os.path.isdir(folder):
            continue
        for item in os.listdir(folder):
            if KEPT.fullmatch(item) and (os.path.islink(os.path.join(folder, item)) or os.path.isfile(os.path.join(folder, item))):
                os.remove(os.path.join(folder, item))
        if not os.listdir(folder):
            os.rmdir(folder)
    if not os.listdir(root):
        os.rmdir(root)


def unlike(entry, base, head):
    """How the two runs of a comparison were not alike: an input of theirs that differs between
    the commits, or a data set or conditions the producer states otherwise for each."""
    out = ["the input %s differs" % i["path"] for i in entry["inputs"] if not i["same"]]
    for key, words in (("dataset", "the data set"), ("conditions", "the conditions")):
        if base.get(key) != head.get(key):
            out.append("%s differ%s" % (words, "s" if key == "dataset" else ""))
    return out


def alike(metric, other):
    """Whether two metrics measure one thing: the same name in the same unit."""
    return metric["name"] == other["name"] and metric.get("unit") == other.get("unit")


def unpaired(kind, base, head):
    """Why two runs measured alike still give nothing to set side by side of what the producer's
    kind promises (a metric, else a figure), or "" where they do: no metric of one name and unit
    at both commits (a unit changed, a metric renamed), or no figure of the base's at the place
    and with the title of one of the head's."""
    if kind in ("metric", "benchmark"):
        if any(alike(m, o) for m in head["metrics"] for o in base["metrics"]):
            return ""
        units = ["%s: %s at the base, %s at the head" % (m["name"], o.get("unit") or "no unit", m.get("unit") or "no unit")
                 for m in head["metrics"] for o in base["metrics"] if m["name"] == o["name"]]
        return "the base and the head have no metric of one name and unit in common" + (" (%s)" % "; ".join(units) if units else "")
    if any(n < len(base["images"]) and base["images"][n]["title"] == image["title"] for n, image in enumerate(head["images"])):
        return ""
    return "no figure of the head has the title of the base's figure at its place"


def combine_sides(entry, compare, scrub):
    """One result from the runs: a comparison only where both commits were measured, alike, and
    gave at least one result of the producer's kind to set side by side (unpaired). The
    producer's words (names, conditions, titles) are compared as it wrote them, and kept
    cleaned (scrub): what reads like a credential or a path of this machine is not saved."""
    runs = entry["runs"]
    head, base = runs["head"], runs.get("base")
    both = compare and head["status"] == "ok" and base["status"] == "ok"
    why = ""  # how two runs measured were no comparison
    if both:
        differs = unlike(entry, base, head)
        why = "%s between the base and the head" % "; ".join(differs) if differs else unpaired(entry["kind"], base, head)
    if head["status"] != "ok":
        entry.update(status=head["status"], reason="head: " + head["reason"])
    elif compare and base["status"] != "ok":
        # The head was measured; what is missing is the comparison that was asked for.
        entry.update(status="unavailable", comparison="head-only",
                     reason="base: %s; the head's result stands alone and is no comparison" % base["reason"])
    elif why:
        # Both were measured, of different things: two results side by side, and no comparison.
        entry.update(status="unavailable", comparison="unlike", reason="%s; each result stands alone and is no comparison" % why)
    else:
        entry.update(status="passed", reason="", comparison="base-and-head" if compare else "none")
    # A head that was not measured has nothing to show, whatever the base gave.
    base_ok = base if both else None
    paired = base_ok if not why else None  # figures side by side only where they show alike runs
    keep = ("value", "n", "min", "max", "stdev")
    for metric in head.get("metrics", []):
        other = next((m for m in (base_ok or {}).get("metrics", []) if alike(m, metric)), None)
        entry["metrics"].append({"name": scrub.line(metric["name"]), "unit": scrub.line(metric.get("unit", "")),
                                 "lower_is_better": metric.get("lower_is_better"),
                                 "head": {k: metric[k] for k in keep if k in metric},
                                 "base": {k: other[k] for k in keep if k in other} if other else None})
    # And what the base measured that the head did not, as measured: not left out of the table
    # (a unit that changed would leave the base's number nowhere).
    for metric in (base_ok or {}).get("metrics", []):
        if not any(alike(metric, m) for m in head["metrics"]):
            entry["metrics"].append({"name": scrub.line(metric["name"]), "unit": scrub.line(metric.get("unit", "")),
                                     "lower_is_better": metric.get("lower_is_better"), "head": None,
                                     "base": {k: metric[k] for k in keep if k in metric}})
    for n, image in enumerate(head.get("images", [])):
        other = (paired or {}).get("images", [])
        entry["images"].append({"title": scrub(image["title"]), "alt": scrub(image["alt"]),
                                "head": {k: image[k] for k in ("file", "media", "bytes", "sha256", "data")},
                                "base": {k: other[n][k] for k in ("file", "media", "bytes", "sha256", "data")}
                                if n < len(other) and other[n]["title"] == image["title"] else None})
    if head["status"] == "ok":
        for key in ("conditions", "dataset"):
            entry[key] = {side: scrub(run_[key]) for side, run_ in (("base", base_ok), ("head", head)) if run_ and key in run_}
    entry["reason"] = scrub(entry["reason"])  # a refusal can name what the producer wrote
    for run_ in runs.values():
        run_["reason"] = scrub(run_["reason"])
        for key in ("metrics", "images", "conditions", "dataset"):
            run_.pop(key, None)


def commit_list(base, head):
    """The commits between the two that change a file, oldest first, the last MAX_COMMITS of them,
    and how many there are."""
    commits = []
    # One record per commit, ended by a NUL: a subject may hold any character that splitlines()
    # takes for the end of a line.
    for line in git("log", "-z", "--reverse", "--format=%H%x1f%T%x1f%P%x1f%s", "%s..%s" % (base, head)).split("\0"):
        if not line:
            continue
        sha, own, parents, subject = line.split("\x1f", 3)
        first = parents.split()[0] if parents else ""
        if first and tree_of(first) == own and len(parents.split()) == 1:
            continue  # an empty commit: a checkpoint of a stage that changed nothing
        # Cleaned whole before the cut, as first_line does: shown cleaned again, a subject cut
        # first could keep the start of a credential the filter no longer sees.
        commits.append({"id": "commit:" + sha[:12], "sha": sha, "subject": Scrub("").line(subject)[:200]})
    return commits[-MAX_COMMITS:], len(commits)


def collect(store, args):
    store.prepare()
    head = commit_of(args.head or "HEAD")
    if not head:
        raise Fail("no commit %s" % (args.head or "HEAD"))
    # When the checks were read: taken before the request, so that a cancelled run of a later
    # head is not set aside by a cutoff that falls after the read (cutoff()).
    read_at = now()
    pr, why = (None, "this was an offline collection") if args.offline else pull_request()
    limitations = []
    if args.base:
        base = commit_of(args.base)
        if not base:
            raise Fail("no commit %s" % args.base)
        kind, base_ref = "explicit", args.base
    else:
        branch = (pr or {}).get("baseRefName") or run_env("FIDFAB_BASE_BRANCH") or "main"
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", branch) or branch.startswith("-"):
            raise Fail("the base branch has a name this helper does not take")
        base, base_ref, note = base_commit(head, branch, fetch=not args.offline)
        kind = "merge-base"
        if note:
            limitations.append(note)
    tree = tree_of(head)
    files = changed_files(base, head)
    totals = {"files": len(files), "additions": sum(f["additions"] for f in files),
              "deletions": sum(f["deletions"] for f in files), "binary": sum(1 for f in files if f["binary"])}
    listed = files
    if len(files) > MAX_FILES:  # the files with the most lines changed, in git's order
        keep = sorted(range(len(files)), key=lambda i: -(files[i]["additions"] + files[i]["deletions"]))[:MAX_FILES]
        listed = [files[i] for i in sorted(keep)]
        limitations.append("%d files differ; the %d with the most lines changed are listed, the others only counted."
                           % (len(files), MAX_FILES))
    if not read_hunks(base, head, files):
        limitations.append("Hunks and symbols are not listed for every file: the diff is longer than %d lines, or git "
                           "listed its files in two different ways." % MAX_DIFF_LINES)
    for f in listed:
        f["id"] = "file:" + f["path"]
        f["kind"] = file_kind(f["path"], f["binary"])
        if not f["binary"]:
            text = blob(head, f["path"]) if f["status"] != "deleted" else None
            f["lines"] = line_count(text) if text is not None else None
            if f["status"] == "deleted":
                old = blob(base, f["path"])
                f["base_lines"] = line_count(old) if old is not None else None
    commits, count = commit_list(base, head)
    if count > MAX_COMMITS:
        limitations.append("%d commits; the last %d are listed." % (count, MAX_COMMITS))
    lines = totals["additions"] + totals["deletions"]
    dirty = not args.head and bool((git_try("status", "--porcelain", "--untracked-files=no") or "").strip())
    if dirty:
        limitations.append("The work tree has uncommitted changes, which are no part of the commit compared.")
    # What GitHub, gh and the producers say is cleaned before it is kept, not only where it is
    # shown: facts.json is saved to origin with the run's state (fidfab-state).
    scrub = Scrub(os.getcwd())
    repo = repository()
    earlier, since = earlier_checks(store, pr, repo, base, tree)
    check_facts = checks(pr, tree, moment(since), earlier=earlier)
    if moment(since):
        check_facts["since"] = since
    if pr is not None:
        check_facts["read_at"] = read_at
    if pr is None:
        check_facts["unavailable"] = scrub("no pull request was read: " + (why if why != "none" else "the branch has none"))
    produced, notes = evidence(store, base, head, args.evidence or os.environ.get("FIDFAB_SUMMARY_EVIDENCE", "").lower() == "true", scrub)
    limitations = [scrub(x) for x in limitations + notes]
    facts = {
        "schema": FACTS_SCHEMA,
        "tool": {"name": "fidfab-pr-summary", "version": VERSION},
        "collected_at": now(),
        "repository": repo,
        "pull_request": {"number": pr["number"], "url": pr.get("url"), "head": pr.get("headRefOid"),
                         "base_ref": pr.get("baseRefName")} if pr else None,
        "comparison": {"kind": kind, "base_ref": base_ref, "base": {"sha": base, "tree": tree_of(base)},
                       "head": {"sha": head, "tree": tree, "branch": current_branch() if not args.head else ""},
                       "dirty": dirty},
        "totals": totals,
        "classification": {
            "docs_only": bool(files) and all(file_kind(f["path"], f["binary"]) == "docs" for f in files),
            "binary_only": bool(files) and all(f["binary"] for f in files),
            "deletions_only": bool(files) and all(f["status"] == "deleted" for f in files),
            "large": len(files) > LARGE_FILES or lines > LARGE_LINES},
        "commits": commits,
        "files": listed,
        # The run's records are about the code in the checkout: none for a commit with other code.
        "records": records() if tree == tree_of("HEAD") else [],
        "checks": check_facts,
        "evidence": produced,
        "limitations": limitations,
    }
    write_json(store.path("facts.json"), facts)
    for stale in ("summary.json", "validation.md"):
        if os.path.exists(store.path(stale)):
            os.remove(store.path(stale))
    state = store.state()
    # dry_run: a dry run sets it after this, and nothing publishes its summary unasked (settle, plan).
    state.update(schema=STATE_SCHEMA, tree=tree, base=base, base_ref=base_ref, kind=kind, evaluated=head,
                 attempts=0, author="", dry_run=False, facts_sha256=file_digest(store.path("facts.json")))
    state.pop("checks_read", None)  # these facts are the latest reading of the checks, the last one's included
    store.save_state(state)
    print("facts collected: %d files (+%d -%d) between %s and %s; %d checks, %d records, %d producers -> %s"
          % (totals["files"], totals["additions"], totals["deletions"], base[:12], head[:12],
             len(check_facts["items"]), len(facts["records"]), len(produced), store.path("facts.json")))
    return facts


# --------------------------------------------------------------------------------------------
# check: the summary against its schema and the facts
# --------------------------------------------------------------------------------------------

def evidence_index(facts):
    index = {}
    for f in facts["files"]:
        index[f["id"]] = {"type": "file", "file": f}
        for hunk in f.get("hunks", []):
            index[hunk["id"]] = {"type": "hunk", "file": f, "hunk": hunk}
    for c in facts["commits"]:
        index[c["id"]] = {"type": "commit", "commit": c}
    for r in facts["records"]:
        index[r["id"]] = {"type": "record", "record": r, "status": r["status"]}
    for c in facts["checks"]["items"]:
        index[c["id"]] = {"type": "check", "check": c, "status": c["status"]}
    for e in facts["evidence"]:
        index[e["id"]] = {"type": "evidence", "evidence": e, "status": e["status"]}
    return index


def status_of(statuses):
    """What several pieces of evidence say together: the worst of them."""
    for status in ("failed", "stale", "unknown", "unavailable"):
        if status in statuses:
            return status
    return "skipped" if all(s == "skipped" for s in statuses) else "passed"


def strings(value, at="$"):
    if isinstance(value, str):
        yield at, value
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from strings(item, "%s[%d]" % (at, i))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from strings(item, "%s.%s" % (at, key))


def validate(summary, facts):
    """Every way the summary does not hold to its schema or to the facts, as sentences."""
    schema = read_json(SCHEMA_FILE)
    if schema is None:
        raise Fail("the schema %s cannot be read" % SCHEMA_FILE)
    errors = schema_errors(summary, schema, schema)
    if errors:
        return errors[:40]
    for at, text in strings(summary):
        if CONTROL.search(text):
            errors.append("%s: holds a control or text-direction character" % at)
        if SURROGATE.search(text):  # no report could be written of it
            errors.append("%s: holds a lone surrogate, which is not Unicode text" % at)
    index = evidence_index(facts)
    base, head = facts["comparison"]["base"]["sha"], facts["comparison"]["head"]["sha"]

    def cited(ids, at, needed):
        for i in ids:
            if i not in index:
                errors.append("%s: cites %s, which facts.json does not have" % (at, i))
        if needed and not ids:
            errors.append("%s: %s, yet cites no evidence" % (at, needed))

    def claim(item, at):
        cited(item["evidence"], at, None if item["basis"] == "unverified" else "its basis is \"%s\"" % item["basis"])

    def located(path, at, side="head", lines=False):
        """Whether the path is a file of the commit; with lines, its text, read only where it has
        some (not of a binary file, which may be large)."""
        if not relative(path):
            errors.append("%s: %s is not a path inside the repository" % (at, path))
            return None
        if re.search(r"[\r\n\t]", path):  # git takes them in a name; a report cannot show it as one
            errors.append("%s: %r holds a line break or a tab; name the file in a change instead" % (at, path))
            return None
        sha = head if side == "head" else base
        if not present(sha, path):
            errors.append("%s: %s is not a file in the %s commit" % (at, path, side))
            return None
        if not lines:
            return True
        if binary_blob(sha, path):
            errors.append("%s: %s is a binary file, which has no lines to point at" % (at, path))
            return None
        return blob(sha, path)

    claim(summary["purpose"], "$.purpose")
    for n, change in enumerate(summary["changes"]):
        claim(change, "$.changes[%d]" % n)
    for n, item in enumerate(summary["attention"]):
        at = "$.attention[%d]" % n
        cited(item["evidence"], at, None)
        if located(item["path"], at) is None and "file:" + item["path"] in index and \
                index["file:" + item["path"]]["file"]["status"] == "deleted":
            errors[-1] += " (the change deletes it: name it in a tour step with \"side\": \"base\", or in a change)"
    diagram = summary["diagram"]
    if diagram:
        ids = [node["id"] for node in diagram["nodes"]]
        for i in sorted({i for i in ids if ids.count(i) > 1}):
            errors.append("$.diagram.nodes: the id %s is used twice" % i)
        for n, node in enumerate(diagram["nodes"]):
            cited(node["evidence"], "$.diagram.nodes[%d]" % n,
                  None if node["kind"] == "context" else "it is shown as %s" % node["kind"])
            if not node["label"].strip():
                errors.append("$.diagram.nodes[%d]: the label is blank" % n)
        seen = set()
        for n, edge in enumerate(diagram["edges"]):
            at = "$.diagram.edges[%d]" % n
            for end in ("from", "to"):
                if edge[end] not in ids:
                    errors.append("%s: \"%s\" is %s, which is no node" % (at, end, edge[end]))
            if edge["from"] == edge["to"]:
                errors.append("%s: leads from %s to itself" % (at, edge["from"]))
            if (edge["from"], edge["to"]) in seen:
                errors.append("%s: a second edge from %s to %s" % (at, edge["from"], edge["to"]))
            seen.add((edge["from"], edge["to"]))
        linked = {e["from"] for e in diagram["edges"]} | {e["to"] for e in diagram["edges"]}
        for i in ids:
            if i not in linked:
                errors.append("$.diagram.nodes: %s has no edge" % i)
        if all(node["kind"] == "context" for node in diagram["nodes"]):
            errors.append("$.diagram: every node is context; a diagram shows what the change adds, changes or removes")
    tour = summary["tour"]
    if tour and len(tour) < 3:
        errors.append("$.tour: %d steps; a tour has three to six, or none where the change does not warrant one" % len(tour))
    for n, step in enumerate(tour):
        at = "$.tour[%d]" % n
        cited(step["evidence"], at, None)
        side = step.get("side", "head")
        text = located(step["path"], at, side, lines=True)
        if text is None:
            continue
        count = line_count(text)
        if step["end_line"] < step["start_line"]:
            errors.append("%s: end_line is before start_line" % at)
        elif step["end_line"] > count:
            errors.append("%s: lines %d-%d, but %s has %d lines in the %s commit"
                          % (at, step["start_line"], step["end_line"], step["path"], count, side))
        elif step["end_line"] - step["start_line"] >= MAX_SPAN:
            errors.append("%s: points at more than %d lines; point at the part that matters" % (at, MAX_SPAN))
    reported = set()
    for n, row in enumerate(summary["verification"]):
        at = "$.verification[%d]" % n
        cited(row["evidence"], at, None)
        found = [index[i].get("status", "unknown") for i in row["evidence"] if i in index]
        if len(found) != len(row["evidence"]):
            continue
        if not found:
            if row["status"] not in ("unknown", "unavailable"):
                errors.append("%s: \"%s\" without evidence; a check nothing was collected for is unknown or unavailable"
                              % (at, row["status"]))
            continue
        says = status_of(found)
        if row["status"] != says:
            errors.append("%s: \"%s\", but its evidence says \"%s\" (%s)" % (
                at, row["status"], says, ", ".join("%s: %s" % (i, index[i].get("status", "no status, so unknown"))
                                                   for i in row["evidence"])))
        reported.update(i for i in row["evidence"] if index[i].get("status") == "failed")
    for i, entry in index.items():
        if entry.get("status") == "failed" and i not in reported:
            errors.append("$.verification: %s failed and no row cites it; a failure is always shown" % i)
    # A table that shows none of what was collected says that nothing was (render).
    verdicts = ("check", "evidence", "record")
    collected = sum(1 for entry in index.values() if entry["type"] in verdicts)
    if collected and not any(index.get(i, {}).get("type") in verdicts for row in summary["verification"] for i in row["evidence"]):
        errors.append("$.verification: no row cites a check, a producer's result or a review record, though facts.json "
                      "holds %d; the table shows what was collected" % collected)
    if len(json.dumps(summary).encode()) > MAX_SUMMARY_BYTES:
        errors.append("$: larger than %d KiB" % (MAX_SUMMARY_BYTES // 1024))
    return errors[:40]


def row_label(ids, index):
    """A verification row's name in words of ours, from the evidence it cites."""
    if len(ids) == 1:
        e = index[ids[0]]
        if e["type"] == "check":
            return ("GitHub check: " + e["check"]["name"])[:100]
        if e["type"] == "evidence":
            return ("Evidence: " + e["evidence"]["title"])[:100]
    kinds = {index[i]["type"] for i in ids}
    return "%s (%d)" % ("GitHub checks" if kinds == {"check"} else "Evidence" if kinds == {"evidence"} else "Evidence cited", len(ids))


def latest_checks(state, facts):
    """GitHub's checks as last read for the comparison the facts describe (publish keeps each
    reading in the state, `checks_read`), else as the facts have them. A reading is kept there
    whether or not it changed what the facts say: the facts stay those the summary was written
    against, and a reading the summary could not show (a failure published from the facts
    alone) is not saved in them. It is of the facts it was read against (facts_key): of the
    comparison they describe, and later than their checks. collect, whose facts are a reading of
    their own, drops it."""
    kept = state.get("checks_read")
    if isinstance(kept, dict) and kept.get("facts") == facts_key(facts) \
            and isinstance(kept.get("checks"), dict) and isinstance(kept.get("checks").get("items"), list):
        return kept["checks"]
    return facts["checks"]


def facts_key(facts):
    """Which facts a reading of the checks kept in the state was made against: their comparison
    and their checks."""
    return hashlib.sha256(json.dumps([facts["comparison"], facts["checks"]], sort_keys=True).encode()).hexdigest()


def cutoff(read, facts, pr):
    """The time before which a cancelled run of the pull request's head is not counted (checks()),
    from `read`, the last reading of the checks for the facts. Where that reading was of another
    head, the head now was not the head then: a run of it cancelled before that is of an earlier
    time it was. That time is kept with the checks read for this head, so that the next reading
    agrees. The last reading, not the facts': a head read with the same results is a head seen
    all the same."""
    if not read.get("commit") or pr is None:
        return None
    return read.get("since") if pr.get("headRefOid") == read["commit"] else read.get("read_at") or facts.get("collected_at")


def earlier_checks(store, pr, repo, base, tree):
    """For collect: the checks last read for the comparison it describes again (the same
    repository, pull request, base and tree; a summary written anew for the next checkpoint),
    and the cutoff of that reading. A check read for another head, which GitHub does not list
    yet for this one, then stands as it was last read, failures included, as it does where
    publish binds a summary again. Nothing, where the facts are not this helper's
    (facts_changed)."""
    old, state = read_json(store.path("facts.json")), store.state()
    if pr is None or not isinstance(old, dict) or old.get("schema") != FACTS_SCHEMA or facts_changed(store, state):
        return (), None
    c = old.get("comparison") or {}
    if old.get("repository") != repo or (old.get("pull_request") or {}).get("number") != pr.get("number") \
            or (c.get("base") or {}).get("sha") != base or (c.get("head") or {}).get("tree") != tree:
        return (), None
    read = latest_checks(state, old)
    # Of the head itself GitHub lists every run it has (the rollup keeps them): only a check read
    # for another head with this tree can be missing from what it lists now. One read stale, for
    # a head with other code, says nothing of this tree.
    return [i for i in read["items"] if i.get("commit") not in (None, pr.get("headRefOid")) and i["status"] != "stale"], \
        cutoff(read, old, pr)


def refreshed(facts, summary, pr, head, latest=None):
    """The facts and the summary for a commit that has the tree they describe, some time after
    they were written: GitHub's checks as they are now, the commits as they are now (a history
    rewrite keeps the tree and replaces them), and of the summary what follows from those by
    rule and needs no author. The status of a verification row is what its evidence says now,
    and where its evidence changed, its name and note are ours, not the author's; a check
    GitHub did not have when the summary was written, or one that failed since and no
    row cites, gets a row; a commit the branch no longer has is cited no more. A check whose
    status changed and that the summary cites outside the table is something it lacks: its
    author's words there were of the earlier reading. A summary written
    from the facts alone is written from them again. `latest` is the last reading of the checks
    (latest_checks): what a check not listed now stands as, and when the head was last seen.
    Returns both, what the summary then lacks (where that is anything, the two are used as they
    were, or the summary is written again), and this reading of the checks, for the state, or
    None where GitHub's checks could not be read."""
    new, s = json.loads(json.dumps(facts)), json.loads(json.dumps(summary))
    try:
        from_facts = summary == fallback(facts)
    except Fail:
        from_facts = False
    comparison = facts["comparison"]
    seen = lambda value: ([(i["id"], i["status"], i["detail"]) for i in value["items"]], value.get("omitted"))  # noqa: E731
    read = latest or facts["checks"]
    since = cutoff(read, facts, pr)
    # GitHub lists the checks of the head alone, and none yet of a head pushed seconds before (a
    # checkpoint): a check read for an earlier head and not listed now stands as it was read.
    # Weighed against every check GitHub lists, before the bound: one past it is listed still.
    cited = {i for item in [s["purpose"]] + s["changes"] + s["attention"] + s["tour"] + s["verification"] +
             (s["diagram"]["nodes"] if s["diagram"] else []) for i in item["evidence"]}
    now_checks = checks(pr, comparison["head"]["tree"], moment(since), earlier=read["items"], cited=cited)
    observed = None if "unavailable" in now_checks else dict(now_checks, read_at=now(), **({"since": since} if moment(since) else {}))
    added = []
    if observed and seen(now_checks) != seen(facts["checks"]):
        known = {i["id"] for i in facts["checks"]["items"]}
        in_rows = {i for row in s["verification"] for i in row["evidence"]}
        added = [i for i in now_checks["items"] if i["id"] not in in_rows and (i["id"] not in known or i["status"] == "failed")]
        new["checks"] = dict(now_checks, read_at=now(), **({"since": since} if moment(since) else {}))
    commits, _ = commit_list(comparison["base"]["sha"], head)
    if [c["sha"] for c in commits] != [c["sha"] for c in facts["commits"]]:
        new["commits"] = commits
    index = evidence_index(new)
    gone = {i for i in evidence_index(facts) if i.startswith("commit:")} - set(index)
    for item in [s["purpose"]] + s["changes"] + s["attention"] + s["tour"] + s["verification"] + \
            (s["diagram"]["nodes"] if s["diagram"] else []):
        item["evidence"] = [i for i in item["evidence"] if i not in gone]
    # A row whose evidence says something else now than when its author wrote it keeps none of
    # the author's words: they were of the earlier reading ("the build passed" over a failure).
    # Its name and note are ours, from the facts; a group of the checks reported later keeps its
    # name, which says no status.
    before = evidence_index(facts)
    for row in s["verification"]:
        found = [index[i].get("status", "unknown") for i in row["evidence"] if i in index]
        if found and len(found) == len(row["evidence"]):
            status = status_of(found)
            if any(before.get(i, {}).get("status") != index[i].get("status") for i in row["evidence"]):
                if not re.fullmatch(r"GitHub checks reported later( \(\d+\))?", row["check"]):
                    row["check"] = row_label(row["evidence"], index)
                row["note"] = ("Its evidence was read again after the summary was written, and says %s (the row said %s). "
                               "The summary's own words for this row, of the earlier reading, are not shown." % (status, row["status"]))
            row["status"] = status
    if from_facts:  # written from the facts alone: written again from them, statuses and groups anew
        again = fallback(new)
        return new, again, validate(again, new), observed
    # A check cited outside the table ("the build passes", in a change) whose status changed: the
    # author's words there were of the earlier reading, and no rule writes them again. The
    # summary lacks this reading: it is written anew, and the facts alone stand in meanwhile.
    told = ["%s: cites %s, which says %s now, not %s as when the summary was written"
            % (at, i, index[i]["status"], before.get(i, {}).get("status", "nothing"))
            for at, item in explained(s) for i in item["evidence"]
            if i.startswith("check:") and i in index and before.get(i, {}).get("status") != index[i]["status"]]
    note = "Reported by GitHub after the summary was written."
    each = [{"check": ("GitHub check: " + i["name"])[:100], "status": i["status"], "evidence": [i["id"]], "note": note}
            for i in added]
    # A group's name says no status: the next reading of the checks may change it.
    grouped = sorted([{"check": "GitHub checks reported later", "status": status, "evidence": ids[k:k + 12], "note": note}
                      for status in STATUSES for ids in [[i["id"] for i in added if i["status"] == status]]
                      for k in range(0, len(ids), 12)], key=lambda row: row["status"] != "failed")
    for n, row in enumerate(grouped if len(grouped) > 1 else []):
        row["check"] += " (%d)" % (n + 1)
    # A row for each check where they fit, else one for each status, a failure first. A failure
    # is always shown: where the table has no room for it, it takes the place of the last row
    # that shows none.
    while True:
        room = 16 - len(s["verification"])
        rows = each if len(each) <= room else grouped
        spare = [n for n, row in enumerate(s["verification"]) if row["status"] != "failed"]
        if sum(row["status"] == "failed" for row in rows) <= room or not spare:
            break
        del s["verification"][spare[-1]]
    s["verification"] += rows[:max(0, room)]
    return new, s, told + validate(s, new), observed


def explained(summary):
    """The parts of a summary in its author's words alone, each with where it is: all but the
    verification table, whose statuses and words refreshed() writes again by rule."""
    yield "$.purpose", summary["purpose"]
    for key in ("changes", "attention", "tour"):
        for n, item in enumerate(summary[key]):
            yield "$.%s[%d]" % (key, n), item
    for n, node in enumerate(summary["diagram"]["nodes"] if summary["diagram"] else []):
        yield "$.diagram.nodes[%d]" % n, node


def facts_changed(store, state):
    """Whether facts.json is other than this helper last wrote it (collect, publish), whose
    digest the state keeps. The explain agent may write in this directory, and a summary is held
    to the facts: a model that "corrected" a fact (a failure, a status) in place of its row would
    have the summary it wrote pass. A guard against that mistake, not against an agent set on
    it, which can write the state as well, and has the run's token anyway."""
    return file_digest(store.path("facts.json")) != state.get("facts_sha256")


FACTS_CHANGED = "%s is not as this helper wrote it (its digest is not the one state.json keeps); the explain " \
                "stage writes summary.json alone. Run `fidfab-pr-summary collect` again"


def load(store, need_summary=True):
    facts = read_json(store.path("facts.json"))
    if not isinstance(facts, dict) or facts.get("schema") != FACTS_SCHEMA:
        raise Fail("no facts in %s; run `fidfab-pr-summary collect` first" % store.path("facts.json"))
    if facts_changed(store, store.state()):
        raise Fail(FACTS_CHANGED % store.path("facts.json"))
    summary = read_json(store.path("summary.json"))
    if need_summary and summary is None:
        raise Fail("no summary in %s, or it is not JSON" % store.path("summary.json"))
    return facts, summary


def fallback(facts):
    """A summary from the facts alone, for where no model wrote a valid one."""
    # The files with the most lines changed first; a copy of another changed file after its source.
    files = sorted(facts["files"], key=lambda f: ("same_as" in f, -(f["additions"] + f["deletions"])))
    totals, base, head = facts["totals"], facts["comparison"]["base"]["sha"], facts["comparison"]["head"]["sha"]
    if not files:
        raise Fail("no file differs between %s and %s: nothing to summarise" % (base[:12], head[:12]))

    def what(f):
        size = "binary" if f["binary"] else "+%d -%d lines" % (f["additions"], f["deletions"])
        # The file it is a copy of is named where the check takes its path (no control character)
        copy = "" if "same_as" not in f else " The same content as %s." % f["same_as"] \
            if not CONTROL.search(f["same_as"]) else " The same content as another changed file."
        return ("%s, %s.%s" % (f["status"].capitalize(), size, copy))[:500]

    # One row for each check and producer where they are few. Else one for each failure where
    # those fit, and for the others one for each status, so that the table stays inside the
    # schema's bound and no failure is left out of it or hidden in a group. A row's name may say
    # its status: publish writes this summary again from the facts whenever their statuses change.
    groups = (("GitHub check", facts["checks"]["items"]), ("Evidence", facts["evidence"]))
    one = lambda label, i: {"check": ("%s: %s" % (label, i.get("name", i.get("title", i["id"]))))[:100],  # noqa: E731
                            "status": i["status"], "evidence": [i["id"]]}
    grouped = lambda failed: [{"check": "%ss: %s" % (label, status), "status": status, "evidence": ids[k:k + 12]}  # noqa: E731
                              for label, items in groups for status in STATUSES if (status == "failed") == failed
                              for ids in [[i["id"] for i in items if i["status"] == status]] for k in range(0, len(ids), 12)]
    room = 16 - (1 if facts["records"] else 0)
    failures = [one(label, i) for label, items in groups for i in items if i["status"] == "failed"]
    if sum(len(items) for _, items in groups) <= 14:
        rows = [one(label, i) for label, items in groups for i in items]
    else:
        rest = grouped(False)
        rows = (failures if len(failures) + len(rest) <= room else grouped(True)) + rest
    rows = rows[:room]
    if facts["records"]:
        rows.append({"check": "Review records of the run", "status": "unknown",
                     "evidence": [r["id"] for r in facts["records"][:12]],
                     "note": "The records show that the reviews ran and how their findings were handled; they carry no verdict a machine can read."})
    citable = [f for f in files if len(f["id"]) <= 300 and not re.search(r"[\n\r\t]", f["id"]) and not CONTROL.search(f["id"])]
    changes = [{"title": f["path"][:100] if len(f["path"]) >= 3 else "File " + f["path"], "text": what(f), "basis": "observed",
                "evidence": [f["id"]], "kind": FILE_KIND[f["status"]]} for f in citable[:8]]
    return {
        "schema": SUMMARY_SCHEMA,
        "title": "Change summary from the collected facts",
        "overview": "%d %s between the base and the head commit (+%d -%d lines). No explanation was written "
                    "for this change, so this report lists what was collected: the files, the checks and the evidence."
                    % (totals["files"], "file differs" if totals["files"] == 1 else "files differ", totals["additions"], totals["deletions"]),
        "purpose": {"text": "Not established: no explanation of the change was written.", "basis": "unverified", "evidence": []},
        "changes": changes or [{"title": "Files changed", "text": "The files that differ have paths this summary cannot cite.",
                                "basis": "unverified", "evidence": [], "kind": "changed"}],
        "attention": [{"path": f["path"], "reason": "Among the files with the most lines changed.", "evidence": [f["id"]]}
                      for f in citable if f["status"] != "deleted" and (f["binary"] or f.get("lines") is not None)
                      and relative(f["path"])][:5],  # as check's `located` takes a path; changes cite the rest
        "diagram": None,
        "tour": [],
        "verification": rows,
        "limitations": ["No model wrote this summary: it holds the collected facts and no reading of them."],
    }


def check(store, args):
    store.prepare()
    state = store.state()
    if args.fallback:
        facts, _ = load(store, need_summary=False)
        summary = fallback(facts)
        left = validate(summary, facts)
        if left:
            raise Fail("the summary from the facts does not validate: " + left[0])
        write_json(store.path("summary.json"), summary)
        state.update(author="fallback")
        store.save_state(state)
        print("summary written from the facts alone -> %s" % store.path("summary.json"))
        return 0
    facts, summary = load(store, need_summary=False)
    if summary is None:
        errors = ["%s is missing or is not JSON" % store.path("summary.json")]
    else:
        errors = validate(summary, facts)
    if not errors:
        if os.path.exists(store.path("validation.md")):
            os.remove(store.path("validation.md"))
        if args.route or not state.get("author"):
            state.update(author=state.get("author") if state.get("author") == "file" else "model")
            store.save_state(state)
        print("summary valid: schema, evidence, paths, lines and statuses hold")
        if args.route:
            print(json.dumps({"preferred_next_label": "valid"}))
        return 0
    report = "# The summary does not hold yet\n\n`fidfab-pr-summary check` found:\n\n" + \
        "".join("- %s\n" % e for e in errors) + "\nCorrect `summary.json` and run `fidfab-pr-summary check` again.\n"
    if not args.route:
        sys.stderr.write("".join("%s\n" % e for e in errors))
        return 1
    write_text(store.path("validation.md"), report)
    state["attempts"] = int(state.get("attempts") or 0) + 1
    store.save_state(state)
    exhausted = state["attempts"] >= ATTEMPTS
    # No brace of the summary's text before the directive: the count alone, the list is in the file.
    print("summary not valid: %d finding%s in %s (attempt %d of %d)"
          % (len(errors), "" if len(errors) == 1 else "s", store.path("validation.md"), state["attempts"], ATTEMPTS))
    print(json.dumps({"preferred_next_label": "fallback" if exhausted else "invalid"}))
    return 0


# --------------------------------------------------------------------------------------------
# render: Markdown, Mermaid, SVG, HTML
# --------------------------------------------------------------------------------------------

def mermaid_text(text):
    """A label inside a quoted Mermaid string: letters, digits and plain punctuation as they
    are, everything else as the entity Mermaid reads (#NNN;), so no label ends its string.

    Nor is any of it Markdown: Mermaid 11 before 11.12 lexes every flowchart label with
    `marked` and draws "Unsupported markdown: list" (or `link`, `del`) for one that reads as
    such (11.4.1, 11.6.0 and 11.9.0, read in the published packages on 2026-12-20). So a
    `+`, `-` or digit that starts the label (a list: our marks `+ ` and `- `, a model's `2.`),
    every `_` and `~` (`__init__` in bold, `~~x~~` struck through) and the `:` of `://` and
    the `.` of `www.` (links) are entities too, which the lexer does not read as marks."""
    s = text.strip()
    plain = lambda n, c: (c.isalnum() or c in " .,:/()+=-'!?") and not (  # noqa: E731
        (n == 0 and (c in "+-" or c.isdigit())) or (c == ":" and s[n + 1:n + 3] == "//")
        or (c == "." and s[max(0, n - 3):n].lower() == "www"))
    return "".join(c if plain(n, c) else "#%d;" % ord(c) for n, c in enumerate(s))


MERMAID_LINES = [re.compile(p) for p in (
    r"flowchart TD",
    r"  n_[a-z][a-z0-9_]*\[\"[^\"`\n]*\"\]:::(added|changed|removed|context)",
    r"  n_[a-z][a-z0-9_]* (-->|==>|-\.->)(\|\"[^\"`|\n]*\"\|)? n_[a-z][a-z0-9_]*",
    r"  classDef (added|changed|removed|context) [a-z0-9:;. -]+",
)]


def edge_label(edge, clean):
    """What stands on an edge: its mark and its label, and for one without a label that is not
    context the word for its kind, so that no edge is told by its stroke alone."""
    if edge["kind"] == "context":
        return clean(edge.get("label", ""))
    return "%s %s" % (MARK[edge["kind"]], clean(edge["label"]) if edge.get("label") else edge["kind"])


def mermaid(diagram, clean):
    """The diagram as a Mermaid flowchart. Each line is one this function writes and nothing
    else: the last check holds that, since Mermaid's own parser is not at hand."""
    arrow = {"added": "==>", "changed": "-->", "removed": "-.->", "context": "-->"}
    lines = ["flowchart TD"]
    for node in diagram["nodes"]:
        mark = "" if node["kind"] == "context" else MARK[node["kind"]] + " "
        lines.append('  n_%s["%s"]:::%s' % (node["id"], mermaid_text(mark + clean(node["label"])), node["kind"]))
    for edge in diagram["edges"]:
        label = mermaid_text(edge_label(edge, clean))
        lines.append("  n_%s %s%s n_%s" % (edge["from"], arrow[edge["kind"]], '|"%s"|' % label if label else "", edge["to"]))
    lines += ["  classDef added stroke-width:3px", "  classDef changed stroke-dasharray:6 3",
              "  classDef removed stroke-dasharray:2 3", "  classDef context opacity:0.75"]
    for line in lines:
        if not any(p.fullmatch(line) for p in MERMAID_LINES):
            raise Fail("the diagram gave a Mermaid line outside the subset written here: %r" % line)
    return "\n".join(lines)


def svg(diagram, clean):
    """The diagram as a static SVG, drawn here: no renderer, no script, no font of its own.

    Nodes stand in rows by rank (the longest path from a node nothing leads to, an edge that
    closes a cycle aside), four to a row at most. An edge to the next row is a curve between
    the two boxes. Every other edge (one that skips rows, leads back up or stays in its row)
    runs in the gaps between the rows and in a lane beside them, down on the right and up on
    the left, so that no edge passes through a box. In a gap each of those has a line of its
    own, and below them each caption of a curve has one, so no two captions share a line.
    Kinds differ by the mark before the label and by the stroke, never by colour: everything
    is drawn in the colour of the text, light or dark."""
    nodes = diagram["nodes"]
    ids = [n["id"] for n in nodes]
    out = {i: [] for i in ids}
    for edge in diagram["edges"]:
        out[edge["from"]].append(edge["to"])
    state, order, back = {}, [], set()

    def visit(u):
        state[u] = 1
        for v in out[u]:
            if state.get(v) == 1:
                back.add((u, v))
            elif v not in state:
                visit(v)
        state[u] = 2
        order.append(u)

    for i in ids:
        if i not in state:
            visit(i)
    rank = {i: 0 for i in ids}
    for u in reversed(order):
        for v in out[u]:
            if (u, v) not in back:
                rank[v] = max(rank[v], rank[u] + 1)
    rows = []
    for r in sorted(set(rank.values())):
        members = [i for i in ids if rank[i] == r]
        rows += [members[k:k + 4] for k in range(0, len(members), 4)]
    row = {i: n for n, members in enumerate(rows) for i in members}
    labels = {}
    for node in nodes:
        mark = "" if node["kind"] == "context" else MARK[node["kind"]] + " "
        labels[node["id"]] = textwrap.wrap(mark + clean(node["label"]), 22, break_long_words=True)[:3] or ["?"]
    bw = max(120, min(220, int(max(len(line) for lines in labels.values() for line in lines) * 7.6) + 26))
    bh = 20 + 16 * max(len(lines) for lines in labels.values())
    gx, margin = 36, 16

    # The edges that need a way around, and the lines they take: gap g lies below row g (gap -1
    # above the first row); an edge leaves through the gap beside its source and arrives through
    # the gap beside its target.
    routed, lines, lanes = [], {}, {"right": 0, "left": 0}
    leaving, arriving = {}, {}
    for edge in diagram["edges"]:
        a, b = row[edge["from"]], row[edge["to"]]
        if b == a + 1:
            continue
        down = b > a
        g_out, g_in = (a, b - 1) if down else (a - 1, b)
        way = {"edge": edge, "down": down, "g_out": g_out, "g_in": g_in, "slot_out": lines.get(g_out, 0)}
        lines[g_out] = way["slot_out"] + 1
        if g_in == g_out:
            way["slot_in"], way["lane"] = way["slot_out"], None
        else:
            way["slot_in"] = lines.get(g_in, 0)
            lines[g_in] = way["slot_in"] + 1
            side = "right" if down else "left"
            way["lane"], lanes[side] = lanes[side], lanes[side] + 1
        way["n_out"] = leaving.setdefault((edge["from"], down), 0)
        leaving[(edge["from"], down)] += 1
        way["n_in"] = arriving.setdefault((edge["to"], down), 0)
        arriving[(edge["to"], down)] += 1
        routed.append(way)
    text_of = {id(e): edge_label(e, clean) for e in diagram["edges"]}
    ways, own = {id(way["edge"]): way for way in routed}, {}
    for edge in diagram["edges"]:  # the captions of the curves, each on a line below the routed ones
        if id(edge) not in ways and text_of[id(edge)]:
            own[id(edge)] = lines.get(row[edge["from"]], 0)
            lines[row[edge["from"]]] = own[id(edge)] + 1
    widest = max([len(t) for t in text_of.values()] + [0]) * 6.6 + 16
    content = max(max(len(members) for members in rows) * (bw + gx) - gx, widest)
    left = 14 + 12 * lanes["left"] if lanes["left"] else 0
    right = 14 + 12 * lanes["right"] if lanes["right"] else 0
    width = int(2 * margin + left + content + right)
    gap = {g: max(54, 28 + 16 * lines.get(g, 0)) for g in range(len(rows) - 1)}
    for g in (-1, len(rows) - 1):  # above the first row and below the last: only where an edge runs there
        gap[g] = 28 + 16 * lines[g] if lines.get(g) else 0
    top = {}  # the y where each row, and below it each gap, begins
    y = margin + gap[-1]
    for n in range(len(rows)):
        top[n] = y
        y += bh + gap[n]
    height = int(y + margin)
    # the y of line n in gap g: the lines are 16 apart and stand in the middle of their gap
    line = lambda g, n: (top[g] + bh if g >= 0 else margin) + (gap[g] - 16 * (lines[g] - 1)) / 2 + 16 * n  # noqa: E731
    pos = {}
    for n, members in enumerate(rows):
        x = margin + left + (content - (len(members) * (bw + gx) - gx)) / 2
        for k, i in enumerate(members):
            pos[i] = (x + k * (bw + gx), top[n])
    kinds = {n["id"]: n["kind"] for n in nodes}
    stroke = {"added": 'stroke-width="2.6"', "changed": 'stroke-width="1.6" stroke-dasharray="7 4"',
              "removed": 'stroke-width="1.6" stroke-dasharray="2 4"', "context": 'stroke-width="1" stroke-opacity="0.6"'}
    f = lambda v: ("%.1f" % v).rstrip("0").rstrip(".")  # noqa: E731
    parts = ['<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img" '
             'aria-labelledby="flow-title flow-desc" font-family="inherit" font-size="13">' % (width, height, width, height),
             '<title id="flow-title">%s</title>' % h(clean(diagram["title"])),
             '<desc id="flow-desc">%s</desc>' % h(clean(diagram["description"]))]
    captions = []

    def caption(x, y, text):
        if text:  # inside the drawing whatever its length, over the line it names
            half = len(text) * 3.3 + 4
            x = min(max(x, margin + half), width - margin - half)
            captions.append('<text class="lbl" x="%s" y="%s" text-anchor="middle" font-size="11.5" fill="currentColor">%s</text>'
                            % (f(x), f(y + 4), h(text)))

    def draw(path, tip, edge):
        parts.append('<path d="%s" fill="none" stroke="currentColor" stroke-linejoin="round" %s/>' % (path, stroke[edge["kind"]]))
        parts.append('<polygon points="%s" fill="currentColor"/>' % " ".join("%s,%s" % (f(px), f(py)) for px, py in tip))

    for edge in diagram["edges"]:
        (x1, y1), (x2, y2) = pos[edge["from"]], pos[edge["to"]]
        way = ways.get(id(edge))
        if way is None:  # to the next row: from the bottom of one box to the top of the other
            sx, sy, ex, ey = x1 + bw / 2, y1 + bh, x2 + bw / 2, y2 - 8
            mid = (sy + ey) / 2
            draw("M%s %sC%s %s %s %s %s %s" % (f(sx), f(sy), f(sx), f(mid), f(ex), f(mid), f(ex), f(ey)),
                 [(ex - 4.5, ey), (ex + 4.5, ey), (ex, ey + 8)], edge)
            if id(edge) in own:  # the caption where the curve crosses its line: the t of that height, by halving
                at, lo, hi = line(row[edge["from"]], own[id(edge)]), 0.0, 1.0
                for _ in range(24):
                    t = (lo + hi) / 2
                    lo, hi = (t, hi) if sy * (1 - t) ** 3 + 3 * mid * t * (1 - t) + ey * t ** 3 < at else (lo, t)
                caption(sx * (1 - t) ** 2 * (1 + 2 * t) + ex * t * t * (3 - 2 * t), at, text_of[id(edge)])
            continue
        sign = 1 if way["down"] else -1  # down: out of the bottom, on the right half; up: out of the top, on the left
        sx = x1 + bw / 2 + sign * min(bw / 4 + 9 * way["n_out"], bw / 2 - 8)
        ex = x2 + bw / 2 + sign * min(bw / 4 + 9 * way["n_in"], bw / 2 - 8)
        sy = y1 + bh if way["down"] else y1
        ey = y2 - 8 if way["down"] else y2 + bh + 8
        line_out, line_in = line(way["g_out"], way["slot_out"]), line(way["g_in"], way["slot_in"])
        if way["lane"] is None:
            path = "M%s %sV%sH%sV%s" % (f(sx), f(sy), f(line_out), f(ex), f(ey))
            caption((sx + ex) / 2, line_out, text_of[id(edge)])
        else:
            lane = margin + left + content + 14 + 12 * way["lane"] if way["down"] else margin + left - 14 - 12 * way["lane"]
            path = "M%s %sV%sH%sV%sH%sV%s" % (f(sx), f(sy), f(line_out), f(lane), f(line_in), f(ex), f(ey))
            caption((sx + lane) / 2, line_out, text_of[id(edge)])
        tip = [(ex - 4.5, ey), (ex + 4.5, ey), (ex, ey + 8)] if way["down"] else [(ex - 4.5, ey), (ex + 4.5, ey), (ex, ey - 8)]
        draw(path, tip, edge)
    for node in nodes:
        x, y = pos[node["id"]]
        text = labels[node["id"]]
        parts.append('<rect x="%s" y="%s" width="%d" height="%d" rx="6" fill="none" stroke="currentColor" %s/>'
                     % (f(x), f(y), bw, bh, stroke[kinds[node["id"]]]))
        first = y + bh / 2 - (len(text) - 1) * 8 + 4.5
        for n, line in enumerate(text):
            parts.append('<text x="%s" y="%s" text-anchor="middle" fill="currentColor"%s>%s</text>' % (
                f(x + bw / 2), f(first + n * 16),
                ' text-decoration="line-through"' if kinds[node["id"]] == "removed" else "", h(line)))
    return "".join(parts + captions) + "</svg>"


CSS = """
:root{color-scheme:light dark;--fg:#1f2328;--muted:#59636e;--bg:#fff;--panel:#f6f8fa;--line:#d1d9e0;--link:#0969da}
@media (prefers-color-scheme:dark){:root{--fg:#f0f6fc;--muted:#9198a1;--bg:#0d1117;--panel:#151b23;--line:#3d444d;--link:#4493f8}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:58rem;margin:0 auto;padding:1.5rem 1.25rem 3rem}
h1{font-size:1.55rem;line-height:1.25;margin:.2rem 0 .8rem}
h2{font-size:1.12rem;margin:2rem 0 .6rem;padding-bottom:.3rem;border-bottom:1px solid var(--line)}
h3{font-size:1rem;margin:1.1rem 0 .3rem}
p{margin:.5rem 0}
a{color:var(--link)}
code,pre{font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
code{background:var(--panel);border-radius:4px;padding:.08em .3em;overflow-wrap:anywhere}
pre{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:.6rem .75rem;overflow-x:auto;margin:.5rem 0}
pre code{background:none;padding:0}
.kicker,.muted,figcaption,.note{color:var(--muted);font-size:.86rem}
dl.meta{display:grid;grid-template-columns:max-content 1fr;gap:.15rem .9rem;margin:.6rem 0;font-size:.9rem}
dl.meta dt{color:var(--muted)}
dl.meta dd{margin:0}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.5rem 0}
th,td{border:1px solid var(--line);padding:.35rem .55rem;text-align:left;vertical-align:top}
th{background:var(--panel);font-weight:600}
.tag,.st,.basis{display:inline-block;border:1px solid currentColor;border-radius:4px;padding:0 .4em;font:600 11.5px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:nowrap}
.tag.added{border-width:2px}
.tag.changed{border-style:dashed}
.tag.removed{border-style:dotted;text-decoration:line-through}
.tag.context,.basis{color:var(--muted)}
.basis.unverified{border-style:dashed;color:var(--fg)}
.st.failed{border-width:2px}
.st.skipped,.st.unavailable,.st.unknown,.st.stale{border-style:dashed}
ol.tour,ul.changes{padding-left:1.3rem}
ol.tour li,ul.changes li{margin:.7rem 0}
figure{margin:.8rem 0}
.flow{border:1px solid var(--line);border-radius:6px;padding:.75rem;overflow-x:auto}
.flow svg{max-width:100%;height:auto;display:block;margin:0 auto}
.flow text.lbl{paint-order:stroke;stroke:var(--bg);stroke-width:5px;stroke-linejoin:round}
.pair{display:flex;flex-wrap:wrap;gap:.75rem}
.pair figure{flex:1 1 16rem;margin:0}
.pair img{max-width:100%;border:1px solid var(--line);border-radius:4px}
.ln{color:var(--muted);user-select:none}
footer{margin-top:2.2rem;padding-top:.7rem;border-top:1px solid var(--line)}
""".strip()


class Report:
    """One summary of one comparison, rendered three ways. `pin` is the commit every link and
    every name of the head uses: it has the tree the facts describe."""

    def __init__(self, store, facts, summary, pin, author=""):
        self.store, self.facts, self.summary, self.pin, self.author = store, facts, summary, pin, author
        self.scrub = Scrub((git_try("rev-parse", "--show-toplevel") or "").strip())
        self.clean = self.scrub
        self.index = evidence_index(facts)
        self.base = facts["comparison"]["base"]["sha"]
        self.repo = (facts.get("repository") or {}).get("url")
        self.files = {f["path"]: f for f in facts["files"]}
        self._blobs = {}

    # ---- what both formats say ----

    def url(self, kind, sha, path="", first=None, last=None):
        if not self.repo:
            return None
        if kind == "commit":
            return "%s/commit/%s" % (self.repo, sha)
        if kind == "compare":
            # Two dots: the two commits' trees, as collect compares them. Three would compare the
            # head with its merge base with the base, another diff where the base was named and
            # has commits of its own.
            return "%s/compare/%s..%s" % (self.repo, self.base, sha)
        anchor = "" if first is None else "#L%d" % first if first == last else "#L%d-L%d" % (first, last)
        return "%s/blob/%s/%s%s" % (self.repo, sha, urllib.parse.quote(path, safe="/"), anchor)

    def where(self, name):
        """The file's path as a report may name it: inside the checkout, else its name alone."""
        return self.store.path(name) if not os.path.isabs(self.store.dir) else name

    def side_commit(self, side):
        return self.pin if side == "head" else self.base

    def shown(self, evidence_id):
        """An id as a report shows it. A check's id holds its name as GitHub gives it, so it goes
        through the credential filter as any text does; the facts keep it whole, for lookup."""
        return self.scrub.line(evidence_id)

    def failed_in(self, row):
        """The names of the failed evidence a row cites, where it cites more than one: a row of
        several checks says which of them failed."""
        if len(row["evidence"]) < 2:
            return ""
        names = []
        for i in row["evidence"]:
            e = self.index.get(i, {})
            if e.get("status") == "failed":
                names.append(self.clean((e.get("check") or {}).get("name") or (e.get("evidence") or {}).get("title") or i))
        return ", ".join(names[:5]) + (" and %d more" % (len(names) - 5) if len(names) > 5 else "")

    def path_kind(self, path, side="head"):
        f = self.files.get(path)
        return "removed" if side == "base" and f and f["status"] == "deleted" else FILE_KIND[f["status"]] if f else "context"

    def compared(self):
        c = self.facts["comparison"]
        if c["kind"] == "merge-base":
            return "the merge base of the head with `%s`" % c["base_ref"]
        shown = re.fullmatch(r"[A-Za-z0-9._/~^-]{1,80}", c["base_ref"]) and not c["base"]["sha"].startswith(c["base_ref"])
        named = " (`%s`)" % c["base_ref"] if shown else ""
        return "a base named for this report%s, not the merge base" % named

    def says(self, evidence_id):
        """What one piece of evidence is, in words of ours."""
        e = self.index.get(evidence_id)
        if e is None:
            return "not among the facts"
        if e["type"] == "file":
            f = e["file"]
            return "%s, %s%s" % (f["status"], "binary" if f["binary"] else "+%d -%d lines" % (f["additions"], f["deletions"]),
                                 "; the same content as %s" % self.clean(f["same_as"]) if "same_as" in f else "")
        if e["type"] == "hunk":
            k = e["hunk"]
            return "lines %d-%d of the head" % (k["start"], k["start"] + k["lines"] - 1) if k["lines"] else \
                "%d lines removed at line %d of the base" % (k["base_lines"], k["base_start"])
        if e["type"] == "commit":
            return "commit: " + self.clean(e["commit"]["subject"])
        if e["type"] == "record":
            return "review record of the run, %d lines; shows that the stage ran, not a verdict" % e["record"]["lines"]
        if e["type"] == "check":
            c = e["check"]
            return "GitHub check, %s" % self.clean(c["detail"])
        p = e["evidence"]
        return "%s producer, %s%s" % (p["kind"], p["status"], ": " + self.clean(p["reason"]) if p.get("reason") else "")

    def excerpt(self, step):
        """The lines a tour step points at, as they are in the commit: (number, text) pairs."""
        side = step.get("side", "head")
        key = (side, step["path"])
        if key not in self._blobs:
            text = blob(self.side_commit(side), step["path"]) or ""
            # The lines of each private key's block, by the block: scrubbed one by one, its
            # lines after the first would be shown.
            keys = {}
            for n, m in enumerate(KEY_BLOCK.finditer(text)):
                for i in range(text.count("\n", 0, m.start()), text.count("\n", 0, m.end()) + 1):
                    keys[i] = n
            self._blobs[key] = (text.split("\n"), keys)
        all_lines, keys = self._blobs[key]
        lines = all_lines[step["start_line"] - 1:step["end_line"]]
        shown, blocks = [], set()
        for n, line in enumerate(lines[:MAX_EXCERPT]):
            i = step["start_line"] - 1 + n
            if i in keys:
                blocks.add(keys[i])
                shown.append((i + 1, "[redacted]"))
            else:
                shown.append((i + 1, self.scrub.line(line.rstrip("\r"), code=True).expandtabs(4)[:200]))
        self.scrub.count += len(blocks)
        return shown, max(0, len(lines) - MAX_EXCERPT)

    def limitations(self):
        """The summary's own, the collector's, and those the facts imply."""
        out = [self.clean(x) for x in self.summary["limitations"]] + [self.clean(x) for x in self.facts["limitations"]]
        cls, checks_ = self.facts["classification"], self.facts["checks"]
        if cls["large"]:
            out.append("A large change (%d files, %d lines changed): the summary follows its main thread, not every file."
                       % (self.facts["totals"]["files"], self.facts["totals"]["additions"] + self.facts["totals"]["deletions"]))
        if checks_.get("truncated"):
            out.append(self.omitted_checks() + " Failed and running checks are listed before the others.")
        if checks_.get("unavailable"):
            out.append("GitHub's checks were not read (%s)." % self.clean(checks_["unavailable"]))
        elif not checks_["items"]:
            out.append("GitHub reported no checks for the head when the facts were collected.")
        if self.summary["diagram"]:
            out.append("The diagram's edges are the author's reading of the code. Checked: each node cites evidence "
                       "that exists; not checked: that the relation an edge shows holds.")
        if self.scrub.count:
            out.append("Taken out of this report: %d string%s that read like a credential."
                       % (self.scrub.count, "" if self.scrub.count == 1 else "s"))
        seen, unique = set(), []
        for item in out:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        return unique

    def omitted_checks(self):
        c = self.facts["checks"]
        tally = ", ".join("%d %s" % (n, status) for status, n in (c.get("omitted") or {}).items())
        return "GitHub reported %d check%s more than the %d listed here, which no row shows%s." % (
            c["truncated"], "" if c["truncated"] == 1 else "s", len(c["items"]), ": " + tally if tally else "")

    def counts(self):
        tally = {}
        for row in self.summary["verification"]:
            tally[row["status"]] = tally.get(row["status"], 0) + 1
        return [(s, tally[s]) for s in STATUSES if s in tally]

    def written_by(self):
        return {"model": "a model, from the facts and the diff", "fallback": "this helper, from the facts alone (no model)",
                "file": "a file given to the dry run"}.get(self.author, "not recorded")

    # ---- the section of the description ----

    def description(self, artifact=None, refused="", stale=""):
        """The section of the description; `stale`, where it is out of date, says why."""
        s, clean, facts = self.summary, self.clean, self.facts
        totals = facts["totals"]
        link = lambda sha: "[`%s`](%s)" % (sha[:12], self.url("commit", sha)) if self.repo else "`%s`" % sha[:12]  # noqa: E731

        failed = [row for row in s["verification"] if row["status"] == "failed"]

        def build(level, named=len(failed)):
            """At level 0 all of it; 1 without the diagram; 2 without the files to read first;
            3 without the overview as well. Of the failed rows the first `named` by name, the
            others counted: every one of them is in the full report."""
            out = [START, "## Change summary", ""]
            if stale:
                out += [STALE + " " + stale, ""]
            out += [md(clean(s["overview"])) if level < 3 else "The overview is in the full report.", "",
                    "Base %s (%s) to head %s: %d file%s, +%d -%d lines." % (
                        link(self.base), self.compared(), link(self.pin), totals["files"],
                        "" if totals["files"] == 1 else "s", totals["additions"], totals["deletions"]), ""]
            if s["attention"] and level < 2:
                out += ["**Read first**", ""]
                for item in s["attention"][:5]:
                    target = self.url("blob", self.pin, item["path"])
                    name = "[%s](%s)" % (md_code(item["path"]), target) if target else md_code(item["path"])
                    symbol = " (%s)" % md_code(clean(item["symbol"])) if item.get("symbol") else ""
                    out.append("- %s%s: %s" % (name, symbol, md(clean(item["reason"]))))
                out.append("")
            if s["diagram"] and level < 1:
                # The title is on a line of its own: text inside the summary tag is HTML, where
                # the escapes of Markdown would show.
                out += ["<details><summary>Change flow</summary>", "", "**%s**" % md(clean(s["diagram"]["title"])), "",
                        "```mermaid", mermaid(s["diagram"], clean), "```", "", md(clean(s["diagram"]["description"])),
                        "", "Marks: `+` added, `~` changed, `-` removed, none for unchanged context.", "", "</details>", ""]
            counts = self.counts()
            if counts:
                # The time: settle writes no section for the checks' progress alone (beside_checks).
                read = ", GitHub's checks as read at %s" % md(facts["checks"].get("read_at") or facts["collected_at"]) \
                    if facts["checks"]["items"] else ""
                out.append("**Verification**, each status from collected evidence%s: %s."
                           % (read, ", ".join("%d %s" % (n, status) for status, n in counts)))
                for row in failed[:named]:
                    which = self.failed_in(row)
                    out.append("- failed: %s%s" % (md(clean(row["check"])), " (%s)" % md(which) if which else ""))
                if named < len(failed):
                    left = len(failed) - named
                    out.append("- %s%d %sfailed row%s, named in the full report" % ("and " if named else "", left, "more " if named else "",
                                                                                 "" if left == 1 else "s"))
            else:
                out.append("**Verification**: no evidence was collected, so nothing is claimed.")
            if facts["checks"].get("truncated"):
                out += ["", md(self.omitted_checks())]
            out.append("")
            # behind: GitHub has an earlier rendering of this code there, and did not take this one.
            behind = " That is an earlier rendering of the same code: GitHub did not take this one (%s), which is kept " \
                "where the summary was written (`%s`)." % (artifact["behind"], self.where("report.html")) \
                if artifact and artifact.get("behind") else ""
            if artifact and artifact.get("url"):
                kind = "the HTML report" if artifact["type"] == "embedded_html" else \
                    "the report as Markdown (GitHub did not take the HTML report%s)" % (": " + refused if refused else "")
                out.append("Full report: [`%s`](%s), %s with the diagram, the code tour and the evidence, among the pull "
                           "request's artifacts (shown to those who enabled **Pull Request Artifacts** under "
                           "**Feature preview**).%s" % (artifact["name"], artifact["url"], kind, behind))
            elif artifact:
                out.append("Full report: the artifact `%s` in the pull request's Artifacts tab.%s" % (artifact["name"], behind))
            else:
                out.append("The full report is not on the pull request%s; it is kept where the summary was written (`%s`)."
                           % (": " + refused if refused else "", self.where("report.html")))
            out += ["", "<sub>Written by fidfab from the diff between these two commits (`%s`). It describes no later commit.</sub>"
                    % SUMMARY_SCHEMA, END]
            return "\n".join(out)

        # As much as fits: the failed rows by name as far as they fit, the overview last.
        for level, named in [(0, len(failed)), (1, len(failed))] + [(2, n) for n in range(len(failed), -1, -1)] + [(3, 0)]:
            text = build(level, named)
            if len(text) <= MAX_DESCRIPTION:
                break
        return text

    # ---- the Markdown report ----

    def markdown(self):
        s, clean, facts = self.summary, self.clean, self.facts
        self.scrub.count = 0  # what this rendering takes out, which its limitations name
        totals, c = facts["totals"], facts["comparison"]
        code_link = lambda sha: "[`%s`](%s)" % (sha, self.url("commit", sha)) if self.repo else "`%s`" % sha  # noqa: E731
        ids = lambda items: ", ".join(md_code(self.shown(i)) for i in items) or "none"  # noqa: E731
        out = ["# %s" % md(clean(s["title"])), "",
               "| | |", "|---|---|",
               "| Repository | %s |" % ("<%s>" % self.repo if self.repo else "not on a host this report can link to"),
               "| Base | %s, %s |" % (code_link(self.base), self.compared()),
               "| Head | %s, tree `%s` |" % (code_link(self.pin), c["head"]["tree"]),
               "| Size | %d file%s, +%d -%d lines |" % (totals["files"], "" if totals["files"] == 1 else "s",
                                                      totals["additions"], totals["deletions"]),
               "", "## Overview", "", md(clean(s["overview"])), "",
               "**Why** (%s): %s Evidence: %s." % (BASIS[s["purpose"]["basis"]].lower(), md(clean(s["purpose"]["text"])),
                                                 ids(s["purpose"]["evidence"])),
               "", "## What changed", ""]
        for change in s["changes"]:
            out.append("- **[%s %s] %s** (%s). %s Evidence: %s." % (
                MARK[change["kind"]], change["kind"], md(clean(change["title"])), BASIS[change["basis"]].lower(),
                md(clean(change["text"])), ids(change["evidence"])))
        if s["diagram"]:
            out += ["", "## Change flow: %s" % md(clean(s["diagram"]["title"])), "", "```mermaid", mermaid(s["diagram"], clean),
                    "```", "", md(clean(s["diagram"]["description"])), "",
                    "Marks: `+` added, `~` changed, `-` removed, none for unchanged context."]
        if s["attention"]:
            out += ["", "## Where to look", "", "| File | Symbol | Why |", "|---|---|---|"]
            for item in s["attention"]:
                target = self.url("blob", self.pin, item["path"])
                out.append("| %s | %s | %s |" % (
                    "[%s](%s)" % (md_code(item["path"]), target) if target else md_code(item["path"]),
                    md_code(clean(item["symbol"])) if item.get("symbol") else "", md(clean(item["reason"]))))
        if s["tour"]:
            out += ["", "## Code tour", ""]
            for n, step in enumerate(s["tour"], 1):
                side = step.get("side", "head")
                where = "%s:%d-%d" % (step["path"], step["start_line"], step["end_line"])
                target = self.url("blob", self.side_commit(side), step["path"], step["start_line"], step["end_line"])
                out += ["%d. **%s** [%s] %s%s" % (
                    n, md(clean(step["title"])), self.path_kind(step["path"], side),
                    "[%s](%s)" % (md_code(where), target) if target else md_code(where),
                    " (in the base commit)" if side == "base" else ""), "", "   " + md(clean(step["text"])), ""]
                shown, more = self.excerpt(step)
                body = "\n".join("   " + line for _, line in shown)
                fence = "`" * max(3, max((len(m) for m in re.findall(r"`+", body)), default=0) + 1)
                out += ["   " + fence, body, "   " + fence] + (["   (%d more lines)" % more] if more else []) + [""]
        out += ["", "## Verification", "",
                "A status is what the cited evidence says. A review record shows that a review ran and how its "
                "findings were handled; it is no verdict, so such a row is `unknown`.", ""]
        if s["verification"]:
            out += ["| Check | Status | Evidence | Note |", "|---|---|---|---|"]
            for row in s["verification"]:
                out.append("| %s | **%s** | %s | %s |" % (
                    md(clean(row["check"])), row["status"],
                    "<br>".join("%s: %s" % (md_code(self.shown(i)), md(self.says(i))) for i in row["evidence"]) or "none collected",
                    md(clean(row.get("note", "")))))
        else:
            out.append("No evidence was collected, so nothing is claimed.")
        out += self.measurements_markdown()
        cited = self.cited()
        if cited:
            out += ["", "## Evidence cited", "", "| Id | What it is |", "|---|---|"]
            out += ["| %s | %s |" % (md_code(self.shown(i)), md(self.says(i))) for i in cited]
        out += ["", "## Limitations", ""] + ["- %s" % md(x) for x in self.limitations()]
        out += ["", "## Provenance", ""] + ["- %s" % x for x in self.provenance(markdown=True)]
        return "\n".join(out) + "\n"

    def cited(self):
        s = self.summary
        groups = [s["purpose"]["evidence"]] + [x["evidence"] for x in s["changes"] + s["attention"] + s["tour"] + s["verification"]]
        if s["diagram"]:
            groups += [n["evidence"] for n in s["diagram"]["nodes"]]
        seen, out = set(), []
        for group in groups:
            for i in group:
                if i not in seen:
                    seen.add(i)
                    out.append(i)
        return out

    def provenance(self, markdown=False):
        facts, c = self.facts, self.facts["comparison"]
        code = md_code if markdown else (lambda x: "<code>%s</code>" % h(x))
        out = ["Facts: collected by fidfab-pr-summary %s at %s with %s, from the commits and not from a work tree."
               % (h(facts["tool"]["version"]), h(facts["collected_at"]), code("git diff -M %s %s" % (self.base[:12], self.pin[:12]))),
               "Explanation: written by %s; held to the schema %s and to the facts before it was rendered."
               % (self.written_by(), code(SUMMARY_SCHEMA)),
               "Rendering: by the same helper, the same for the same facts and explanation. No image here is generated; "
               "a figure is a file an evidence producer of the repository wrote."]
        if facts["checks"]["items"]:
            out.append("Checks: as GitHub reported them at %s, for a commit with this tree."
                       % h(facts["checks"].get("read_at", facts["collected_at"])))
        if c["head"]["sha"] != self.pin:
            # Not by its name: after a history rewrite that commit is no longer on the branch.
            out.append("The facts were collected at another commit with this tree (%s). The branch's commits have moved "
                       "since (checkpoints added or trimmed, or its history rewritten); its files have not." % code(c["head"]["tree"][:12]))
        out.append("Freshness: the report describes the two commits above and nothing later. Published as an artifact, it "
                   "is tied to the pull request's head, and written again when the code or the base changes.")
        if self.facts["records"]:
            out.append("The run's review records are in the pull request's %s artifact, not here." % code("review-records"))
        return out

    def measurement_rows(self, entry):
        rows = []
        for metric in entry["metrics"]:
            head, base = metric["head"], metric["base"]

            def cell(value):
                if value is None:
                    return "not measured"
                text = number(value["value"])
                if "n" in value:
                    text += " (n=%d, %s to %s%s)" % (value["n"], number(value["min"]), number(value["max"]),
                                                      ", sd %s" % number(value["stdev"]) if "stdev" in value else "")
                return text

            delta = ""
            if base is None or head is None:  # measured at one commit alone
                pass
            elif entry["comparison"] != "base-and-head":
                delta = "none: not measured alike"
            else:
                d = head["value"] - base["value"]
                delta = ("%+.6g" % d) + (" (%+.1f%%)" % (100.0 * d / base["value"]) if base["value"] else "")
                if "min" in head and "min" in base and head["min"] <= base["max"] and base["min"] <= head["max"]:
                    delta += "; the sample ranges overlap"
            rows.append((metric["name"], metric.get("unit", ""), cell(base) if entry["comparison"] != "none" else "not asked for",
                         cell(head), delta, {True: "yes", False: "no", None: ""}[metric.get("lower_is_better")]))
        return rows

    def measurement_notes(self, entry):
        clean = self.clean
        notes = []
        if entry.get("reason"):
            notes.append("Result: %s (%s)." % (entry["status"], clean(entry["reason"])))
        if "command" in entry:
            notes.append("Command: %s, at most %d s, in a checkout of %s%s without the run's tokens."
                         % (shlex.join(shown_command(entry["command"], clean)), entry["timeout_seconds"],
                            "each commit" if entry.get("compare") else "the head commit",
                            " with the data of its Git LFS files" if entry.get("lfs") else ""))
        runs = entry.get("runs", {})
        if runs:
            notes.append("Commits: " + ", ".join("%s %s (%s)" % (side, runs[side]["revision"][:12], "measured" if runs[side]["status"] == "ok"
                                                                 else runs[side]["status"] + ": " + clean(runs[side]["reason"]))
                                                 for side in ("base", "head") if side in runs) + ".")
        if entry.get("parameters"):
            # Each cleaned with its name, so that the credential filter reads an assignment as one.
            notes.append("Parameters: " + ", ".join(clean("%s=%s" % (k, v)) for k, v in entry["parameters"].items()) + ".")
        for item in entry.get("inputs", []) if entry.get("compare") else []:
            notes.append("Input %s: %s." % (clean(item["path"]), "the same file in both commits" if item["same"]
                                            else "differs between the base and the head commit, so the two runs did not read the same input"))
        for key, label in (("conditions", "Conditions"), ("dataset", "Dataset")):
            values = entry.get(key) or {}
            if values:
                same = len(set(values.values())) == 1
                notes.append("%s: %s." % (label, clean(next(iter(values.values()))) if same else
                                          "; ".join("%s: %s" % (side, clean(v)) for side, v in values.items())))
        env = entry.get("environment")
        if env:
            notes.append("Environment: %s, %d CPUs%s." % (clean(env["platform"]), env["cpus"],
                                                          ", image target %s" % clean(env["target"]) if env.get("target") else ""))
        if entry["comparison"] == "head-only":
            notes.append("Measured at the head alone: this is no comparison with the base.")
        if entry["comparison"] == "unlike":
            notes.append("Measured at both commits, but not alike: the two results stand side by side as they are, "
                         "with no difference and no figure of the base beside the head's.")
        if entry["metrics"]:
            notes.append("The numbers are the producer's measurements under these conditions. No test of significance "
                         "was made, and a difference is not a claim that anything got better or worse.")
        return notes

    def measurements_markdown(self):
        out = []
        for entry in self.facts["evidence"]:
            out += ["", "### Evidence: %s (%s)" % (md(self.clean(entry["title"])), entry["kind"]), ""]
            rows = self.measurement_rows(entry)
            if rows:
                out += ["| Metric | Unit | Base | Head | Difference | Lower is better |", "|---|---|---|---|---|---|"]
                out += ["| %s |" % " | ".join(md(self.clean(cell)) for cell in row) for row in rows]
                out.append("")
            for image in entry["images"]:
                out.append("- Figure %s: in the HTML report and in the run's sandbox (sha256 %s)."
                           % (md(self.clean(image["title"])), image["head"]["sha256"][:16]))
            out += ["- %s" % md(note) for note in self.measurement_notes(entry)]
        return (["", "## Measurements"] + out) if out else []

    # ---- the HTML report ----

    def html(self, images=True, excerpts=True):
        s, clean, facts = self.summary, self.clean, self.facts
        self.scrub.count = 0  # what this rendering takes out, which its limitations name
        totals, c = facts["totals"], facts["comparison"]
        t = lambda text: h(clean(text))  # noqa: E731

        def a(target, inner):
            return '<a href="%s" target="_blank" rel="noopener noreferrer">%s</a>' % (h(target), inner) if target else inner

        def chips(ids):
            return " ".join('<code title="%s">%s</code>' % (h(self.says(i)), h(self.shown(i))) for i in ids) or '<span class="muted">none</span>'

        tag = lambda kind: '<span class="tag %s">%s %s</span>' % (kind, MARK[kind], kind)  # noqa: E731
        basis = lambda b: '<span class="basis %s">%s</span>' % (b, BASIS[b])  # noqa: E731
        commit = lambda sha: a(self.url("commit", sha), "<code>%s</code>" % sha)  # noqa: E731
        out = ['<!doctype html>', '<html lang="en">', "<head>", '<meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width, initial-scale=1">',
               "<title>%s</title>" % t(s["title"]), "<style>%s</style>" % CSS, "</head>", "<body>", "<main>",
               "<header>", '<p class="kicker">Change summary, written by fidfab</p>', "<h1>%s</h1>" % t(s["title"]),
               '<dl class="meta">',
               "<dt>Repository</dt><dd>%s</dd>" % (a(self.repo, h(self.repo)) if self.repo else "not on a host this report can link to"),
               "<dt>Base</dt><dd>%s, %s</dd>" % (commit(self.base), h(self.compared()).replace("`", "")),
               "<dt>Head</dt><dd>%s, tree <code>%s</code></dd>" % (commit(self.pin), h(c["head"]["tree"])),
               "<dt>Size</dt><dd>%s</dd>" % a(self.url("compare", self.pin), "%d file%s, +%d -%d lines" % (
                   totals["files"], "" if totals["files"] == 1 else "s", totals["additions"], totals["deletions"])),
               "</dl>", "</header>",
               '<section id="overview">', "<h2>Overview</h2>", "<p>%s</p>" % t(s["overview"]),
               "<p><strong>Why.</strong> %s %s</p>" % (t(s["purpose"]["text"]), basis(s["purpose"]["basis"])),
               '<p class="note">Evidence: %s</p>' % chips(s["purpose"]["evidence"]), "</section>",
               '<section id="changes">', "<h2>What changed</h2>", '<ul class="changes">']
        for change in s["changes"]:
            out.append("<li>%s <strong>%s</strong> %s<br>%s<br><span class=\"note\">Evidence: %s</span></li>" % (
                tag(change["kind"]), t(change["title"]), basis(change["basis"]), t(change["text"]), chips(change["evidence"])))
        out += ["</ul>", '<p class="note">Observed: the cited evidence shows it. Interpretation: a reading of the cited '
                "evidence. Unverified: nothing collected supports it.</p>", "</section>"]
        if s["diagram"]:
            out += ['<section id="flow">', "<h2>Change flow: %s</h2>" % t(s["diagram"]["title"]),
                    '<figure><div class="flow">%s</div>' % svg(s["diagram"], clean),
                    "<figcaption>%s</figcaption></figure>" % t(s["diagram"]["description"]),
                    "<p class=\"note\">%s %s %s %s. Edges are the author's reading of the code; that a node's evidence "
                    "exists is checked, the relation an edge shows is not.</p>" % (
                        tag("added"), tag("changed"), tag("removed"), tag("context")), "</section>"]
        if s["attention"]:
            out += ['<section id="attention">', "<h2>Where to look</h2>", "<table>",
                    "<thead><tr><th>File</th><th>Symbol</th><th>Why</th></tr></thead>", "<tbody>"]
            for item in s["attention"]:
                out.append("<tr><td>%s %s</td><td>%s</td><td>%s</td></tr>" % (
                    tag(self.path_kind(item["path"])), a(self.url("blob", self.pin, item["path"]), "<code>%s</code>" % h(item["path"])),
                    "<code>%s</code>" % t(item["symbol"]) if item.get("symbol") else "", t(item["reason"])))
            out += ["</tbody>", "</table>", "</section>"]
        if s["tour"]:
            out += ['<section id="tour">', "<h2>Code tour</h2>", '<ol class="tour">']
            for step in s["tour"]:
                side = step.get("side", "head")
                where = "%s:%d-%d" % (step["path"], step["start_line"], step["end_line"])
                out.append("<li><strong>%s</strong> %s<br>%s%s<br>%s" % (
                    t(step["title"]), tag(self.path_kind(step["path"], side)),
                    a(self.url("blob", self.side_commit(side), step["path"], step["start_line"], step["end_line"]), "<code>%s</code>" % h(where)),
                    ' <span class="note">in the base commit</span>' if side == "base" else "", t(step["text"])))
                if excerpts:
                    shown, more = self.excerpt(step)
                    out.append("<pre><code>%s</code></pre>" % "\n".join(
                        '<span class="ln">%4d</span>  %s' % (n, h(line)) for n, line in shown))
                    if more:
                        out.append('<p class="note">%d more lines.</p>' % more)
                out.append("</li>")
            out += ["</ol>", "</section>"]
        out += ['<section id="verification">', "<h2>Verification</h2>",
                '<p class="note">A status is what the cited evidence says. A review record shows that a review ran and how '
                "its findings were handled; it is no verdict, so such a row is unknown.</p>"]
        if s["verification"]:
            out += ["<table>", "<thead><tr><th>Check</th><th>Status</th><th>Evidence</th><th>Note</th></tr></thead>", "<tbody>"]
            for row in s["verification"]:
                out.append("<tr><td>%s</td><td><span class=\"st %s\">%s</span></td><td>%s</td><td>%s</td></tr>" % (
                    t(row["check"]), h(row["status"]), h(row["status"]),
                    "<br>".join("<code>%s</code> %s" % (h(self.shown(i)), h(self.says(i))) for i in row["evidence"]) or "none collected",
                    t(row.get("note", ""))))
            out += ["</tbody>", "</table>"]
        else:
            out.append("<p>No evidence was collected, so nothing is claimed.</p>")
        out.append("</section>")
        left_out = 0
        if facts["evidence"]:
            out += ['<section id="measurements">', "<h2>Measurements</h2>"]
            for entry in facts["evidence"]:
                out.append("<h3>%s <span class=\"st %s\">%s</span> <span class=\"note\">%s</span></h3>"
                           % (t(entry["title"]), h(entry["status"]), h(entry["status"]), h(entry["kind"])))
                rows = self.measurement_rows(entry)
                if rows:
                    out += ["<table>", "<thead><tr><th>Metric</th><th>Unit</th><th>Base</th><th>Head</th><th>Difference</th>"
                            "<th>Lower is better</th></tr></thead>", "<tbody>"]
                    out += ["<tr>%s</tr>" % "".join("<td>%s</td>" % t(cell) for cell in row) for row in rows]
                    out += ["</tbody>", "</table>"]
                for image in entry["images"]:
                    figures = []
                    for side in ("base", "head"):
                        item = image.get(side)
                        if not item:
                            continue
                        data = kept_image(self.store.path("evidence"), entry["producer"], item) \
                            if images and not item.get("omitted") else None
                        if data is None:
                            left_out += 1
                            continue
                        data = base64.b64encode(data).decode()
                        figures.append('<figure><img alt="%s" src="data:%s;base64,%s"><figcaption>%s, %s commit <code>%s</code></figcaption></figure>'
                                       % (t(image["alt"] or image["title"]), h(item["media"]), data, t(image["title"]), side,
                                          h(entry["runs"][side]["revision"][:12])))
                    if figures:
                        out.append('<div class="pair">%s</div>' % "".join(figures))
                out += ["<ul>"] + ["<li>%s</li>" % h(note) for note in self.measurement_notes(entry)] + ["</ul>"]
            out.append("</section>")
        cited = self.cited()
        if cited:
            out += ['<section id="evidence">', "<h2>Evidence cited</h2>", "<table>",
                    "<thead><tr><th>Id</th><th>What it is</th></tr></thead>", "<tbody>"]
            out += ["<tr><td><code>%s</code></td><td>%s</td></tr>" % (h(self.shown(i)), h(self.says(i))) for i in cited]
            out += ["</tbody>", "</table>", "</section>"]
        limitations = self.limitations()
        if left_out:
            limitations.append("%d figure%s left out of this report: for its size, or because the file was not at hand "
                               "or was not the one collected (its size, type or SHA-256 differ)."
                               % (left_out, "" if left_out == 1 else "s"))
        out += ['<section id="limitations">', "<h2>Limitations</h2>", "<ul>"] + ["<li>%s</li>" % h(x) for x in limitations] + ["</ul>", "</section>",
               "<footer>", "<h2>Provenance</h2>", "<ul>"] + ["<li>%s</li>" % x for x in self.provenance()] + ["</ul>", "</footer>",
               "</main>", "</body>", "</html>"]
        return "\n".join(out) + "\n"


def kept_image(root, producer, item):
    """The bytes of an image collect kept, or None: read beneath root without following a link
    on the way, no more than an image may hold, and only where they are what was collected,
    by size, type and SHA-256. A file put there or changed since is not published."""
    if not PRODUCER_ID.fullmatch(str(producer)) or not KEPT.fullmatch(str(item.get("file"))):
        return None
    flags, fds = os.O_RDONLY | os.O_NOFOLLOW, []
    try:
        fds.append(os.open(root, flags | os.O_DIRECTORY))
        fds.append(os.open(producer, flags | os.O_DIRECTORY, dir_fd=fds[-1]))
        fds.append(os.open(item["file"], flags | os.O_NONBLOCK, dir_fd=fds[-1]))
        if not stat.S_ISREG(os.fstat(fds[-1]).st_mode):
            return None
        data, chunk = b"", b"-"
        while chunk and len(data) <= MAX_IMAGE_BYTES:
            chunk = os.read(fds[-1], MAX_IMAGE_BYTES + 1 - len(data))
            data += chunk
    except OSError:
        return None
    finally:
        for fd in fds:
            os.close(fd)
    if len(data) != item.get("bytes") or hashlib.sha256(data).hexdigest() != item.get("sha256") or \
            (image_type(data) or ("",))[0] != item.get("media"):
        return None
    return data


def render(store, pin=None, author=None, artifact=None, refused="", stale="", content=None):
    """Validates, then writes the three reports for the commit `pin`. Returns the report and the
    HTML, made smaller where it is over the bound: without figures, then without code. content:
    the facts and the summary to render, where they are not the store's."""
    facts, summary = content or load(store)
    errors = validate(summary, facts)
    if errors:
        raise Fail("the summary is not valid, nothing rendered: %s" % errors[0])
    state = store.state()
    pin = pin or settled(facts["comparison"]["head"]["sha"])
    if tree_of(pin) != facts["comparison"]["head"]["tree"]:
        raise Fail("%s has another tree than the commit the facts describe" % pin[:12])
    report = Report(store, facts, summary, pin, state.get("author", "") if author is None else author)
    page = report.html()
    for images, excerpts in ((False, True), (False, False)):
        if len(page.encode()) <= MAX_HTML_BYTES:
            break
        page = report.html(images=images, excerpts=excerpts)
    write_text(store.path("report.html"), page)
    write_text(store.path("report.md"), report.markdown())
    write_text(store.path("description.md"), report.description(artifact, refused, stale) + "\n")
    return report, page


# --------------------------------------------------------------------------------------------
# publish, settle, plan: the pull request
# --------------------------------------------------------------------------------------------

def response(p):
    """Status, headers and body of what `gh api -i` printed; no status where GitHub gave none."""
    text = p.stdout.replace("\r\n", "\n")
    m = re.match(r"HTTP/\S+ (\d{3})", text)
    if not m:
        return None, {}, text
    head, _, body = text.partition("\n\n")
    headers = {}
    for line in head.split("\n")[1:]:
        key, sep, value = line.partition(":")
        if sep:
            headers[key.strip().lower()] = value.strip()
    return int(m.group(1)), headers, body


def retry_after(status, headers, body):
    """Seconds to wait before the request is sent again, or None where GitHub's answer is final:
    a 5xx and no answer pass by themselves, and so does a rate limit, by GitHub's own signs."""
    wait = headers.get("retry-after", "")
    if status is None or status >= 500:
        return int(wait) if wait.isdigit() else 20
    limited = status == 429 or (status == 403 and (wait or headers.get("x-ratelimit-remaining") == "0" or "rate limit" in body.lower()))
    if not limited:
        return None
    if wait.isdigit():
        return int(wait)
    reset = headers.get("x-ratelimit-reset", "")
    if headers.get("x-ratelimit-remaining") == "0" and reset.isdigit():
        return max(1, int(reset) - int(time.time()))
    return 60


class Budget:
    """The time a command may spend on its requests for the artifact, retries included: seven
    minutes of the publish stage's fifteen, a hundred seconds of the two minutes settle has."""

    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def left(self):
        return self.end - time.monotonic()


def put_artifact(number, name, kind, path, commit, budget):
    """Publishes the file as the caller's artifact of that name, tied to the commit. A PUT by
    name saves a new version of the same artifact, so sending it again is safe. Returns the
    artifact's number (0 where GitHub took it and gave none) or None, and what GitHub said."""
    said = "not sent: no time left"
    scale = float(os.environ.get("FIDFAB_PR_SUMMARY_WAIT_SCALE", "1"))
    for attempt in range(RETRIES):
        if budget.left() <= 0:
            break
        p = run(["gh", "api", "-X", "PUT", "repos/{owner}/{repo}/pulls/%d/artifacts/%s" % (number, name),
                 "-f", "type=" + kind, "-F", "body=@" + path, "-f", "commit_oid=" + commit, "-i"],
                timeout=max(10, min(90, budget.left())))
        if p.returncode == 127:
            return None, "gh is not installed"
        status, headers, body = response(p)
        if status in (200, 201):
            answer = None
            try:
                answer = json.loads(body).get("number")
            except (ValueError, AttributeError):
                pass
            return (answer if _is(answer, "integer") and answer > 0 else 0), "HTTP %d" % status
        said = "HTTP %d" % status if status else "no answer from GitHub"
        wait = retry_after(status, headers, body)
        if wait is None or attempt == RETRIES - 1:
            break
        if wait > MAX_WAIT or wait * scale > budget.left():
            said += ", which asks to wait %d s" % wait
            break
        time.sleep(wait * scale)
    return None, said


FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def fenced(body):
    """The spans of the description that fenced code blocks hold, and whether it ends inside
    one: a fence of three or more backticks or tildes, indented three spaces at most, closed by
    one of the same character at least as long, or by the end of the text (CommonMark's rule).
    shortcut: fences are read at the top level alone; one inside a list item, indented more,
    is not seen."""
    spans, opened, at = [], None, 0
    for line in body.split("\n"):
        m = FENCE.fullmatch(line.rstrip("\r"))
        if opened is None:
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                opened = (at, m.group(1))
        elif m and m.group(1)[0] == opened[1][0] and len(m.group(1)) >= len(opened[1]) and not m.group(2).strip():
            spans.append((opened[0], at + len(line)))
            opened = None
        at += len(line) + 1
    if opened is not None:
        spans.append((opened[0], len(body)))
    return spans, opened is not None


def marked(body, marker):
    """Where the marker stands as a line of its own. Anywhere else, in a sentence, a code span
    or a fenced code block (an example of the author's), it is someone's text about the
    section, not the section."""
    spans, _ = fenced(body)
    return [m.start() for m in re.finditer(r"(?m)^%s(?=\r?$)" % re.escape(marker), body)
            if not any(a <= m.start() < b for a, b in spans)]


STALE = "> **Out of date.**"
STALE_CODE = ("The pull request's code or its base has changed since this summary was written: it describes "
              "the two commits named below, not the pull request as it is now.")
STALE_CHECKS = ("GitHub's checks have changed in a way this summary cannot show: its statuses are those read "
                "when it was written, not the checks as they are now.")


def stale_section(section, why):
    """The section with the notice that it is out of date, after its heading, whatever wrote it
    and whatever code it describes; as it is where it has one already."""
    if re.search(r"(?m)^%s" % re.escape(STALE), section):
        return section
    m = re.match(r"%s\r?\n## Change summary\r?\n\r?\n" % re.escape(START), section) or re.match(r"%s\r?\n" % re.escape(START), section)
    return section[:m.end()] + STALE + " " + why + "\n\n" + section[m.end():] if m else section


def splice(body, section):
    """The description with the section between the two markers replaced, or added at its end;
    every other character as it was. None where the markers are not one pair in order: then
    someone changed them, and nothing is guessed. None too where the description ends inside a
    fenced code block: a section added there would be code, and found by no later edit."""
    starts, ends = marked(body, START), marked(body, END)
    if not starts and not ends:
        if not body.strip():  # whitespace alone is kept too, and the marker on a line of its own
            return body + ("\n" if body and not body.endswith("\n") else "") + section + "\n"
        if fenced(body)[1]:
            return None
        return body + ("" if body.endswith("\n\n") else "\n" if body.endswith("\n") else "\n\n") + section + "\n"
    if len(starts) != 1 or len(ends) != 1 or starts[0] > ends[0]:
        return None
    return body[:starts[0]] + section + body[ends[0] + len(END):]


def section_in(body):
    """The section of the description, its two markers included, or None where there is not one."""
    starts, ends = marked(body, START), marked(body, END)
    if len(starts) != 1 or len(ends) != 1 or starts[0] > ends[0]:
        return None
    return body[starts[0]:ends[0] + len(END)]


def beside_checks(section):
    """The section without the lines that change as the checks run (the tally of the statuses,
    and the checks past the bound): what settle compares before it writes the description. It
    runs in the steward's wait, as the wait begins and between its end and the status check,
    and a description edited there can start a check of its own (a workflow on
    `pull_request: edited`), which the status check would find still running: the steward
    would wait again, and the next edit start another. So settle writes the section for other
    code, another report, the summary out of date or a failure, not for the checks' progress,
    which the report it publishes has."""
    if section is None:
        return None
    return [line for line in section.replace("\r\n", "\n").split("\n")
            if not line.startswith(("**Verification**", "GitHub reported "))]


def words_key(facts, summary):
    """What a report is rendered from but for how far the checks got (the checks read, and the
    verification table, which refreshed() writes by rule from them): two renderings with the
    same key differ in the checks' progress alone."""
    return hashlib.sha256(json.dumps([{k: v for k, v in facts.items() if k != "checks"},
                                      {k: v for k, v in summary.items() if k != "verification"}],
                                     sort_keys=True).encode()).hexdigest()


def read_pr(number):
    """The description, the head and the base of the pull request as GitHub has them now."""
    p = run(["gh", "pr", "view", str(number), "--json", "body,headRefOid,baseRefName,baseRefOid"], timeout=60)
    try:
        value = json.loads(p.stdout) if not p.returncode else None
    except ValueError:
        value = None
    return value if isinstance(value, dict) and isinstance(value.get("body"), str) else None


def set_description(number, body, section, lines):
    """Brings the section of the pull request's description up to date; no request where it is."""
    new = splice(body, section)
    if new is None:
        lines.append("description: it ends inside a fenced code block, where a section would be code; left as it is"
                     if marked(body, START) == marked(body, END) == [] else
                     "description: its fidfab markers are not one pair in order; left as it is")
        return False
    if new == body:
        lines.append("description: already up to date")
        return True
    if len(new) > MAX_BODY:
        lines.append("description: would pass %d characters with the section (GitHub holds 65536, a margin kept); left as it is" % MAX_BODY)
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8", newline="") as f:
        f.write(new)
    try:
        p = run(["gh", "pr", "edit", str(number), "--body-file", f.name], timeout=60)
    finally:
        os.unlink(f.name)
    if p.returncode:
        lines.append("description: not updated (%s)" % (first_line(p.stderr) or "gh failed"))
        return False
    lines.append("description: section updated")
    return True


def where_now(view):
    """The head and the base of the pull request, as a read of it gives them."""
    oid = lambda key: view.get(key) if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(view.get(key) or "")) else None  # noqa: E731
    return oid("headRefOid"), view.get("baseRefName"), oid("baseRefOid")


def same_base(facts, view, commit):
    """Whether the comparison's base is the merge base of that commit with the pull request's
    base branch as GitHub names it now (`view`, a read of the pull request): the same branch,
    and its tip fetched (the commit GitHub names, where gh gives it). A pull request retargeted
    to another branch, or a base that cannot be fetched, is not the same: nothing is published
    as current on a guess."""
    c = facts["comparison"]
    if c["kind"] != "merge-base":
        return True  # a base named by hand, which no branch moves
    branch, oid = view.get("baseRefName") or "", view.get("baseRefOid")
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", branch) or branch.startswith("-") or \
            c["base_ref"] not in (branch, "origin/" + branch):
        return False
    if oid and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
        if not commit_of(oid):
            run(["git", "fetch", "-q", "origin", oid], timeout=120)
        tip = commit_of(oid)
    elif not run(["git", "fetch", "-q", "origin", "+refs/heads/%s:refs/remotes/origin/%s" % (branch, branch)],
                 timeout=120).returncode:
        tip = commit_of("refs/remotes/origin/" + branch)
    else:
        tip = None
    out = git_try("merge-base", commit, tip) if tip else None
    return bool(out) and out.strip() == c["base"]["sha"]


def file_digest(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return ""


def publish(store, args, quiet=False):
    """Returns a word for what was done: published, current, kept, moved or nothing.

    The artifact is tied to commits that have the tree the facts describe, and to no other: to
    the head GitHub has, and to the settled commit below it, which is the head again once the
    empty checkpoints above it are trimmed. GitHub lists an artifact for the head it is tied
    to, so a report of other code than the pull request's is not listed at all."""
    lines = []
    state = store.state()
    facts = read_json(store.path("facts.json"))
    summary = read_json(store.path("summary.json"))

    def done(word):
        # What gh and git said is in these lines, and publish.md travels to origin with the
        # run's state (fidfab-state): cleaned as any text not ours, before it is kept or printed.
        said = [Scrub("")(line) for line in lines]
        write_text(store.path("publish.md"), "# The last publication\n\n" + "".join("- %s\n" % line for line in said))
        print(("%s: %s" % (word, "; ".join(said))).replace("{", "(").replace("}", ")"))
        return word

    if not isinstance(facts, dict) or summary is None or not state.get("tree"):
        if quiet:
            return "nothing"
        raise Fail("no summary to publish in %s" % store.dir)
    # settle publishes the run's own summary, and only where the run asked for one: never a dry
    # run's, nor in a run started with pr_summary=false (its plan marks the state off, for the
    # hooks, which cannot be given the input).
    if quiet and (state.get("dry_run") or state.get("off") or os.environ.get("FIDFAB_PR_SUMMARY", "").lower() == "false"):
        return "nothing"
    if facts_changed(store, state):
        lines.append((FACTS_CHANGED % store.path("facts.json")) + "; nothing rendered or published")
        return done("kept")
    if validate(summary, facts):
        lines.append("the summary is not valid (run `fidfab-pr-summary check`); nothing rendered or published")
        return done("kept")
    tree = facts["comparison"]["head"]["tree"]
    if args.dry_run:
        pin = settled(facts["comparison"]["head"]["sha"])
        render(store, pin)
        lines += ["dry run: no request sent",
                  "would publish %s (%d bytes) as the artifact `%s`, type embedded_html, with commit_oid %s and the pull "
                  "request's head, once that head has the tree %s"
                  % (store.path("report.html"), os.path.getsize(store.path("report.html")), ARTIFACT, pin, tree[:12]),
                  "would set the section between the markers of the description to %s" % store.path("description.md")]
        return done("kept")
    budget = Budget(100 if quiet else 420)
    pr, why = pull_request()
    if pr is None:
        if not quiet:
            render(store)
        lines.append("no open pull request for this branch (%s); the reports are in %s" % (why, store.dir))
        return done("kept")
    number = pr["number"]

    def current(view):
        """Whether the pull request, as that read of it says, has the code and the base the
        summary describes: its head the tree, its base branch the merge base."""
        commit = view.get("headRefOid")
        if commit and not tree_of(commit):
            run(["git", "fetch", "-q", "origin", commit], timeout=120)
        return bool(commit) and tree_of(commit) == tree and same_base(facts, view, commit)

    def out_of_date(view, why=STALE_CODE):
        # The pull request, as `view` read it, is not what this summary describes: nothing is
        # published as current, and a section already in the description says that it is out
        # of date. Written again where the facts describe the code it names; else (the facts
        # were collected again for code that was never published) the section as it stands
        # gets the notice. Into the description as it is now, read again after the rendering:
        # someone may have edited it since `view`. Where the pull request moved again
        # meanwhile, the notice is weighed anew against the head and the base it has now.
        if section_in(view.get("body") or "") is None:
            return done("moved")
        for _ in range(2):
            written = None
            if state.get("pin") and tree_of(state["pin"]) == tree:
                report, _ = render(store, state["pin"], artifact=state.get("artifact"), refused=state.get("refused", ""), stale=why)
                written = report.description(state.get("artifact"), state.get("refused", ""), stale=why)
            latest = read_pr(number)
            if latest is None:
                lines.append("description: could not be read again; left as it is")
                return done("moved")
            if where_now(latest) == where_now(view):
                section = section_in(latest["body"])
                if section is not None:
                    set_description(number, latest["body"], stale_section(written or section, why), lines)
                return done("moved")
            if current(latest):
                lines.append("description: the pull request has the code and the base the summary describes again; left as it is")
                return done("moved")
            view, why = latest, STALE_CODE
        lines.append("description: the pull request moved again each time it was read; left as it is")
        return done("moved")

    head = pr.get("headRefOid")
    if not current(pr):
        lines.append("the pull request's head %s has other code or another base than the summary describes (tree %s); "
                     "not published as current" % ((head or "?")[:12], tree[:12]))
        return out_of_date(pr)
    pin = settled(head)
    # The code is the same; the checks and the commits may not be. What follows from them by rule
    # is brought up to date here, with no author; what does not is left as it was collected.
    new_facts, new_summary, lacks, observed = refreshed(facts, summary, pr, head, latest_checks(state, facts))
    if observed:  # kept at once: the ways out below that publish nothing do not save the state
        state["checks_read"] = {"facts": facts_key(facts if lacks else new_facts), "checks": observed}
        store.save_state(state)
    content, author = None, None
    if lacks:
        # The summary cannot show what GitHub says now (a failure no row is left for): shown as
        # it was collected, it would call passed what has failed since. The summary from the
        # facts as they are now is published in its place, and not kept: summary.json stays the
        # one the next plan finds lacking, which has it written again.
        try:
            again = fallback(new_facts)
            left = validate(again, new_facts)
        except Fail as error:
            left = [str(error)]
        if left:
            lines.append("the checks or the commits changed in a way the summary does not cover (%s), nor does one "
                         "from the facts alone (%s); not published as current" % (lacks[0], left[0]))
            return out_of_date(pr, STALE_CHECKS)
        lines.append("the checks or the commits changed in a way the summary does not cover (%s); the summary from "
                     "the facts as they are now is published in its place until it is written again" % lacks[0])
        # These facts are not saved, so the next settle reads the same checks as new again: the
        # time they were first read so is kept, else each settle would publish a report and a
        # description that differ by the time alone.
        read = hashlib.sha256(json.dumps({k: v for k, v in new_facts["checks"].items() if k != "read_at"},
                                         sort_keys=True).encode()).hexdigest()
        lacking = state.get("lacking") if isinstance(state.get("lacking"), dict) else {}
        if lacking.get("checks") == read and lacking.get("read_at"):
            new_facts["checks"]["read_at"] = lacking["read_at"]
        state["lacking"] = {"checks": read, "read_at": new_facts["checks"].get("read_at")}
        content, author = (new_facts, again), "fallback"
    elif (new_facts, new_summary) != (facts, summary):
        write_json(store.path("facts.json"), new_facts)
        state["facts_sha256"] = file_digest(store.path("facts.json"))
        store.save_state(state)  # at once: a failure below would leave facts the state does not know
        write_json(store.path("summary.json"), new_summary)
        lines.append("checks and commits read again")
    if not lacks:
        state.pop("lacking", None)
    artifact = state.get("artifact") if (state.get("artifact") or {}).get("pr") == number else None
    report, page = render(store, pin, author=author, artifact=artifact, refused=state.get("refused", ""), content=content)
    variants = [(ARTIFACT, "embedded_html", "report.html")]
    small = report.html(images=False, excerpts=False)
    if len(small) < len(page):  # for a GitHub that finds the report too large
        write_text(store.path("report-compact.html"), small)
        variants.append((ARTIFACT, "embedded_html", "report-compact.html"))
    elif os.path.exists(store.path("report-compact.html")):
        # One of an earlier report, which an artifact published from it would still match below.
        os.remove(store.path("report-compact.html"))
    variants.append((ARTIFACT_MARKDOWN, "generic", "report.md"))
    # The head first: its version is the one GitHub lists, and the one the document is tried
    # against. Then the settled commit, which is the head once the checkpoints are trimmed.
    targets = [head] + ([pin] if pin != head else [])
    # What GitHub has of the artifact for each of them, by the digest of the file sent: only a
    # commit that lacks this report is sent it, so a checkpoint costs one request, and a version
    # GitHub has already cannot fail.
    versions = state.get("versions") if artifact else None
    versions = {c: d for c, d in versions.items() if c in targets} if isinstance(versions, dict) else {}
    digest = lambda file: file_digest(store.path(file))  # noqa: E731
    # Of each version GitHub has, what it was rendered from but for the checks (words_key).
    words = state.get("words") if artifact and isinstance(state.get("words"), dict) else {}
    words = {c: k for c, k in words.items() if c in versions}
    key = words_key(*(content or (new_facts, new_summary)))
    if artifact:
        # A version that is this very rendering, byte for byte, has its words (a state written
        # before the keys were kept has none).
        words.update({c: key for c, d in versions.items() if d == digest(artifact["file"])})
        state["words"] = words
    behind = ""  # what GitHub said of this report, where it has an earlier rendering of this code
    progress = True  # whether a description without that notice may stand (behind)
    if artifact and all(versions.get(c) == digest(artifact["file"]) for c in targets):
        lines.append("artifact %s: already published for %s" % (artifact["name"], " and ".join(c[:12] for c in targets)))
        word, refused = "current", state.get("refused", "")
    else:
        word, refused, sent, chosen, said = "published", "", [], None, ""
        if artifact and versions.get(head) == digest(artifact["file"]):
            # The head has this report; the settled commit does not (its request failed before).
            chosen, refused = (artifact["name"], artifact["type"], artifact["file"], artifact.get("number") or 0), state.get("refused", "")
        else:
            for name, kind, file in variants:
                got, said = put_artifact(number, name, kind, store.path(file), head, budget)
                if got is not None:
                    chosen = (name, kind, file, got)
                    versions[head], words[head] = digest(file), key
                    sent.append(head)
                    break
                if not re.fullmatch(r"HTTP (409|413|422)", said):
                    break
                # GitHub has the endpoint and refuses this document (its size, its HTML, its
                # type): a smaller one, then the report as Markdown under a name of its own,
                # since an artifact keeps the type it was created with.
                refused = said
                lines.append("artifact %s from %s: refused (%s)" % (name, file, said))
        if chosen is None and versions:
            # GitHub has a version of this code for one of the commits, which the artifact's page
            # still shows: its link stays. Where it is this very report, the head lacks a version
            # of it and nothing else is to say; where it is an earlier rendering (the checks or
            # the summary changed since), the description says so where it is written.
            same = all(d == digest(artifact["file"]) for d in versions.values())
            lines.append("artifact %s: %s (%s); GitHub has %s for %s" % (
                artifact["name"], "not bound to the head %s" % head[:12] if same else
                "this report not published, kept in %s" % store.path("report.html"), said,
                "this report" if same else "an earlier rendering of the same code", " and ".join(c[:12] for c in targets if c in versions)))
            state.update(versions=versions, words=words)
            behind, word = "" if same else said, "kept"
            # Whether the rendering GitHub has differs from this one by how far the checks got alone.
            progress = all(words.get(c) == key for c in versions)
        elif chosen is None:
            lines.append("artifact: not published (%s); the report is kept in %s" % (said, store.path("report.html")))
            state.update(artifact=None, versions={}, words={}, refused=refused or said)
            word = "kept"
        else:
            name, kind, file, got = chosen
            if (artifact or {}).get("name") != name:
                # Another artifact (the HTML report's, the Markdown's) has those versions, not this one.
                versions = {c: versions[c] for c in sent}
                words = {c: words[c] for c in sent}
            for commit in targets[1:]:
                if versions.get(commit) == digest(file):
                    continue
                again, said = put_artifact(number, name, kind, store.path(file), commit, budget)
                if again is None:
                    # Its entry, if any, stays: GitHub still has that earlier version for it.
                    lines.append("artifact %s: no version for the settled commit %s (%s)" % (name, commit[:12], said))
                else:
                    versions[commit], words[commit] = digest(file), key
                    sent.append(commit)
                    got = got or again
            known = got or ((artifact or {}).get("number") if (artifact or {}).get("name") == name else 0)
            url = "%s/artifacts/%d" % (pr["url"], known) if pr.get("url") and known else None
            artifact = {"name": name, "type": kind, "file": file, "number": known, "url": url, "pr": number}
            state.update(artifact=artifact, versions=versions, words=words, refused=refused)
            if sent:
                lines.append("artifact %s: published for %s%s" % (name, " and ".join(c[:12] for c in sent), ", " + url if url else ""))
            else:
                word = "kept"
    state["pin"] = pin
    store.save_state(state)
    # The description as it is now, not as it was before the requests above: someone may have
    # edited it, and the head may have moved on to other code.
    fresh = read_pr(number)
    if fresh is None:
        lines.append("description: could not be read again; left as it is")
        return done(word)
    if not current(fresh):
        lines.append("the pull request's head or base moved while the report was published")
        return out_of_date(fresh)
    plain = report.description(state.get("artifact"), state.get("refused", ""))
    section = report.description(dict(state["artifact"], behind=behind), state.get("refused", "")) if behind else plain
    write_text(store.path("description.md"), section + "\n")
    # Where GitHub did not take a report that differs from the one it has of this code by how
    # far the checks got alone, settle leaves the section as it is too: it would not be written
    # for that. Not where the report's words differ, which the section need not show (a change's
    # text): the description would link the earlier words without saying so.
    if quiet and beside_checks(section_in(fresh["body"])) in [beside_checks(section)] + ([beside_checks(plain)] if progress else []):
        lines.append("description: left as it is; its section differs at most in how far the checks got, which the report has")
    else:
        set_description(number, fresh["body"], section, lines)
    return done(word)


def plan(store):
    """Prints the label the graph routes on: generate, rebind or off."""
    def route(label, why):
        print("%s: %s" % (label, why.replace("{", "(").replace("}", ")")))
        print(json.dumps({"preferred_next_label": label}))
        return 0

    off = os.environ.get("FIDFAB_PR_SUMMARY", "true").lower() == "false"
    state = store.state()
    if state.get("schema") == STATE_SCHEMA and bool(state.get("off")) != off:
        state["off"] = off  # settle reads it: the run_complete hook cannot be given the input
        store.save_state(state)
    if off:
        return route("off", "the run was started with pr_summary=false")
    pr, why = pull_request()
    if pr is None and why == "none":
        return route("off", "no open pull request for this branch")
    head = commit_of("HEAD")
    branch = (pr or {}).get("baseRefName") or run_env("FIDFAB_BASE_BRANCH") or "main"
    if not head or not re.fullmatch(r"[A-Za-z0-9._/-]+", branch) or branch.startswith("-"):
        return route("off", "no HEAD or no usable base branch")
    try:
        base, _, _ = base_commit(head, branch, fetch=True)
    except Fail as error:
        return route("off", str(error))
    if tree_of(base) == tree_of(head):
        return route("off", "the branch changes no file")
    if state.get("dry_run"):
        return route("generate", "the summary in %s is a dry run's, which is not published" % store.dir)
    if state.get("tree") != tree_of(head):
        return route("generate", "no summary of this code yet" if not state.get("tree") else "the code changed since the summary was written")
    if state.get("base") != base and state.get("kind") == "merge-base":
        return route("generate", "the base of the comparison changed")
    # Retargeted to another branch whose tip has the same merge base: the comparison is another
    # all the same, which publish (same_base) refuses to call current, so a rebind would publish
    # nothing at every try.
    recorded = re.sub(r"^origin/", "", state.get("base_ref") or "")
    if pr is not None and state.get("kind") == "merge-base" and recorded != branch:
        return route("generate", "the pull request's base branch is now %s, not %s" % (branch, recorded or "recorded"))
    facts, summary = read_json(store.path("facts.json")), read_json(store.path("summary.json"))
    if isinstance(facts, dict) and facts_changed(store, state):
        return route("generate", "facts.json is not as this helper wrote it")
    if not isinstance(facts, dict) or summary is None or validate(summary, facts):
        return route("generate", "the summary of this code is missing or not valid")
    # The agent failed, or twice wrote a summary that did not hold: the second import asks it
    # again (a usage limit may have passed), once, where binding would keep the facts alone.
    if state.get("author") == "fallback":
        return route("generate", "the summary of this code was written from the facts alone; the agent is asked again")
    if pr is not None and refreshed(facts, summary, pr, head, latest_checks(state, facts))[2]:
        return route("generate", "the checks or the commits of the pull request changed in a way the summary does not cover")
    return route("rebind", "the code and the base are those the summary describes")


def dry_run(store, args):
    args.offline = not args.checks
    given = None
    if args.summary:  # read before collect, which removes the directory's summary.json: it may be this file
        try:
            with open(args.summary, encoding="utf-8") as f:
                given = f.read()
        except (OSError, UnicodeDecodeError) as error:
            raise Fail("%s cannot be read (%s)" % (args.summary, getattr(error, "strerror", None) or "not UTF-8"))
    collect(store, args)
    state = store.state()
    if given is not None:
        write_text(store.path("summary.json"), given)
        facts, summary = load(store)
        errors = validate(summary, facts)
        if errors:
            sys.stderr.write("".join("%s\n" % e for e in errors))
            raise Fail("%s does not hold to the schema or the facts" % args.summary)
        state["author"] = "file"
    else:
        facts, _ = load(store, need_summary=False)
        write_json(store.path("summary.json"), fallback(facts))
        state["author"] = "fallback"
    state["dry_run"] = True
    store.save_state(state)
    render(store, author=state["author"])
    print("dry run, nothing published: %s" % ", ".join(store.path(n) for n in ("report.html", "report.md", "description.md")))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(prog="fidfab-pr-summary", description="Evidence-backed summary of a pull request.")
    parser.add_argument("--dir", default=os.environ.get("FIDFAB_SUMMARY_DIR"),
                        help="where facts, summary and reports are kept (default .fidfab/summary at the top of the checkout)")
    sub = parser.add_subparsers(dest="command", required=True)

    def comparison(p):
        p.add_argument("--base", help="compare with this commit, not with the merge base of the base branch")
        p.add_argument("--head", help="the commit to describe (default HEAD)")
        p.add_argument("--evidence", action="store_true", help="run the producers %s declares (FIDFAB_SUMMARY_EVIDENCE=true)" % EVIDENCE_FILE)

    sub.add_parser("plan")
    p = sub.add_parser("collect")
    comparison(p)
    p.add_argument("--offline", action="store_true", help="no fetch and no request to GitHub")
    p = sub.add_parser("check")
    p.add_argument("--route", action="store_true", help="print a routing directive: valid, invalid or fallback")
    p.add_argument("--fallback", action="store_true", help="write the summary from the facts alone")
    sub.add_parser("render")
    p = sub.add_parser("publish")
    p.add_argument("--dry-run", action="store_true", help="render and say what would be sent")
    sub.add_parser("settle")
    p = sub.add_parser("dry-run")
    comparison(p)
    p.add_argument("--summary", help="a summary.json to render in place of the facts alone")
    p.add_argument("--checks", action="store_true", help="read the pull request's checks from GitHub (read only)")
    sub.add_parser("schema")
    args = parser.parse_args(argv)

    if args.command == "schema":
        sys.stdout.write(open(SCHEMA_FILE, encoding="utf-8").read())
        return 0
    top = git_try("rev-parse", "--show-toplevel")
    if not top:
        raise Fail("not in a git checkout")
    # A directory named is read from where the command was started, as any path given is; the
    # default is the run's, at the top of the checkout wherever the command is started.
    directory = os.path.abspath(args.dir) if args.dir else os.path.join(top.strip(), ".fidfab", "summary")
    if getattr(args, "summary", None):
        args.summary = os.path.abspath(args.summary)  # as given, before the move to the top of the checkout
    os.chdir(top.strip())
    store = Store(os.path.relpath(directory) if directory.startswith(os.getcwd() + os.sep) else directory)
    if args.command == "plan":
        return plan(store)
    if args.command == "collect":
        collect(store, args)
    elif args.command == "check":
        return check(store, args)
    elif args.command == "render":
        store.prepare()
        render(store)
        print("rendered: %s" % ", ".join(store.path(n) for n in ("report.html", "report.md", "description.md")))
    elif args.command == "publish":
        store.prepare()
        publish(store, args)
    elif args.command == "settle":
        # Two minutes at most, whatever GitHub does: the steward's wait has no more to spare.
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
        signal.alarm(120)
        args.dry_run = False
        publish(store, args, quiet=True)
    elif args.command == "dry-run":
        store.prepare()
        return dry_run(store, args)
    return 0


if __name__ == "__main__":
    quiet = len(sys.argv) > 1 and "settle" in sys.argv[1:]
    try:
        sys.exit(main(sys.argv[1:]))
    except Fail as error:
        # A brace in a message would be read as the start of a routing directive (AGENTS.md).
        sys.stderr.write("fidfab-pr-summary: %s\n" % Scrub("")(str(error)).replace("{", "(").replace("}", ")"))
        sys.exit(0 if quiet else 1)
    except Exception as error:  # settle runs in a hook and in the steward's wait: it never fails them
        if not quiet:
            raise
        sys.stderr.write("fidfab-pr-summary: %s\n" % type(error).__name__)
        sys.exit(0)
