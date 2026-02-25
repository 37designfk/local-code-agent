"""Tool definitions and implementations for Local Code Agent."""

import os
import json
import glob as glob_module
import subprocess
import re
from pathlib import Path
from typing import Any

# OpenAI-compatible tool definitions
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file's contents with line numbers. Always read before editing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path (absolute or relative to working directory)"
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Starting line number (1-based)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max lines to read"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write"
                    }
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file by replacing a unique string. old_string must appear exactly once.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to edit"
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact string to find (must be unique in file)"
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement string"
                    }
                },
                "required": ["path", "old_string", "new_string"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command. Use for git, npm, system commands, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Bash command to execute"
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default: 120)"
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Find files matching a glob pattern (e.g., '**/*.py', 'src/**/*.ts').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern"
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search in"
                    }
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_content",
            "description": "Search file contents with regex (like grep -rn). Returns matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern"
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search"
                    },
                    "include": {
                        "type": "string",
                        "description": "File glob filter (e.g., '*.py')"
                    }
                },
                "required": ["pattern"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and directories with sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path"
                    }
                },
                "required": []
            }
        }
    }
]


def get_tools_prompt() -> str:
    """Generate tool descriptions for prompt-based mode."""
    lines = [
        "You have the following tools. To use a tool, output:",
        "",
        "<tool_call>",
        '{"name": "tool_name", "arguments": {"arg1": "value1"}}',
        "</tool_call>",
        "",
        "You can call multiple tools in one response. Wait for results before continuing.",
        "",
        "Available tools:",
        "",
    ]
    for tool_def in TOOL_DEFINITIONS:
        func = tool_def["function"]
        lines.append(f"### {func['name']}")
        lines.append(func["description"])
        params = func["parameters"]["properties"]
        required = func["parameters"].get("required", [])
        if params:
            lines.append("Parameters:")
            for name, prop in params.items():
                req = " (required)" if name in required else ""
                lines.append(f"  - {name}: {prop.get('description', '')}{req}")
        lines.append("")
    return "\n".join(lines)


def execute_tool(name: str, arguments: dict, cwd: str) -> str:
    """Execute a tool and return result string."""
    handlers = {
        "read_file": _read_file,
        "write_file": _write_file,
        "edit_file": _edit_file,
        "run_bash": _run_bash,
        "search_files": _search_files,
        "search_content": _search_content,
        "list_directory": _list_directory,
    }
    handler = handlers.get(name)
    if not handler:
        return f"Error: Unknown tool '{name}'"
    try:
        return handler(arguments, cwd)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def _resolve(path: str, cwd: str) -> str:
    p = os.path.expanduser(path)
    return p if os.path.isabs(p) else os.path.join(cwd, p)


def _read_file(args: dict, cwd: str) -> str:
    path = _resolve(args["path"], cwd)
    if not os.path.exists(path):
        return f"Error: File not found: {path}"
    if os.path.isdir(path):
        return f"Error: '{path}' is a directory, not a file"

    with open(path, "r", errors="replace") as f:
        lines = f.readlines()

    offset = max(0, args.get("offset", 1) - 1)
    limit = args.get("limit")
    end = offset + limit if limit else len(lines)
    selected = lines[offset:end]

    if not selected:
        return "(empty file)" if not lines else "(no lines in range)"

    result = []
    for i, line in enumerate(selected, start=offset + 1):
        result.append(f"{i:>6}\t{line.rstrip()}")
    return "\n".join(result)


def _write_file(args: dict, cwd: str) -> str:
    path = _resolve(args["path"], cwd)
    content = args["content"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(content)
    n = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
    return f"Wrote {n} lines to {path}"


def _edit_file(args: dict, cwd: str) -> str:
    path = _resolve(args["path"], cwd)
    if not os.path.exists(path):
        return f"Error: File not found: {path}"

    with open(path, "r") as f:
        content = f.read()

    old = args["old_string"]
    new = args["new_string"]
    count = content.count(old)

    if count == 0:
        return f"Error: String not found in {path}"
    if count > 1:
        return f"Error: String found {count} times (must be unique). Add more context."

    with open(path, "w") as f:
        f.write(content.replace(old, new, 1))
    return f"Edited {path}"


def _run_bash(args: dict, cwd: str) -> str:
    command = args["command"]
    timeout = args.get("timeout", 120)
    try:
        r = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            cwd=cwd, timeout=timeout,
        )
        out = ""
        if r.stdout:
            out += r.stdout
        if r.stderr:
            out += ("\n" if out else "") + r.stderr
        if r.returncode != 0:
            out += f"\n(exit code: {r.returncode})"
        return out.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Timed out after {timeout}s"


def _search_files(args: dict, cwd: str) -> str:
    pattern = args["pattern"]
    base = _resolve(args["path"], cwd) if args.get("path") else cwd
    matches = sorted(glob_module.glob(os.path.join(base, pattern), recursive=True))

    if not matches:
        return "No files found"

    rel = []
    for m in matches[:100]:
        try:
            rel.append(os.path.relpath(m, cwd))
        except ValueError:
            rel.append(m)

    result = "\n".join(rel)
    if len(matches) > 100:
        result += f"\n... and {len(matches) - 100} more"
    return result


def _search_content(args: dict, cwd: str) -> str:
    pattern = args["pattern"]
    base = _resolve(args["path"], cwd) if args.get("path") else cwd
    include = args.get("include")

    cmd = ["grep", "-rn", "--color=never", "-E"]
    if include:
        cmd.extend(["--include", include])
    cmd.extend([pattern, base])

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if not r.stdout:
            return "No matches found"
        lines = r.stdout.rstrip().split("\n")
        if len(lines) > 100:
            return "\n".join(lines[:100]) + f"\n... and {len(lines) - 100} more"
        return "\n".join(lines)
    except subprocess.TimeoutExpired:
        return "Error: Search timed out"


def _list_directory(args: dict, cwd: str) -> str:
    path = _resolve(args.get("path", ""), cwd) if args.get("path") else cwd
    if not os.path.isdir(path):
        return f"Error: Not a directory: {path}"

    try:
        entries = sorted(os.listdir(path))
    except PermissionError:
        return f"Error: Permission denied"

    result = []
    for entry in entries[:200]:
        fp = os.path.join(path, entry)
        if os.path.isdir(fp):
            result.append(f"  {entry}/")
        else:
            try:
                sz = os.path.getsize(fp)
                if sz < 1024:
                    s = f"{sz}B"
                elif sz < 1048576:
                    s = f"{sz/1024:.1f}K"
                else:
                    s = f"{sz/1048576:.1f}M"
                result.append(f"  {entry}  ({s})")
            except OSError:
                result.append(f"  {entry}")

    if len(entries) > 200:
        result.append(f"  ... and {len(entries) - 200} more")
    return "\n".join(result) if result else "(empty directory)"
