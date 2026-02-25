#!/usr/bin/env python3
"""
Local Code Agent - Claude Code-like CLI powered by local LLMs.
Works with Ollama, LM Studio, vLLM, or any OpenAI-compatible API.
"""

import os
import sys
import json
import re
import signal
import argparse
import platform
from pathlib import Path
from typing import Optional

import yaml
from openai import OpenAI
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import FileHistory

from tools import TOOL_DEFINITIONS, get_tools_prompt, execute_tool

console = Console()
CONFIG_DIR = Path(__file__).parent
HISTORY_FILE = Path.home() / ".local_code_agent_history"

# ─── Configuration ───────────────────────────────────────────────────────────


def load_config(args: argparse.Namespace) -> dict:
    """Load config from YAML, then override with CLI args."""
    defaults = {
        "api_base": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "qwen2.5-coder:14b",
        "tool_mode": "native",
        "max_tokens": 4096,
        "temperature": 0.1,
        "max_iterations": 25,
        "confirm_tools": [],  # tool names that require confirmation
    }
    cfg_path = CONFIG_DIR / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            user = yaml.safe_load(f) or {}
        defaults.update(user)

    # CLI overrides
    if args.model:
        defaults["model"] = args.model
    if args.api_base:
        defaults["api_base"] = args.api_base
    if args.prompt_mode:
        defaults["tool_mode"] = "prompt"
    return defaults


# ─── Agent ───────────────────────────────────────────────────────────────────


class Agent:
    def __init__(self, config: dict, cwd: str):
        self.config = config
        self.cwd = cwd
        self.cancelled = False
        self.client = OpenAI(
            base_url=config["api_base"],
            api_key=config["api_key"],
        )
        self.messages = []
        self._init_system()

    def _init_system(self):
        prompt = (
            f"You are a coding assistant running in the user's terminal. "
            f"You help with software engineering tasks: reading, writing, and editing files, "
            f"running commands, and searching code.\n\n"
            f"Working directory: {self.cwd}\n"
            f"Platform: {platform.system()} {platform.machine()}\n\n"
            f"Guidelines:\n"
            f"- Read files before modifying them\n"
            f"- Use tools to explore the codebase\n"
            f"- Keep responses concise\n"
            f"- For edit_file, the old_string must be unique in the file"
        )
        if self.config["tool_mode"] == "prompt":
            prompt += "\n\n" + get_tools_prompt()
        self.messages = [{"role": "system", "content": prompt}]

    def clear(self):
        self._init_system()
        console.print("[dim]History cleared.[/dim]")

    # ── Main chat loop ──

    def chat(self, user_input: str):
        """Handle one user message, streaming response and executing tools."""
        self.messages.append({"role": "user", "content": user_input})
        self.cancelled = False

        for _ in range(self.config["max_iterations"]):
            if self.cancelled:
                break
            if self.config["tool_mode"] == "native":
                has_tools = self._turn_native()
            else:
                has_tools = self._turn_prompt()
            if not has_tools:
                break
        else:
            console.print("\n[yellow]Warning: max tool iterations reached[/yellow]")

    # ── Native function calling ──

    def _turn_native(self) -> bool:
        try:
            stream = self.client.chat.completions.create(
                model=self.config["model"],
                messages=self.messages,
                tools=TOOL_DEFINITIONS,
                temperature=self.config["temperature"],
                max_tokens=self.config["max_tokens"],
                stream=True,
            )
        except Exception as e:
            console.print(f"[red]API Error: {e}[/red]")
            return False

        content = ""
        tool_calls = {}  # index -> {id, name, arguments}

        try:
            for chunk in stream:
                if self.cancelled:
                    break
                choice = chunk.choices[0] if chunk.choices else None
                if not choice or not choice.delta:
                    continue
                delta = choice.delta

                if delta.content:
                    content += delta.content
                    sys.stdout.write(delta.content)
                    sys.stdout.flush()

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls:
                            tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                        if tc.id:
                            tool_calls[idx]["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                tool_calls[idx]["name"] = tc.function.name
                            if tc.function.arguments:
                                tool_calls[idx]["arguments"] += tc.function.arguments
        except KeyboardInterrupt:
            self.cancelled = True
            console.print("\n[dim](cancelled)[/dim]")
            return False

        if content:
            sys.stdout.write("\n")
            sys.stdout.flush()

        # Build assistant message
        msg: dict = {"role": "assistant", "content": content or None}
        if tool_calls:
            msg["tool_calls"] = []
            for idx in sorted(tool_calls):
                tc = tool_calls[idx]
                msg["tool_calls"].append({
                    "id": tc["id"] or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    },
                })
        self.messages.append(msg)

        # Execute tool calls
        if tool_calls:
            for idx in sorted(tool_calls):
                tc = tool_calls[idx]
                call_id = tc["id"] or f"call_{idx}"
                result = self._exec_tool(tc["name"], tc["arguments"])
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                })
            return True

        return False

    # ── Prompt-based tool calling ──

    def _turn_prompt(self) -> bool:
        try:
            stream = self.client.chat.completions.create(
                model=self.config["model"],
                messages=self.messages,
                temperature=self.config["temperature"],
                max_tokens=self.config["max_tokens"],
                stream=True,
            )
        except Exception as e:
            console.print(f"[red]API Error: {e}[/red]")
            return False

        content = ""
        try:
            for chunk in stream:
                if self.cancelled:
                    break
                choice = chunk.choices[0] if chunk.choices else None
                if choice and choice.delta and choice.delta.content:
                    content += choice.delta.content
                    sys.stdout.write(choice.delta.content)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            self.cancelled = True
            console.print("\n[dim](cancelled)[/dim]")
            return False

        sys.stdout.write("\n")
        sys.stdout.flush()

        self.messages.append({"role": "assistant", "content": content})

        # Parse tool calls from text
        calls = self._parse_tool_calls(content)
        if not calls:
            return False

        results = []
        for call in calls:
            r = self._exec_tool(call["name"], call["arguments"])
            results.append(f"[{call['name']}] Result:\n{r}")

        self.messages.append({
            "role": "user",
            "content": "Tool execution results:\n\n" + "\n\n---\n\n".join(results),
        })
        return True

    def _parse_tool_calls(self, text: str) -> list:
        pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
        matches = re.findall(pattern, text, re.DOTALL)
        calls = []
        for m in matches:
            try:
                data = json.loads(m)
                calls.append({
                    "name": data["name"],
                    "arguments": data.get("arguments", {}),
                })
            except (json.JSONDecodeError, KeyError):
                console.print(f"[yellow]Warning: Could not parse tool call[/yellow]")
        return calls

    # ── Tool execution ──

    def _exec_tool(self, name: str, arguments) -> str:
        """Execute a single tool with display."""
        # Parse arguments
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments)
            except json.JSONDecodeError:
                err = f"Invalid JSON: {arguments[:200]}"
                console.print(f"  [red]✗ {name}: {err}[/red]")
                return err
        else:
            args = arguments

        # Display call
        summary = json.dumps(args, ensure_ascii=False)
        if len(summary) > 150:
            summary = summary[:150] + "..."
        console.print(f"  [cyan]● {name}[/cyan] [dim]{summary}[/dim]")

        # Confirmation check
        if name in self.config.get("confirm_tools", []):
            try:
                answer = pt_prompt("  Allow? [Y/n] ").strip().lower()
                if answer and answer != "y":
                    return "Tool execution denied by user."
            except (EOFError, KeyboardInterrupt):
                return "Tool execution cancelled."

        # Execute
        result = execute_tool(name, args, self.cwd)

        # Display result (truncated)
        lines = result.split("\n")
        if len(lines) > 15:
            preview = "\n".join(f"  [dim]{l}[/dim]" for l in lines[:10])
            console.print(preview)
            console.print(f"  [dim]... ({len(lines)} lines total)[/dim]")
        else:
            for l in lines:
                console.print(f"  [dim]{l}[/dim]")

        return result


# ─── REPL ────────────────────────────────────────────────────────────────────


def handle_command(cmd: str, agent: Agent, config: dict) -> bool:
    """Handle slash commands. Returns True if handled."""
    parts = cmd.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if command in ("/exit", "/quit", "/q"):
        console.print("[dim]Bye![/dim]")
        sys.exit(0)

    elif command == "/clear":
        agent.clear()

    elif command == "/help":
        console.print(Panel(
            "[bold]Commands[/bold]\n"
            "  /clear        Clear conversation\n"
            "  /model <name> Switch model\n"
            "  /mode         Toggle native/prompt tool mode\n"
            "  /config       Show configuration\n"
            "  /cd <path>    Change working directory\n"
            "  /exit         Quit\n\n"
            "[bold]Tips[/bold]\n"
            "  Ctrl+C  Cancel current generation\n"
            "  Ctrl+D  Exit",
            border_style="blue",
        ))

    elif command == "/model":
        if arg:
            config["model"] = arg
            agent.config["model"] = arg
            console.print(f"[dim]Model → {arg}[/dim]")
        else:
            console.print(f"[dim]Current: {config['model']}[/dim]")
            console.print("[dim]Usage: /model <name>[/dim]")

    elif command == "/mode":
        current = config["tool_mode"]
        new = "prompt" if current == "native" else "native"
        config["tool_mode"] = new
        agent.config["tool_mode"] = new
        agent.clear()
        console.print(f"[dim]Tool mode → {new}[/dim]")

    elif command == "/config":
        display = {k: v for k, v in config.items()}
        console.print(Panel(
            yaml.dump(display, default_flow_style=False, allow_unicode=True).rstrip(),
            title="Config",
            border_style="blue",
        ))

    elif command == "/cd":
        if arg:
            target = os.path.expanduser(arg)
            if not os.path.isabs(target):
                target = os.path.join(agent.cwd, target)
            target = os.path.realpath(target)
            if os.path.isdir(target):
                os.chdir(target)
                agent.cwd = target
                console.print(f"[dim]CWD → {target}[/dim]")
            else:
                console.print(f"[red]Not a directory: {target}[/red]")
        else:
            console.print(f"[dim]{agent.cwd}[/dim]")

    else:
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="Local Code Agent")
    parser.add_argument("-m", "--model", help="Model name (e.g., qwen2.5-coder:14b)")
    parser.add_argument("--api-base", help="API base URL")
    parser.add_argument("--prompt-mode", action="store_true", help="Use prompt-based tool calling")
    parser.add_argument("-d", "--dir", help="Working directory")
    args = parser.parse_args()

    config = load_config(args)

    cwd = os.path.realpath(args.dir) if args.dir else os.getcwd()
    if args.dir:
        os.chdir(cwd)

    agent = Agent(config, cwd)

    # Ctrl+C → cancel generation (not exit)
    original_handler = signal.getsignal(signal.SIGINT)

    def sigint_handler(sig, frame):
        agent.cancelled = True

    signal.signal(signal.SIGINT, sigint_handler)

    # Welcome
    console.print(Panel(
        f"[bold]Local Code Agent[/bold]\n"
        f"Model: [cyan]{config['model']}[/cyan]  "
        f"Mode: [dim]{config['tool_mode']}[/dim]  "
        f"API: [dim]{config['api_base']}[/dim]\n"
        f"CWD: [dim]{cwd}[/dim]\n\n"
        f"[dim]Type /help for commands. Ctrl+C to cancel. Ctrl+D to exit.[/dim]",
        border_style="blue",
    ))

    # REPL
    history = FileHistory(str(HISTORY_FILE))
    while True:
        try:
            user_input = pt_prompt("\n❯ ", history=history).strip()
        except EOFError:
            console.print("\n[dim]Bye![/dim]")
            break
        except KeyboardInterrupt:
            console.print()
            continue

        if not user_input:
            continue

        if user_input.startswith("/"):
            if handle_command(user_input, agent, config):
                continue

        console.print()
        agent.chat(user_input)


if __name__ == "__main__":
    main()
