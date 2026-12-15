"""Built-in server tools that start a child process (POST /tools).

exec_shell_command and get_info are the two built-in tools that spawn a
process. On Windows they used to fail every time ("failed to spawn process",
issue #1066): the cosmopolitan build never defines _WIN32, so it took the POSIX
branch and asked for `sh` / `uname`, which a stock Windows install does not
have. Once that was fixed, exit codes from native Windows programs were also
misreported (`exit 3` came back as 1, `exit 128` as 0), and cmd.exe got every
quote in the command tripled (`echo "a b"` printed each quote three times),
because cosmopolitan quotes the arguments it passes to a Windows program. The
requests below are written to pass on every host OS: `echo` and `exit` exist
in both `sh -c` and `cmd.exe /c`.

The server runs with --unsecure because the default CPU-server sandbox on
Linux and OpenBSD blocks process creation (see docs/built-in-tools.md).

On Windows a timed-out command must also take down what it started:
Cosmopolitan's kill() there ends only the process it is given (NT has no
process groups), so what cmd.exe started kept running; with llama.cpp v0.8.0
it also held the output pipe, so the call returned only when it ended. The
server puts the command in a Job Object and ends the job. Windows ends the job
too when the server is ended from outside while a command runs.

A server that has no console (started by a service or a windowless launcher)
must start commands like any other.
"""

import random
import subprocess
import sys
import threading
import time

import pytest
import requests

from utils.llamafile import LlamafileRunner

MARKER = "llamafile-tools-ok"


def _call_tool(port: int, tool: str, params: dict, timeout: float) -> dict:
    response = requests.post(
        f"http://127.0.0.1:{port}/tools",
        json={"tool": tool, "params": params},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def _windows_processes(marker: str) -> list[str]:
    """PID and name of every process whose command line holds marker (Windows)."""
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*MARKER*' "
        "-and $_.ProcessId -ne $PID } | ForEach-Object { \"$($_.ProcessId) $($_.Name)\" }"
    ).replace("MARKER", marker)
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True, text=True, check=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


@pytest.mark.server
@pytest.mark.cpu
class TestBuiltinProcessTools:
    def test_exec_shell_command_and_get_info_spawn(self, executable, model, server_port, timeouts):
        runner = LlamafileRunner(executable=executable, model=model, gpu="disable", no_warmup=True)
        proc = runner.start_server(
            port=server_port,
            extra_args=["--unsecure", "--tools", "exec_shell_command,get_info"],
        )
        try:
            assert LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            ), "Server did not become ready"

            shell = _call_tool(
                server_port, "exec_shell_command", {"command": f"echo {MARKER}"},
                timeouts.http_request,
            )
            text = shell.get("plain_text_response", "")
            assert "failed to spawn process" not in text, shell
            assert MARKER in text, shell
            assert "[exit code: 0]" in text, shell

            # a failing command must report its own exit code, not 0 or 1
            failed = _call_tool(
                server_port, "exec_shell_command", {"command": "exit 3"},
                timeouts.http_request,
            )
            assert "[exit code: 3]" in failed.get("plain_text_response", ""), failed

            # the quotes reach the shell as written, with `&` and `|` inside them
            # taken literally: sh drops the quotes, cmd's echo prints them
            quoted = _call_tool(
                server_port, "exec_shell_command", {"command": 'echo "a  b" "c & d | e"'},
                timeouts.http_request,
            )
            lines = quoted.get("plain_text_response", "").splitlines()
            assert lines and lines[0].strip() in ('a  b c & d | e', '"a  b" "c & d | e"'), quoted
            assert "[exit code: 0]" in lines, quoted

            info = _call_tool(server_port, "get_info", {}, timeouts.http_request)
            assert info.get("os") not in (None, "", "unknown"), info
        finally:
            proc.terminate()
            proc.wait()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows process creation")
    def test_exec_shell_command_without_a_console(self, executable, model, server_port, timeouts):
        runner = LlamafileRunner(executable=executable, model=model, gpu="disable", no_warmup=True)
        proc = runner.start_server(
            port=server_port,
            extra_args=["--unsecure", "--tools", "exec_shell_command"],
            creationflags=subprocess.DETACHED_PROCESS,
        )
        try:
            assert LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            ), "Server did not become ready"

            shell = _call_tool(
                server_port, "exec_shell_command", {"command": f"echo {MARKER}"},
                timeouts.http_request,
            )
            text = shell.get("plain_text_response", "")
            assert MARKER in text, shell
            assert "[exit code: 0]" in text, shell

            failed = _call_tool(
                server_port, "exec_shell_command", {"command": "exit 3"},
                timeouts.http_request,
            )
            assert "[exit code: 3]" in failed.get("plain_text_response", ""), failed
        finally:
            proc.terminate()
            proc.wait()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object behavior")
    def test_timeout_ends_what_the_command_started(self, executable, model, server_port, timeouts):
        # ping -n 37 runs for about 36 s; the tool's timeout is 2 s. -w (how long to
        # wait for a reply, which from 127.0.0.1 comes at once) carries a number
        # drawn for this run, so only the cmd.exe and ping this test starts match
        # the marker. cmd.exe starts ping as "ping  -n 37 ..." (two spaces), so the
        # marker holds the arguments only.
        token = random.randint(10**8, 4 * 10**9)
        command = f"ping -n 37 -w {token} 127.0.0.1"
        marker = f"-w {token} 127.0.0.1"
        runner = LlamafileRunner(executable=executable, model=model, gpu="disable", no_warmup=True)
        proc = runner.start_server(
            port=server_port,
            extra_args=["--unsecure", "--tools", "exec_shell_command"],
        )
        try:
            assert LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            ), "Server did not become ready"

            start = time.monotonic()
            result = _call_tool(
                server_port, "exec_shell_command", {"command": command, "timeout": 2},
                timeouts.http_request,
            )
            elapsed = time.monotonic() - start
            assert "timed out" in result.get("plain_text_response", ""), result
            # before the fix the call waited for ping to end (about 36 s)
            assert elapsed < 15, f"the call returned after {elapsed:.1f}s"

            # neither cmd.exe nor the ping it started may outlive the timeout
            left = _windows_processes(marker)
            for _ in range(20):
                if not left:
                    break
                time.sleep(0.25)
                left = _windows_processes(marker)
            assert not left, f"still running after the timeout: {left}"
        finally:
            try:
                for entry in _windows_processes(marker):
                    subprocess.run(["taskkill", "/F", "/PID", entry.split()[0]], capture_output=True)
            finally:
                proc.terminate()
                proc.wait()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object behavior")
    def test_server_exit_ends_what_the_command_started(self, executable, model, server_port, timeouts):
        # the server is ended from outside while the command runs, so it never
        # ends the command's job itself; the marker works as in the test above
        token = random.randint(10**8, 4 * 10**9)
        command = f"ping -n 37 -w {token} 127.0.0.1"
        marker = f"-w {token} 127.0.0.1"
        runner = LlamafileRunner(executable=executable, model=model, gpu="disable", no_warmup=True)
        proc = runner.start_server(
            port=server_port,
            extra_args=["--unsecure", "--tools", "exec_shell_command"],
        )

        def call():
            try:
                _call_tool(
                    server_port, "exec_shell_command", {"command": command, "timeout": 60},
                    timeouts.http_request,
                )
            except requests.RequestException:
                pass  # the server goes away during the call

        caller = threading.Thread(target=call, daemon=True)
        started = False
        try:
            assert LlamafileRunner.wait_for_server(
                server_port, timeout=timeouts.server_ready, proc=proc
            ), "Server did not become ready"

            caller.start()
            started = True
            running = []
            for _ in range(40):
                running = _windows_processes(marker)
                if any("ping" in entry.lower() for entry in running):
                    break
                time.sleep(0.25)
            assert any("ping" in entry.lower() for entry in running), f"ping did not start: {running}"

            proc.kill()
            proc.wait()
            left = _windows_processes(marker)
            for _ in range(20):
                if not left:
                    break
                time.sleep(0.25)
                left = _windows_processes(marker)
            assert not left, f"still running after the server ended: {left}"
        finally:
            try:
                for entry in _windows_processes(marker):
                    subprocess.run(["taskkill", "/F", "/PID", entry.split()[0]], capture_output=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                if started:
                    caller.join(timeout=5)
