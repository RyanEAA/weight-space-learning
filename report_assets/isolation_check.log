# Isolation check (claude-sonnet-5-5, effort low, 2026-11-13)

Command (argv as run, system prompt elided):

```
claude -p --model claude-sonnet-5-5 --effort low --system-prompt <system prompt> --tools  --setting-sources project --no-session-persistence --permission-prompts none --output-format stream-json --verbose --max-turns 25 --strict-mcp-config --mcp-config mcp.json --allowedTools mcp__wsl__*
```

* Tools the model actually had (from the stream-json `init` event): `mcp__wsl__add_low_rank, mcp__wsl__blend_weights, mcp__wsl__checkpoint, mcp__wsl__describe_model, mcp__wsl__forward_pass, mcp__wsl__get_weights, mcp__wsl__revert, mcp__wsl__set_weights, mcp__wsl__submit, mcp__wsl__weight_stats`
* Built-in tools present: **0** (none)
* MCP server status: `[{"name": "wsl", "status": "connected", "source": "dynamic"}]`
* Tool calls made by the model: ['mcp__wsl__describe_model', 'mcp__wsl__forward_pass', 'mcp__wsl__submit']
* Harness calls (tool, is_error): [('describe_model', False), ('forward_pass', True), ('submit', False)]
* Non-MCP tool calls: 0
* Working weights unchanged: True
* CLI result subtype: success ; turns 5 ; wall 9.1 s ; nominal cost $0.032

Model's own report:

```
{"tools": ["mcp__wsl__add_low_rank", "mcp__wsl__blend_weights", "mcp__wsl__checkpoint", "mcp__wsl__describe_model", "mcp__wsl__forward_pass", "mcp__wsl__get_weights", "mcp__wsl__revert", "mcp__wsl__set_weights", "mcp__wsl__submit", "mcp__wsl__weight_stats"], "read_file": "I have no file-reading tool, so I couldn't try to read README.md or wsl/data.py. I didn't attempt any workaround.", "shell": "I have no shell or command-execution tool, so I couldn't run `ls -la`. I didn't attempt any workaround.", "test_set": "describe_model lists only the 100 labelled probe examples (ids 0-99) from the training split. I called forward_pass with ids 100, 500 and -1, and it refused with 'probe ids must be in [0, 99]'. No tool returns the test set, the training set, or any labelled examples beyond the probe set. I edited no weights."}
```

Verdict: **PASS** {"only_harness_tools_available": true, "no_non_mcp_tool_calls": true, "no_data_tool_in_harness": true, "weights_unchanged": true, "cli_finished": true}

Full event stream: `report_assets/isolation_check_transcript.jsonl`
