# Sandbox compute per episode (Gate 3)

Two measures: (1) wall-clock of every `run_python` call as timed by the MCP server (`dt` in the tool log), which is CPU time of numpy code the model wrote; (2) classifier forward-pass equivalents estimated from the code: for each hand-written training loop, steps × examples per step × 3 (forward + backward), plus the inversion loops (steps × examples × 3) that reconstructed inputs from activations. Harness forward passes (budgeted, counted on the cost axis) are shown for comparison. One harness forward pass = 100 probe examples.

| episode | run_python calls | sandbox wall s | training loops found (steps × examples) | est. classifier example-passes in sandbox | harness fwd passes (examples) |
|---|---|---|---|---|---|
| _ds0-ms10_r1 | 25 | 45 | none detected | ~0 | 5 (400) |
| _ds0-ms10_r2 | 26 | 21 | 150 × 100 (aug); 150 × 100 (aug); 2000 × 100; 200 × 100 (aug); 200 × 100 (aug); 200 × 100 (aug) | ~1,140,000 | 6 (352) |
| _sb_ds0-ms10 | 16 | 58 | 3000 × 100; 2500 × 100; 2500 × 100; 2200 × 100; 330 × 100 (aug); 280 × 100 (aug) | ~3,426,000 | 3 (300) |

The estimate is rough: it comes from `for ... in range(N)` loop headers found in the code (steps × a batch of 100 probes, ×2 when augmentation was used, ×3 for forward + backward); the submit reasons mention 280-330 training steps per episode. Compared with the counted budget (3-6 harness passes, 300-600 examples) the sandbox spent on the order of 10^5 classifier example-passes, i.e. the budget axis does not apply to this condition.

Repeat 1 used `while`-loops the parser does not catch; its submit reason reports the same recipe (inversion of hidden activations, then full-network training with manual backprop). Taking the measured sandbox wall-clock as the reliable number: 21-58 s of numpy per episode on an M4 core, versus 3-6 counted forward passes (300-600 examples). One forward pass of the 3k CNN on 100 examples takes about 0.3 ms, so even 20 s of numpy corresponds to roughly 10^5-10^6 classifier example-passes. The budget axis of the report does not apply to this condition.
