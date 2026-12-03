# Aidge full-graph Torch backend

- Build the feed-forward schedule once, preserving graph input and output order and nonzero source ports. Keep forward state local to each invocation.
- Use the shared Torch kernel catalogue without registering an Aidge backend. Snapshot Producers on the selected device and protect their storage from mutation through returned tensors.
- Infer the default device from the graph with CPU as the fallback. Preserve explicit device overrides. Test runtime shapes and device placement.
