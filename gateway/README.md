# RunEconomy staging ingress

Build from the repository root with `cargo build --release --locked --manifest-path gateway/Cargo.toml`. Start the resulting executable with a tenant configuration JSON file.

The ingress runs on loopback, authenticates the tenant, reads its expiring policy, and sends each inference request to a tenant-specific Python capture sidecar. It buffers request bodies up to 8 MiB and streams response bodies. Each tenant has a 32-request concurrency limit. Active workflow pins expire after an hour of inactivity, with a maximum of 8,192 entries per tenant. At capacity, new workflows use the baseline. In-memory circuit and affinity state are local to one gateway process.

The [pilot guide](../docs/staging-pilot.md) documents the wire behavior, reference workload, CLI controls, measured results and deployment scope. Run `python3 gateway/qualify.py gateway/target/release/runeconomy-gateway` for the local qualification checks. Run `python3 gateway/economics.py --help` for dedicated-replica pricing scenarios.
