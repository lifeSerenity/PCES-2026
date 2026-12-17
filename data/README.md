# Frozen inputs

`scores/` holds the integer utilities and diagnostic arrays for Room,
Occupancy and Banknote. `splits/` contains the fixed Banknote row indices.
See [data sources](../DATA_SOURCES.md) for credit, transformations and the
CC BY 4.0 terms of the included derived data.

[score_manifest.json](score_manifest.json) describes the source archives,
feature partitions, splits and array hashes for all five datasets.
[preprocessing_validation.json](preprocessing_validation.json) compares
refits with the frozen arrays and supplies member hashes for the split archives.
All five refits use the same Windows environment. [Gas merge hashes](merge_profiles.json) validate local profile builds.

The [frozen protocol](frozen/protocol.json) identifies 221 configurations.
Each line of `frozen/models.jsonl.gz` contains one `id` and its `payload`.
The payload uses the same JSON format as the [examples](../examples).
The protocol specifies the actual budget list for each case. It can differ
from the default budget in the payload.

[Distribution scope](distribution_scope.json) gives panel counts and input
hashes. The [full protocol](../experiments/protocol_full.json) retains model
parameters and hashes for all 329 configurations. HAR and Gas record-level
inputs and decisions remain local. The full runner uses five verified UCI archives to rebuild all 329 models.

To check the included scores and reconstruct the public models, follow the
[reproduction guide](../REPRODUCING.md).
