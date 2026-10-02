# Published trajectory data

`results/revision/R1/data/native/` contains **12,446 derived `.npz` cache files**. `code/rdm/inspect_native_cache.py` inspected every file and checked key sets, array shapes, finite/monotonic time, FMS masks, and manifest identity. All passed. The cache contains 9,353 complete force trajectories and 3,093 with an observed force segment shorter than the prescribed time/indentation history. Unobserved FMS force nodes are zero storage padding with mask 0, never reference measurements.

| Stored in each `.npz` | Meaning |
| --- | --- |
| `t`, `x`, `w` | Native prescribed time, indentation, and observed tensile-positive force. `w` may be shorter than `t` and `x`. |
| `intervals` | Loading, dwell, unloading native phase allocation. |
| `fms90`, `fms120`, `fms150` | Phase-wise fixed-step arrays; columns are time, indentation, force, observed-force mask. |
| `metadata` | Source hash/ID, protocol parameters, and trajectory summaries. The published copy uses portable identifiers. |

The native cache publishes force, time, indentation, phase allocations, and 90/120/150-step FMS versions. Spatial traction, gap, and contact-radius fields belong to a different data product. The separate `simulationtime_vector.h5` publishes 12,451 MATLAB-recorded BEM simulation runtime values in seconds.

The restored historical `data.rar` and the published ordinary files have byte-identical four CSV slices and timing HDF5. The row-to-source audit maps 12,445 of the 12,450 legacy rows to native eligible source IDs and three additional rows to excluded source hashes. The historically filtered legacy set and native eligible set each have 12,446 entries but share only 12,444 source identities. Also, 2,802 shared cases with incomplete native force histories differ on some observed force nodes, so matching source identity does not imply interchangeable force arrays.

The archive is 15,461,924 bytes versus 94,445,634 bytes for its five data members (about 6.1-fold compression). The curated ZIP carries the ordinary files with current documentation and a SHA-256 manifest.
