OMIT — IMLO 2026 Python code and data

This archive contains the frozen graph input, the original full replay, the independent verification scripts, and the feasibility extension. Run the commands below from the archive root. The recorded environment used Python 3.13.1. The original replay uses NumPy 2.5.5, listed in requirements.txt. With NumPy already installed, none of the analysis commands needs an internet connection, model API, or accelerator. The feasibility extension uses the Python standard library.

Inspect and reproduce the feasibility extension

    python3 -m unittest test_analysis.py
    python3 analysis.py . results/feasibility-reproduced.json

The output includes exact grouped-omission rates, the matched uniform controls, fixed sample seeds, pilot outcome counts, and timings. Compare results/feasibility-reproduced.json with results/feasibility-recorded.json. Timings vary by machine and load. The local timing includes a greedy candidate generator.

Reproduce the original replay and verify it independently

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 pipeline-run/stage-10/experiment/main.py --input inputs/graph-coloring.json --archive-binding inputs/archive-binding.json --output results/original-replay.json
    python3 inputs/verify-stage-results.py results/original-replay.json
    python3 inputs/verify-individual-rows.py results/original-replay.json

The full original replay writes approximately 145 MB of per-graph results in the unpacked working directory. Its point estimates and paired intervals support Table 1 of the report. The feasibility run supports Tables 2 and 3. The archive includes the independent compact reference needed by the verification scripts. The SHA256SUMS.txt file records the archived input and script identities.

Source data: Alex Heyman and Joel Zylberberg, LLMGraphColoring, https://github.com/AlexHeyman/LLMGraphColoring at revision 4466b7cd29da6585b21f9c16b1ca2173b2d82292. The frozen input copies the published graph and parsed model-output records described in the report. The binding file gives the source field names and the input checksum.
