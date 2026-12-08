# Scientific run provenance

Common command, working directory, executable identity, timeout policy, engine revision and process outcome. Unknown revision and unconfigured timeout are represented explicitly as null, not substituted. A timeout and a normal process exit are distinct records.

Execution remains caller-owned: callers can stream combined output to disk or capture stdout and stderr separately. Solver parameters, raw logs, scientific results and tolerance gates stay with their callers. This package does not run solvers or imply benchmark acceptance. Run `PYTHONPATH=src python -m unittest discover -s tests -v`.
