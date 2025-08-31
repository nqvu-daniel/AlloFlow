# REPRODUCIBILITY PLAN

- Dockerfiles / conda envs pinned.
- Seeds logged per run.
- `results/` contains JSON with metrics and provenance (Git commit, env hash).
- CI: a small gold-set that exercises the full path end-to-end (runtime budget clearly stated).
