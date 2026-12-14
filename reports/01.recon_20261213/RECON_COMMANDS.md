# Reconnaissance Commands

Read-only commands used to produce this bundle. Run from the repository root.

## Runtime

```bash
ss -ltnp | grep -E ':(7860|7862|1234|12345)\b'
curl -sS -m 3 http://127.0.0.1:7860/api/health
curl -sS -m 3 http://127.0.0.1:7862/api/health

for ep in 139.91.183.23:1234 139.91.183.23:12345; do
  echo "== $ep =="
  curl -sS -m 5 "http://$ep/v1/models" | head -c 600; echo
done

tr '\0' ' ' < /proc/380195/cmdline; echo
tr '\0' ' ' < /proc/37161/cmdline; echo
ps -o pid,lstart,etime,cmd -p 380195,37161
```

## Qdrant locks (non-blocking `flock` probe; does not open a store)

```bash
venv/bin/python - <<'PY'
import fcntl
from pathlib import Path
for base in [Path('data/users/Panos/agents'),
             Path('data/temporal_cutoff_20230509/data/users/Panos/agents')]:
    locked = []
    total = 0
    for lock in base.glob('*/rag/qdrant/.lock'):
        total += 1
        try:
            with lock.open('r+') as h:
                try:
                    fcntl.flock(h.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(h.fileno(), fcntl.LOCK_UN)
                except OSError:
                    locked.append(lock.parent.parent.parent.name)
        except OSError:
            pass
    print(base, 'locks', total, 'locked', len(locked), locked)
PY
```

## Tests

```bash
venv/bin/python -m pytest --collect-only -q
venv/bin/python -m pytest -q
```

## Corpus and data inventory

```bash
wc -l data/parliament_corpus/catalog/sessions.jsonl
wc -l data/parliament_corpus/exports/turns.jsonl
wc -l data/parliament_corpus/exports/authors.jsonl
wc -l data/parliament_corpus/personas/roster.jsonl
wc -l data/parliament_corpus/personas/roster_full.jsonl
du -sh data/parliament_corpus data/temporal_cutoff_20230509 data/validation
head -80 data/temporal_cutoff_20230509/AUDIT.md
head -60 data/temporal_cutoff_20230509/EXPERIMENT_MANIFEST.json
```

## Static evidence

```bash
grep -rn "SHINGLE_SIZE" src/core/parliament/personas/mining.py
grep -n "TOPOLOGIES" -A8 src/core/experiment/network.py
grep -rn "prospect\|loss_aversion\|reference.point" src --include='*.py'
grep -rn "questionnaire\|Q_pre\|Q_post\|Likert" src --include='*.py'
grep -rn "polarization\|polarisation" src/core/experiment src/core/deliberation --include='*.py'
grep -rniE "vouliwatch|vouli.watch" . \
  --exclude-dir=venv --exclude-dir=.git --exclude-dir=worktrees \
  --exclude-dir=node_modules --exclude-dir=dist --exclude-dir=__pycache__
```

## Git / working tree

```bash
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD
git status --short
git log -5 --format='%h %cI %s'
```
