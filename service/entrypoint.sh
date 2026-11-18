#!/bin/sh
# cardlab local grading service entrypoint.
#
# /runtime is the read-only runtime bundle mount and the source of truth: the
# grader, the card roster, the reference images and the Hugging Face SAM cache.
# /data is the named volume where the service actually works: a copy of that
# bundle (so the grader can write next to its files) plus the job store.
#
# The copy happens only when the bundle changed, so restarting the container
# does not rewrite ~200 MB of model files every time.
set -eu

if [ ! -f /runtime/manifest.json ]; then
    echo "runtime bundle not found: unpack it into service/runtime/" >&2
    exit 2
fi

if [ ! -w /data ]; then
    echo "the /data volume is not writable; run 'docker compose down -v' and start again" >&2
    exit 3
fi

if ! cmp -s /runtime/manifest.json /data/manifest.json; then
    echo "copying the runtime bundle into /data ..."
    # -R, not -a: the bundle on a bind mount is owned by the host user, and a
    # non-root container cannot preserve that ownership.
    cp -R /runtime/. /data/
fi

exec cardlab serve --data-root /data --jobs /data/jobs --host 0.0.0.0 --port 8000
